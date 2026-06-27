// ulazni csv format: label(0..9), x1, x2, ..., x784   (pikseli 0..255 -> normalizujemo na [0,1])
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <time.h>
#include <alloca.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

//pomoćne funkcije za vrijeme
static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec*1e-9;
}

//random inicijalizacija
static double urand() { return rand()/(double)RAND_MAX; }
static double nrand() { // box-muller
    double u1 = urand(), u2 = urand();
    return sqrt(-2.0*log(u1)) * cos(2.0*M_PI*u2);
}

//struktura podataka za csv koji koristim
typedef struct {
    int n_samples;
    int n_features;   // 784
    int n_classes;    // 10
    unsigned char *y; // [n_samples] labels 0..9
    float *X;         // [n_samples * n_features], row-major
} Dataset;

typedef struct {
    int L;          // br. skrivenih slojeva + izlazni
    int *sizes;     
    float **W;      
    float **b;  
    float **z;      // pre-aktivacije po slojevima za 1 uzorak
    float **a;      // aktivacije po slojevima za 1 uzorak (a[0] je ulaz)
    float **dz;     // delta po slojevima za 1 uzorak (backprop)
} MLP;

//csv učitavanje
static int count_columns(const char *line) {
    int cols = 1;
    for (const char *p=line; *p; ++p) if (*p==',' || *p=='\t') cols++;
    return cols;
}

static int load_csv(const char *path, Dataset *D) {
    FILE *f = fopen(path, "r");
    if (!f) { perror("fopen"); return -1; }

    char *line = NULL; size_t cap=0; ssize_t len;
    int rows=0, cols=0;
    if ((len = getline(&line, &cap, f)) != -1) {
        cols = count_columns(line);
        rows = 1;
        while ((len = getline(&line, &cap, f)) != -1) rows++;
    } else { fclose(f); free(line); return -1; }
    rewind(f);

    if (cols < 2) { fclose(f); free(line); return -1; }

    D->n_samples = rows;
    D->n_features = cols - 1; // prva kolona je label
    D->n_classes = 10; // MNIST

    D->y = (unsigned char*)malloc(rows * sizeof(unsigned char));
    D->X = (float*)malloc((size_t)rows * D->n_features * sizeof(float));
    if (!D->y || !D->X) { fclose(f); free(line); return -1; }

    int r=0;
    while ((len = getline(&line, &cap, f)) != -1) {
        char *p = line;
        int lbl = (int)strtol(p, &p, 10);
        if (*p==',' || *p=='\t') p++;
        D->y[r] = (unsigned char)lbl;

        for (int c=0; c<D->n_features; ++c) {
            float v = (float)strtof(p, &p);
            if (*p==',' || *p=='\t') p++;
            v = v / 255.0f; // normalizacija 0..1
            D->X[(size_t)r*D->n_features + c] = v;
        }
        r++;
    }

    fclose(f); free(line);
    return 0;
}

static void free_dataset(Dataset *D) {
    free(D->y); free(D->X);
    D->y=NULL; D->X=NULL;
}

//mlp pravljenje, alokacija, oslobađanje
static MLP mlp_create(int input_dim, const int *hidden, int n_hidden, int output_dim) {
    MLP m; memset(&m, 0, sizeof(m));
    m.L = n_hidden + 1; // skriveni + izlaz
    m.sizes = (int*)malloc((m.L+1)*sizeof(int)); // uključuje input kao sizes[0]
    m.sizes[0] = input_dim;
    for (int i=0;i<n_hidden;i++) m.sizes[i+1] = hidden[i];
    m.sizes[m.L] = output_dim;

    m.W = (float**)calloc(m.L, sizeof(float*));
    m.b = (float**)calloc(m.L, sizeof(float*));
    m.z = (float**)calloc(m.L+1, sizeof(float*));
    m.a = (float**)calloc(m.L+1, sizeof(float*));
    m.dz= (float**)calloc(m.L+1, sizeof(float*));

    for (int l=1; l<=m.L; ++l) {
        int in = m.sizes[l-1], out = m.sizes[l];
        m.W[l-1] = (float*)malloc((size_t)out*in*sizeof(float));
        m.b[l-1] = (float*)calloc(out, sizeof(float));
        double scale = sqrt(2.0 / (in));
        for (int i=0;i<out*in;i++) m.W[l-1][i] = (float)(nrand()*scale);
    }
    for (int l=0; l<=m.L; ++l) {
        m.z[l]  = (float*)calloc(m.sizes[l], sizeof(float));
        m.a[l]  = (float*)calloc(m.sizes[l], sizeof(float));
        m.dz[l] = (float*)calloc(m.sizes[l], sizeof(float));
    }
    return m;
}

static void mlp_free(MLP *m) {
    if (!m->sizes) return;
    for (int l=1; l<=m->L; ++l) {
        free(m->W[l-1]); free(m->b[l-1]);
    }
    for (int l=0; l<=m->L; ++l) { free(m->z[l]); free(m->a[l]); free(m->dz[l]); }
    free(m->W); free(m->b); free(m->z); free(m->a); free(m->dz); free(m->sizes);
    memset(m, 0, sizeof(*m));
}

// funkcija aktivacije
static inline float relu(float x){ return x>0.f ? x : 0.f; }
static inline float drelu(float x){ return x>0.f ? 1.f : 0.f; }

// za jedan uzorak forward
static void mlp_forward_one(const MLP *m, const float *x, float *probs) {
    memcpy(m->a[0], x, (size_t)m->sizes[0]*sizeof(float));

    for (int l=1; l<=m->L; ++l) {
        int in = m->sizes[l-1], out = m->sizes[l];
        float *zl = m->z[l], *al = m->a[l];
        float *W = m->W[l-1], *b = m->b[l-1];

        for (int i=0;i<out;i++){
            double sum = b[i];
            float *Wi = &W[i*in];
            for (int j=0;j<in;j++) sum += Wi[j]*m->a[l-1][j];
            zl[i] = (float)sum;
        }

        if (l<m->L) {
            for (int i=0;i<out;i++) al[i] = relu(zl[i]);
        } else {
            float maxz = zl[0];
            for (int i=1;i<out;i++) if (zl[i]>maxz) maxz = zl[i];
            double sm=0.0;
            for (int i=0;i<out;i++){ al[i] = (float)exp((double)zl[i]-maxz); sm += al[i]; }
            for (int i=0;i<out;i++){ al[i] = (float)(al[i]/sm); probs[i]=al[i]; }
        }
    }
}

//za jedan uzorak backprop
static float mlp_backprop_one(MLP *m, const float *x, unsigned char y,
                              float **gW, float **gb) {
    float *probs = (float*)alloca((size_t)m->sizes[m->L]*sizeof(float));
    mlp_forward_one(m, x, probs);

    float loss = -logf(fmaxf(probs[y], 1e-12f));

    int out = m->sizes[m->L];
    for (int i=0;i<out;i++) m->dz[m->L][i] = probs[i] - (i==y ? 1.f : 0.f);

    int in = m->sizes[m->L-1];
    for (int i=0;i<out;i++){
        float d = m->dz[m->L][i];
        gb[m->L-1][i] += d;
        float *gWi = &gW[m->L-1][i*in];
        for (int j=0;j<in;j++) gWi[j] += d * m->a[m->L-1][j];
    }

    for (int l=m->L-1; l>=1; --l) {
        int inl = m->sizes[l-1], outl = m->sizes[l];
        int out_next = m->sizes[l+1];
        for (int i=0;i<outl;i++){
            double sum=0.0;
            float *Wnext_row0 = m->W[l];
            for (int k=0;k<out_next;k++){
                sum += Wnext_row0[k*outl + i] * m->dz[l+1][k];
            }
            m->dz[l][i] = (float)(sum * drelu(m->z[l][i]));
        }
        for (int i=0;i<outl;i++){
            float d = m->dz[l][i];
            gb[l-1][i] += d;
            float *gWi = &gW[l-1][i*inl];
            for (int j=0;j<inl;j++) gWi[j] += d * m->a[l-1][j];
        }
    }

    return loss;
}

//trening epohe
static double train_epoch(MLP *m, const Dataset *D, float lr, int n_threads, int parallel) {
    int Lw = m->L;
    int T = parallel ? n_threads : 1;

    float ***gW_thr = (float***)malloc(T * sizeof(float**));
    float ***gb_thr = (float***)malloc(T * sizeof(float**));
    for (int t=0;t<T;t++){
        gW_thr[t] = (float**)calloc(Lw, sizeof(float*));
        gb_thr[t] = (float**)calloc(Lw, sizeof(float*));
        for (int l=1;l<=m->L;l++){
            int in = m->sizes[l-1], out = m->sizes[l];
            gW_thr[t][l-1] = (float*)calloc((size_t)out*in, sizeof(float));
            gb_thr[t][l-1] = (float*)calloc((size_t)out, sizeof(float));
        }
    }

    double t0 = now_sec();
    double total_loss = 0.0;

    #pragma omp parallel if(parallel) num_threads(n_threads)
    {
        int tid = parallel ? omp_get_thread_num() : 0;
        MLP local = *m;
        local.z = (float**)calloc(m->L+1, sizeof(float*));
        local.a = (float**)calloc(m->L+1, sizeof(float*));
        local.dz= (float**)calloc(m->L+1, sizeof(float*));
        for (int l=0; l<=m->L; ++l) {
            local.z[l]  = (float*)calloc(m->sizes[l], sizeof(float));
            local.a[l]  = (float*)calloc(m->sizes[l], sizeof(float));
            local.dz[l] = (float*)calloc(m->sizes[l], sizeof(float));
        }

        #pragma omp for reduction(+:total_loss) schedule(static)
        for (int i=0;i<D->n_samples;i++){
            const float *x = &D->X[(size_t)i*D->n_features];
            unsigned char y = D->y[i];
            total_loss += mlp_backprop_one(&local, x, y, gW_thr[tid], gb_thr[tid]);
        }

        for (int l=0; l<=m->L; ++l){ free(local.z[l]); free(local.a[l]); free(local.dz[l]); }
        free(local.z); free(local.a); free(local.dz);
    }

    for (int l=1;l<=m->L;l++){
        int in = m->sizes[l-1], out = m->sizes[l];
        for (int i=0;i<out;i++){
            double s=0.0; for (int t=0;t<T;t++) s += gb_thr[t][l-1][i];
            m->b[l-1][i] -= lr * (float)(s / D->n_samples);
        }
        for (int i=0;i<out;i++){
            for (int j=0;j<in;j++){
                double s=0.0;
                for (int t=0;t<T;t++) s += gW_thr[t][l-1][i*in + j];
                m->W[l-1][i*in + j] -= lr * (float)(s / D->n_samples);
            }
        }
    }

    double t1 = now_sec();

    for (int t=0;t<T;t++){
        for (int l=1;l<=m->L;l++){
            free(gW_thr[t][l-1]);
            free(gb_thr[t][l-1]);
        }
        free(gW_thr[t]); free(gb_thr[t]);
    }
    free(gW_thr); free(gb_thr);

    return t1 - t0;
}

//procjena
static double evaluate_accuracy(const MLP *m, const Dataset *D, int n_threads) {
    int correct = 0;
    #pragma omp parallel for num_threads(n_threads) reduction(+:correct) schedule(static)
    for (int i=0;i<D->n_samples;i++){
        float probs[32];
        mlp_forward_one(m, &D->X[(size_t)i*D->n_features], probs);
        int pred=0; float best=probs[0];
        for (int k=1;k<m->sizes[m->L];k++) if (probs[k]>best) { best=probs[k]; pred=k; }
        if (pred == D->y[i]) correct++;
    }
    return (double)correct / D->n_samples;
}

//argumenti
typedef struct {
    const char *train_csv;
    const char *test_csv;
    int n_epochs;
    float lr;
    int n_threads;
    int n_hidden;
    int hidden[8]; // do 8 slojeva radi jednostavnosti
} Args;

static void usage(const char *prog){
    fprintf(stderr,
        "Usage:\n"
        "  %s --train mnist_train.csv --test mnist_test.csv \\\n"
        "     --layers 128,64 --epochs 5 --lr 0.05 --threads 4\n\n"
        "Parametri:\n"
        "  --train   putanja do train CSV (label,x1..x784)\n"
        "  --test    putanja do test  CSV\n"
        "  --layers  npr 128,64 (skriveni slojevi); izlaz je fiksno 10\n"
        "  --epochs  broj epoha (default 3)\n"
        "  --lr      learning rate (default 0.05)\n"
        "  --threads broj niti za paralelnu verziju (default 4)\n", prog);
}

static void parse_layers(const char *s, int *out, int *n){
    *n = 0;
    const char *p=s;
    while (*p && *n<8){
        out[*n] = (int)strtol(p, (char**)&p, 10);
        (*n)++;
        if (*p==',') p++;
        else break;
    }
}

static int parse_args(int argc, char **argv, Args *A){
    memset(A,0,sizeof(*A));
    A->n_epochs = 3;
    A->lr = 0.05f;
    A->n_threads = 4;
    for (int i=1;i<argc;i++){
        if (!strcmp(argv[i],"--train") && i+1<argc) A->train_csv=argv[++i];
        else if (!strcmp(argv[i],"--test") && i+1<argc) A->test_csv=argv[++i];
        else if (!strcmp(argv[i],"--layers") && i+1<argc) parse_layers(argv[++i], A->hidden, &A->n_hidden);
        else if (!strcmp(argv[i],"--epochs") && i+1<argc) A->n_epochs=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--lr") && i+1<argc) A->lr=(float)atof(argv[++i]);
        else if (!strcmp(argv[i],"--threads") && i+1<argc) A->n_threads=atoi(argv[++i]);
        else { usage(argv[0]); return -1; }
    }
    if (!A->train_csv || !A->test_csv || A->n_hidden<=0){
        usage(argv[0]); return -1;
    }
    return 0;
}

//main
int main(int argc, char **argv){
    //reseed stavljamo i prije sekvncijalnog i prije paralelnog mlp_create
    srand(123);

    Args A; if (parse_args(argc, argv, &A)!=0) return 1;

    Dataset Tr={0}, Te={0};
    if (load_csv(A.train_csv, &Tr)!=0){ fprintf(stderr,"greska load train\n"); return 2; }
    if (load_csv(A.test_csv,  &Te)!=0){ fprintf(stderr,"greska load test\n");  free_dataset(&Tr); return 3; }
    if (Tr.n_features != Te.n_features){ fprintf(stderr,"train/test mismatch u broju feature-a\n"); return 4; }

    int input_dim = Tr.n_features;
    int output_dim = 10;

    //sekvencijalno (1 nit)- isti seed za poređenje 
    srand(123);
    MLP net = mlp_create(input_dim, A.hidden, A.n_hidden, output_dim);

    double t_seq = 0.0;
    for (int e=0;e<A.n_epochs;e++){
        double t = train_epoch(&net, &Tr, A.lr, 1, 0);
        t_seq += t;
        double acc = evaluate_accuracy(&net, &Te, 1);
        printf("[SEQ] ep %d/%d  time=%.3fs  test_acc=%.3f\n", e+1, A.n_epochs, t, acc);
    }

    //paralelno (N niti)- isti seed nova mreža
    mlp_free(&net);
    srand(123);
    net = mlp_create(input_dim, A.hidden, A.n_hidden, output_dim);

    double t_par = 0.0;
    for (int e=0;e<A.n_epochs;e++){
        double t = train_epoch(&net, &Tr, A.lr, A.n_threads, 1);
        t_par += t;
        double acc = evaluate_accuracy(&net, &Te, A.n_threads);
        printf("[PAR] Ep %d/%d  time=%.3fs  test_acc=%.3f  (threads=%d)\n",
               e+1, A.n_epochs, t, acc, A.n_threads);
    }

    printf("\nrezime (po epohi avg)\n");
    printf("sekvencijalno: %.3fs/ep   paralelno (%d niti): %.3fs/ep   ubrzanje: %.2fx\n",
           t_seq/A.n_epochs, A.n_threads, t_par/A.n_epochs, (t_seq>0? (t_seq/t_par):0.0));

    free_dataset(&Tr); free_dataset(&Te); mlp_free(&net);
    return 0;
}

