set -euo pipefail

TRAIN="./mnist_train.csv"
TEST="./mnist_test.csv"
EPOCHS=3
LR=0.05

# kombinovanje slojeva i niti
LAYERS_LIST=("64" "128,64" "256,128,64")
THREADS_LIST=(1 2 4)

# heather tabele (CSV)
echo "layers,threads,seq_s_per_ep,par_s_per_ep,speedup"

for L in "${LAYERS_LIST[@]}"; do
  for T in "${THREADS_LIST[@]}"; do
    OUT=$(./mlp_omp --train "$TRAIN" --test "$TEST" --layers "$L" --epochs $EPOCHS --lr $LR --threads $T)

    # izvuci liniju rezimea
    RES=$(echo "$OUT" | grep -F "=== Rezime (po epoch avg) ===" -n -A1 | tail -n1)
    SEQ=$(echo "$RES" | awk -F'Sekvencijalno: ' '{print $2}' | awk '{print $1}' | sed 's/s\/ep//')
    PAR=$(echo "$RES" | awk -F'Paralelno' '{print $2}' | awk '{print $3}' | sed 's/s\/ep//')
    SPD=$(echo "$RES" | awk -F'Ubrzanje: ' '{print $2}' | sed 's/x//')

    # citiraj layers jer sadrži zareze
    echo "\"$L\",$T,$SEQ,$PAR,$SPD"
  done
done

