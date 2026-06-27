# OpenMP MNIST MLP Parallel Training

Multilayer perceptron for MNIST in C, parallelized with OpenMP. It runs a sequential baseline and an OpenMP version of training and evaluation, then prints the average epoch time and the speedup.

## Project structure

- `mlp_omp.c` - MLP implementation, CSV loader, sequential training path, and OpenMP training path.
- `run_bench.sh` - benchmark script for multiple layer/thread configurations.
- `results.csv` - captured benchmark results.
- `docs/openmp-mnist-mlp-report.pdf` - original project report.

## Requirements

- GCC or Clang with OpenMP support.
- POSIX shell for `run_bench.sh`.
- MNIST CSV files in `label,pixel1,...,pixel784` format.

`mnist_train.csv` is not in the repo because it is over GitHub's 100 MB file limit. Put `mnist_train.csv` and `mnist_test.csv` in the repo root before running.

## Build

```sh
make
```

## Run

```sh
./mlp_omp --train mnist_train.csv --test mnist_test.csv --layers 128,64 --epochs 5 --lr 0.05 --threads 4
```

## Benchmark

```sh
make bench > results.csv
```

## How it is parallelized

- Training uses OpenMP to distribute samples across worker threads.
- Each thread accumulates local gradients and the program combines them before updating weights.
- Evaluation uses an OpenMP parallel loop with a reduction over correct predictions.
