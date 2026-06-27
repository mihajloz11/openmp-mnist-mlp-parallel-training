CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -fopenmp
LDLIBS ?= -lm

TARGET := mlp_omp

.PHONY: all bench clean

all: $(TARGET)

$(TARGET): mlp_omp.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

bench: $(TARGET)
	bash run_bench.sh

clean:
	rm -f $(TARGET) *.o
