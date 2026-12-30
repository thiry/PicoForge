CC = gcc
BASEFLAGS = -O3 -std=gnu11 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter
SIMDFLAGS = $(BASEFLAGS) -fopt-info-vec-optimized=build/vec.log
SCALARFLAGS = $(BASEFLAGS) -DSCALAR -fno-tree-vectorize -fno-tree-slp-vectorize
LDLIBS = -lm

.NOTPARALLEL:

.PHONY: all test train bench analyze clean

all: test

build/golf: golf.c
	@mkdir -p build
	$(CC) $(SIMDFLAGS) golf.c -o build/golf $(LDLIBS)

build/golf_scalar: golf.c
	@mkdir -p build
	$(CC) $(SCALARFLAGS) golf.c -o build/golf_scalar $(LDLIBS)

test: build/golf build/golf_scalar
	./build/golf_scalar test
	./build/golf test

train: test
	./build/golf train 4

bench: train
	python3 tools/bench.py

analyze: bench
	python3 tools/analyze.py

clean:
	rm -rf build
