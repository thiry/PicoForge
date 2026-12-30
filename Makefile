CC = gcc
BASEFLAGS = -O3 -std=gnu11 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter
SIMDFLAGS = $(BASEFLAGS) -fopt-info-vec-optimized=build/vec.log
SCALARFLAGS = $(BASEFLAGS) -DSCALAR -fno-tree-vectorize -fno-tree-slp-vectorize
LDLIBS = -lm

.NOTPARALLEL:

.PHONY: all test train bench analyze clean

all: test

build/picoforge: picoforge.c
	@mkdir -p build
	$(CC) $(SIMDFLAGS) picoforge.c -o build/picoforge $(LDLIBS)

build/picoforge_scalar: picoforge.c
	@mkdir -p build
	$(CC) $(SCALARFLAGS) picoforge.c -o build/picoforge_scalar $(LDLIBS)

test: build/picoforge build/picoforge_scalar
	./build/picoforge_scalar test
	./build/picoforge test

train: test
	./build/picoforge train 4

bench: train
	python3 tools/bench.py

analyze: bench
	python3 tools/analyze.py

clean:
	rm -rf build
