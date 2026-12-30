# PicoForge

PicoForge is a tiny, self-contained software forge implemented in a single C file (`picoforge.c`, 677 lines, 39,804 bytes): a self-hosting Meta II metacompiler, a small vector bytecode VM, and reverse-mode automatic differentiation with OpenMP-parallel training. Its only runtime dependencies are the C standard library, `libm`, and OpenMP.

It combines:

1. A **7-instruction vector-register virtual machine (VM)** with a symbol-addressable memory **pool** and an S-expression assembler with sliding-window (*peephole*) optimization.
2. A **19-instruction Meta II metacompiler** that recompiles its own grammar to a byte-identical fixed point and compiles a **K-like grammar** (`k.meta`) into a K source compiler (`kcompiler.m2`), which compiles an autoencoder expression (`model.k`) into VM assembly and bytecode — executed entirely by the C runtime at program startup, with no hand-written C parser for K or VM assembly.
3. A **reverse-mode automatic differentiation (AD) tape** with preallocated storage, vectorized via `#pragma omp simd` and parallelized across samples with per-thread gradient buffers, coupled to the **Adam** optimizer.
4. Automated **unit, compiler-equivalence, self-hosting fixed-point, and finite-difference gradient checks**, a **16-seed Iris autoencoder benchmark** with PCA/Eckart–Young reference bounds, and **CPU microbenchmarks** separating SIMD vectorization, thread scaling, and P/E hybrid-core effects.

All software files are distributed under the **MIT License** (see `Licence.txt` and `LICENSE`).

---

## 1. Quick start (read the `make` note first)

> **Note on bare `make` in this repository.** The default target is `all: test`, so bare `make` and `make test` are identical (scalar and SIMD builds and self-tests). Use explicit targets for longer runs: `make train`, `make bench`, `make analyze`. `make clean` removes only `build/`.

Minimal verification (about 2–5 seconds on a modern x86-64 CPU):

```sh
make test
```

Expected terminal output (two lines — scalar binary first, SIMD binary second; relative gradient error printed to 6 significant digits):

```text
tests OK (unit=0 comp_out=0 comp_grad=0 grad_rel=1.21587e-10 fixed=1)
tests OK (unit=0 comp_out=0 comp_grad=0 grad_rel=1.21587e-10 fixed=1)
```
(The exact last digits of `grad_rel` may vary slightly with CPU FMA/AVX instruction set; the pass threshold asserted by `picoforge.c` is `1e-7`, and `picoforge.c` returns exit code `0` on success and `1` on failure.)

One-command automated check (standard-library Python 3 only; runs `make test`, asserts the metrics in `build/metrics.txt`, and runs the 16-seed Iris training **twice** to prove bit-identical `seeds.csv`, `weights.csv`, `history.csv`, and `latent.csv`):

```sh
python3 reproduce.py
```

Fast smoke version (~2 seconds, uses `PICOFORGE_SEEDS=4 PICOFORGE_EPOCHS=800` for the determinism runs):

```sh
python3 reproduce.py --quick
```

---

## 2. Dependencies

### Core C software (`make test`, `make train`, `./build/picoforge build|test|train|benchone|trainbench`)
- **C compiler**: `gcc` with C11 + OpenMP support (tested with **GCC 15.3.1** on Linux x86-64, Fedora/RHEL family).
- **Standard/POSIX environment**: `libc`, `libm`, `libgomp` (OpenMP), POSIX `mkdir("build", 0755)` (created automatically by the binary itself, no shell needed to create `build/`), and `make`. CPU model reporting reads `/proc/cpuinfo` on Linux and falls back gracefully to a placeholder string if absent.
- **Python**: not needed to compile or run `picoforge` itself.
- **Hardware**: any x86-64 CPU (SSE2 baseline) if built without `-march=native`, or native ISA when `-march=native` is used. Not tied to the reference CPU for correctness tests.

### Optional benchmark driver (`make bench` → `tools/bench.py`)
- **Python 3 standard library only** (`csv`, `json`, `os`, `statistics`, `subprocess`, `sys`, `pathlib` — tested with **Python 3.14.10**).
- **`taskset`** from `util-linux` (CPU affinity pinning on Linux). **Important**: `tools/bench.py` pins processes to logical CPU lists hardcoded for the reference laptop CPU (Intel Core i5-1335U: 2 P cores with SMT = logical CPUs 0–3, 8 E cores = logical CPUs 4–11). On any other CPU topology, **edit `TOPOS` in `tools/bench.py`** before running `make bench` (see Section 6).

### Optional analysis, statistics and BLAS reference (`make analyze` or `python3 tools/analyze.py`)
- **Python 3** packages: `numpy`, `scipy`, `scikit-learn` (for `silhouette_score`), `matplotlib`, and `threadpoolctl` (to bound BLAS thread pools during reference benchmarks).
- Reference versions on the development machine: Python 3.14.10, NumPy 2.5.0, SciPy 1.18.0, scikit-learn 1.9.0, Matplotlib 3.10.9, threadpoolctl 3.6.0.
- `tools/analyze.py` runs the **NumPy/OpenBLAS reference computation live** via `threadpoolctl` (the reference BLAS throughput therefore reflects your local BLAS library and CPU). It also computes Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`), silhouette scores, bootstrap confidence intervals, and writes LaTeX macros, tables, and plots. **Labels produced by `tools/analyze.py` plots and tables are in French** (they were written for the original French report); the English figures in the SoftwareX manuscript are rendered from the exact same computed metrics (`build/results.tex`, `build/analysis.json`) with English labels. Numerical macros in `build/results.tex` and values in `build/analysis.json` are language-independent.
- LaTeX (`pdflatex`) is **not required** to use or reproduce any result of the software.

### Clang note
`picoforge.c` uses `#include <omp.h>` and OpenMP pragmas. On systems with Clang, install an OpenMP runtime and headers (e.g., `libomp` / `libomp-dev` / `libomp-devel`) and compile with `-Xpreprocessor -fopenmp` or `-fopenmp` as appropriate for your distribution. Clang was **not** tested in our reference environment (no `libomp` installed there); all verification numbers reported here were obtained with GCC.

---

## 3. Repository layout

| Path | Role |
|---|---|
| `picoforge.c` | Entire software system (677 lines): VM, pool, assembler, Meta II interpreter and bootstrap, tape AD, Adam, tests, training, benchmark workers |
| `Makefile` | Build targets (`build/picoforge`, `build/picoforge_scalar`, `test`, `train`, `bench`, `analyze`, `clean`) |
| `meta2.meta` | Meta II metacompiler grammar in Meta II (33 lines, compiled to 165 instructions) |
| `boot.m2s` | Hand-written Meta II assembler program used to bootstrap the compiler binary |
| `k.meta` | K-like expression grammar in Meta II (14 lines, 501 bytes; compiles to `kcompiler.m2`, 113 instructions / 1,039 bytes) |
| `model.k` | Autoencoder loss/model program in the K-like language (58 characters) |
| `ref.asm` | Hand-written 13-instruction VM assembly reference for the same 4→2→4 loss |
| `data/iris.csv` | Fisher Iris dataset: 150 rows, 5 comma-separated fields per row (`sepal length, sepal width, petal length, petal width, class_label` with class labels `0,1,2` and no header line) |
| `tools/bench.py` | CPU microbenchmark driver (scalar vs SIMD, inference vs tape gradient, topology/thread scaling, training speedup, PCA/BLAS helper data); writes `build/bench_scalar.csv`, `build/bench_simd.csv`, `build/train_bench.csv`, `build/bench_meta.json` |
| `tools/analyze.py` | Post-processing and statistical analysis; reads CSVs and benchmark files from `build/`, computes PCA/Eckart–Young reference bounds and BLAS reference, writes `build/results.tex` (198 macros), `build/analysis.json`, 5 tables and 4 figures |
| `reproduce.py` | Standard-library Python automated verification + two-run determinism checker |
| `docs/REPRODUCIBILITY.md` | Verified commands, reference SHA-256 digests, determinism conditions and portability matrix |
| `Licence.txt`, `LICENSE` | MIT license text (`Licence.txt` is the exact filename required by SoftwareX templates) |
| `CITATION.cff`, `.zenodo.json` | Citation File Format metadata and Zenodo GitHub-archive metadata (no DOI is pre-assigned; Zenodo mints one upon archiving a release) |
| `SHA256SUMS` | SHA-256 digests of the canonical source, grammar and data files for integrity checking (`sha256sum -c SHA256SUMS`) |

The core source and grammar files above are byte-identical to those used to produce all results reported in the manuscript.

---

## 4. Building and CLI reference

### Compiler flags in `Makefile`
- SIMD binary `build/picoforge`: `gcc -O3 -std=gnu11 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -fopt-info-vec-optimized=build/vec.log picoforge.c -o build/picoforge -lm` (vectorization log written to `build/vec.log`).
- Scalar binary `build/picoforge_scalar`: same base flags plus `-DSCALAR -fno-tree-vectorize -fno-tree-slp-vectorize` (disables explicit SIMD macros and auto-vectorization for a true scalar reference).

Manual compilation examples (all tested):
```sh
mkdir -p build
gcc -O3 -std=gnu11 -march=native -fopenmp picoforge.c -o build/picoforge -lm
gcc -O3 -std=gnu11 -march=native -fopenmp -DSCALAR -fno-tree-vectorize -fno-tree-slp-vectorize picoforge.c -o build/picoforge_scalar -lm
# Portable x86-64 generic (SSE2 baseline, strict C11) builds also compile and pass tests:
gcc -O3 -std=c11 -fopenmp -Wall -Wextra -Werror picoforge.c -o build/picoforge_c11 -lm
```

### `picoforge` command-line interface
Usage line emitted on missing/unknown arguments (exit code 2):
`usage: picoforge {build|test|train|bench|benchone|trainbench}`

| Command | Arguments and defaults | What it does / outputs |
|---|---|---|
| `build` | none | Runs the full bootstrap chain at runtime (`boot.m2s` → Meta II fixed point → `kcompiler.m2` → compiles `model.k` → assembles and optimizes `model.vm`) and writes compiler/VM artifacts to `build/`. Exits 0. |
| `test` | none | Runs all automated checks, writes `build/iris_init.pool`, `build/split.csv`, and truncates then writes 22 keys to `build/metrics.txt`; prints `tests OK (...)` and returns `0` (`1` on failure). |
| `train [T]` | `T` threads, default `4`; environment overrides `PICOFORGE_EPOCHS` (default `8000`) and `PICOFORGE_SEEDS` (default `16`) | Runs the full Iris 4→2→4 experiment with best-validation checkpointing per seed; writes `build/history.csv`, `build/seeds.csv`, `build/weights.csv`, `build/latent.csv`, `build/norm.txt`, `build/iris_best.pool`, and **appends** 27 metric lines (7 build + 20 training/CPU) to `build/metrics.txt`. Progress lines `seed ... best_ep=... val=... test=...` are printed on **stderr**. |
| `bench` | none | Equivalent to `python3 tools/bench.py` (requires `taskset` and compatible `TOPOS`; see Section 6). |
| `benchone d h B iters T back` | `d` input dim, `h` hidden dim, `B` batch/sample count, `iters` timed iterations, `T` threads, `back` = `0` (inference) or `1` (forward+gradient tape) | Microbenchmark worker normally called by `tools/bench.py`. Requires `build/model.vm` (run `./build/picoforge build` first). Runs `iters/4 + 1` warmup iterations and `iters` timed iterations; prints `<samples_per_sec> <checksum>`. |
| `trainbench d h ntrain epochs T` | `d`, `h` dimensions; `ntrain` training samples; `epochs` Adam epochs; `T` threads | Training microbenchmark worker normally called by `tools/bench.py` (validation sample count is fixed to 16 internally, validation interval 1000 epochs, `hf=NULL` so no per-epoch logging or extra log barrier). Requires `build/model.vm`. Prints wall time in seconds. |

Examples of portable worker runs without `taskset` (after `./build/picoforge build`):
```sh
./build/picoforge benchone 32 8 1024 160 1 1
./build/picoforge benchone 32 8 1024 160 4 1
./build/picoforge trainbench 4 2 102 8000 4
```

**Working directory and exit codes**: always run `./build/picoforge ...` and `make ...` from the **top-level repository root**, never from inside `build/`. The binary opens `boot.m2s`, `meta2.meta`, `k.meta`, `model.k` and `ref.asm` (plus `data/iris.csv` for `test`/`train`, and `tools/bench.py` for `picoforge bench`) by paths relative to the current working directory, and writes outputs into `build/` relative to it. Only `test` uses its exit code as a test pass/fail verdict (`0` pass, `1` failed assertion, `2` usage error); `build`, `train`, `benchone` and `trainbench` return `0` on normal completion.

**Note on `build/metrics.txt` (exact measured line counts)**: `picoforge test` truncates the file to zero length and writes **22 lines** (`make test` runs `picoforge_scalar test` then `picoforge test`, each truncating, so afterwards the file contains the 22 lines of the SIMD run). `picoforge build` **appends 7 lines** (the `build_all` metrics: `m2_meta_instr`, `m2_k_instr`, `m2_k_bc_bytes`, `vm_instr_raw`, `vm_instr_opt`, `vm_ref_instr`, `vm_bc_bytes`). `picoforge train T` **appends 27 lines** (those same 7 build lines plus 20 lines: `best_seed`, `iris_train_mse`, `iris_val_mse`, `iris_test_mse`, 12 `iris_*_r2_*` values, `cpu_threads_max`, `train_parallel_threads`, `train_wall_s` and `cpu_model`). Consequently `make train` (which runs `test` then `train 4`) leaves **49 lines** in `build/metrics.txt`, and two consecutive `train` runs append duplicate keys. Parsers should take the last occurrence of each key (this is what `reproduce.py` does via `dict(line.split("=", 1) for line in ...)`).

---

## 5. Software architecture and functionalities

### Four-stage compilation and execution pipeline
At the start of `build`, `test`, and `train`, the runtime compiles everything from the source grammar files — there is no precompiled parser hard-coded in C:

```text
 boot.m2s (manual Meta II bootstrap)
      |
      v
 m0 (assembled Meta II binary)  -- runs meta2.meta (33 lines) --> meta2.s1
      |                                                              |
      |  (self-recompilation via meta2.s1 -> meta2.s2, compared byte for byte)
      v
 m2 (fixed-point compiler, 165 instr.)
      |  -- runs k.meta (14 lines) -->
 kcompiler.m2 (113 instr., 1039 bytes)
      |  -- compiles model.k (58 chars) -->
 model.vm.s (S-expression assembly, 33 instructions)
      |  -- S-expression assembler + peephole window -->
 model.vm (VM bytecode, 25 instructions, 620 bytes)
      |
      v
 Vector VM (7 instructions) + symbol pool + reverse-mode AD tape + Adam (OpenMP + omp simd)
```

### VM and pool
- **Seven VM instructions** (enum values 1–7): `ld`, `st`, `dot`, `add`, `sub`, `relu`, `sqr`. (`O_LEAF=8` is an internal tape-leaf marker, not a user instruction.)
- Instructions operate on vector-valued VM registers (`ld`/`st` to named pool symbols with offsets, elementwise `add`/`sub`, matrix–vector / inner-product `dot` depending on operand lengths, `relu`, and elementwise `sqr`).
- The **pool** is a single contiguous `double` array holding symbol-addressable regions (`W1`, `B1`, `W2`, `B2`, `CUR`, `TGT`, `OUT`, weights, gradients/Adam state, dataset and targets, normalization parameters), described by a symbol table (`name, offset, length`).
- **S-expression assembler + peephole**: `model.k` compiles to 33 S-expression instructions; peephole elimination reduces this to 25 instructions (620-byte binary), functionally bit-identical to the hand-written 13-instruction `ref.asm` (`compiler_diff_out = 0`, `compiler_diff_grad = 0`). `model.k` is written with explicit parentheses because `k.meta` is a compact LL-style grammar without multi-level operator precedence.

### Self-hosting Meta II
- The 19-instruction Meta II machine (`M_ADR` … `M_END`, including `M_OUT` output emission) interprets compiled rule bytecode (`kcompiler.m2` / Meta II compiler binary).
- `build` verifies:
  - `meta2_fixed_point = 1`: `meta2.s1` (compiler compiled by `m0`) and `meta2.s2` (compiler compiled by `meta2.s1`) are byte-identical (2,589 bytes each);
  - `meta2_canon = 1`: canonical equivalence with bootstrap source ignoring whitespace differences;
  - `kcompiler_roundtrip = 1`, `vm_bin_roundtrip = 1`, `pool_bin_roundtrip = 1`: bit-exact binary serialization and reload of compiler, VM program, and pool.

### Reverse-mode tape AD and Adam training
- A bump-allocated tape records primitive vector operations (`ld`, `dot`, `add`, `sub`, `relu`, `sqr` and leaf nodes). Gradients are accumulated in reverse order into preallocated per-thread gradient arrays (`G`) — **zero heap allocation per sample or per tape node**.
- Parallelism is two-level and deterministic for a fixed thread count `T`:
  - Inner vector loops use `#pragma omp simd` (macro `VEC`).
  - Sample loops in `batch_loss_grad`/`train_run` use `#pragma omp parallel` with `#pragma omp for schedule(static)` and per-thread VM and gradient buffers. Partial losses and gradients are reduced in **fixed thread-index order** (`t = 0 .. T-1`).
  - Optimizer updates (Adam with bias correction) use `#pragma omp for schedule(static)` over parameters `p = 0 .. np-1`; each thread reduces the gradient of its assigned parameter by summing the private buffers in **fixed thread order** (`t = 0 .. T-1`) and updates that parameter in place, so weight trajectories do not depend on race scheduling.
  - For `history.csv` logging (`hf != NULL`), an explicit OpenMP barrier is inserted right after the per-thread loss publication on logged epochs (`ep==1 || ep % val_every == 0 || ep==epochs`) so the reported epoch training loss is complete and deterministic. This barrier is skipped in `trainbench` (`hf == NULL`, where `val_every=1000`), so microbenchmarks have no extra synchronization overhead.

### Automated checks (`picoforge test`, `make test`)
Run identically on `build/picoforge_scalar` and `build/picoforge`:

| Check | Metric key(s) | Pass criterion / reference value |
|---|---|---|
| Self-hosting fixed point | `meta2_fixed_point` | `1` |
| Bootstrap canonical equivalence | `meta2_canon` | `1` |
| Binary reload of compiler / VM / pool | `kcompiler_roundtrip`, `vm_bin_roundtrip`, `pool_bin_roundtrip` | `1` each |
| VM vector unit test (11 instructions on known vectors) | `unit_vm_err` | `0` |
| Compiled K model vs hand-written `ref.asm` (outputs and gradients over 5 samples) | `compiler_diff_out`, `compiler_diff_grad` | `0`, `0` |
| Tape gradients vs centered finite differences (`eps=1e-6`, 4→2→4, 22 weights, 10 samples) | `grad_max_abs`, `grad_max_rel` | max abs `1.48e-11`, max rel `1.22e-10` (threshold `1e-7`) |
| VM forward loss vs direct C math (`dense_fwd`) | `vm_math_mse_diff` | `≤ 1.11e-16` (threshold `1e-12`) |
| Same compiled `model.vm` reused on 6→3→6 synthetic task (45 weights, no recompilation) | `gen_6_3_6_grad_rel` | `6.59e-9` (threshold `1e-7`) |
| Learning on 6→3→6 synthetic task (400 epochs, Adam) | `gen_6_3_6_val0`, `gen_6_3_6_val1` | val MSE drops from `1.279` to `0.541` (−57.7%; asserted `< 0.5 ×` initial) |

Because `model.vm` contains only pool-relative symbol references and generic instructions, the **exact same compiled binary `model.vm`** executes both the 4→2→4 Iris network and the 6→3→6 synthetic network by re-pointing pool symbols — no recompilation of the model is required when dimensions change.

---

## 6. Iris benchmark protocol and expected results

### Experimental protocol (implemented in `iris_setup` and `cmd_train`)
- **Dataset**: Fisher's Iris (`data/iris.csv`, 150 samples × 4 features, 50 samples per class, labels 0, 1, 2).
- **Stratified split without leakage**: for each class `c ∈ {0,1,2}`, the 50 indices are shuffled with a deterministic per-class PRNG (`seed = 4242 + 99*c`) and split into 34 train, 8 validation, 8 test → **102 train** (`IrisTrN`), **24 validation** (`IrisVaN`), **24 test** (`IrisTeN`). The exact mapping is recorded in `build/split.csv` (`pos,orig,label,split`).
- **Min-max normalization fitted on training split only**: per-feature `min` and `1/(max-min)` are computed from the 102 training samples only (saved in `build/norm.txt` as two columns `min` and `scale`, i.e., `z = (x - min)*scale`); both network input and reconstruction target (`TGT`) are this normalized 4-vector.
- **Model**: 4→2→4 dense bottleneck autoencoder (`22` parameters: `W1` 4×2, `B1` 2, `W2` 2×4, `B2` 4) with `relu` hidden activation (`model.k`).
- **Optimization**: Adam with `lr = 0.01`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8` and bias-corrected step `alpha`, mean squared loss scaled by `1/(ntrain*d)` (`sc = 1.0/(ntrain*d)`); batch = all 102 training samples (sample-parallel full-batch loss and gradient), `8000` epochs, validation and checkpointing evaluated at epoch 1 and every `20` epochs (`ep==1 || ep%val_every==0 || ep==epochs`, i.e., 401 logged epochs per seed, `16 × 401 = 6416` data rows in `history.csv`); best checkpoint retained by minimum validation MSE (`best_ep`, `best_val`).
- **16 seeds** `s = 0..15` (Box–Muller normal initialization from seed-dependent PRNG streams), executed serially one seed after another; parallelism (`T`) is inside each seed's training epoch (`./build/picoforge train 4` or `make train`). Total processed training samples across 16 seeds = `16 × 102 × 8000 ≈ 13.06 M`.
- **Reference PCA / Eckart–Young bound**: PCA is computed by `tools/analyze.py` from the training split; rank-2 projection test MSE is the Eckart–Young optimal linear rank-2 bound (`0.00287237`). Rank-1 linear baseline MSE is `0.0118267` (test).

### Expected results on the reference machine (Linux, GCC 15.3.1, `train 4`)
Reproducing the full run takes roughly 5–7 seconds on the reference laptop and produces the following (`seeds.csv`, `weights.csv`, `history.csv`, `latent.csv` are bit-identical run to run at `T = 4`; exact reference SHA-256 digests are in `docs/REPRODUCIBILITY.md`):

| Quantity | Value |
|---|---|
| Autoencoders in rank-2 basin vs rank-1 trap | **14** basins (87.5%) vs **2** traps (12.5%) — trap seeds: **3 and 10** |
| Rank-2 basin test MSE (median [Q1, Q3]) | **0.00287264** ([0.00287016, 0.00291013]), vs PCA rank-2 test MSE **0.00287237** (`+0.01%` on median; 8 fully converged seeds median **0.00287105**) |
| Trap test MSE mean (seeds 3, 10) | **0.0118145**, within **0.184%** of the closed-form rank-1 linear bound `(tr(C) - λ1)/4` (`0.0118111` train bound) — explained by dying ReLU hidden unit collapsing bottleneck rank from 2 to 1 |
| Trap training MSE at epoch 8000 (from `history.csv`) | `0.0118124` |
| Seed selected by best validation (`BestSeedNum`) | Seed **4** (`best_ep = 820`): train MSE `0.00428136`, val MSE **`0.00231238`** (−10.7% vs PCA val `0.00258846`), test MSE **`0.00338935`** (+18% worse than PCA test `0.00287237`) |
| Best-test seed (for diagnostic transparency only) | Seed **13**, test MSE `0.00274949` (−4.28% vs PCA test) — selected on test, *not* a deployable model choice |
| Statistical significance of best-val vs PCA | Wilcoxon signed-rank across 16 seeds: val `p = 0.36`, test `p = 0.101` — neither significant; bootstrap CIs for val/test differences cross zero |
| Silhouette (test set, class labels, 2D latent) | AE `0.4674`, PCA rank-2 `0.4806`, rank-1 `0.5923` (4D baseline `0.4442` on test / `0.4551` full data) — low-dimensional projection geometry, not improved cluster separation |

The main scientific lesson of the benchmark is about **small-validation-set selection bias and non-smooth ReLU optimization**: apparent −10.7% validation improvement turns into +18% test degradation on 24 examples. The benchmark/results are discussed in the accompanying technical report (kept separate from this source repository).

### How to change the scale quickly
For a fast smoke run without editing code:
```sh
PICOFORGE_SEEDS=2 PICOFORGE_EPOCHS=1000 ./build/picoforge train 4
```
(remember to run plain `./build/picoforge train 4` again afterwards to restore the full 16-seed outputs). Note that `train` is specifically wired to the Iris 102/24/24 split constants (102/24/24 and `s < 102`, `s < 126` cutoffs); arbitrary datasets or other sample counts are used through the library functions `pool_base`, `train_run`, and `sample_pass` (as demonstrated by the 6→3→6 synthetic test in `cmd_test`), not through the `train` CLI.

---

## 7. Microbenchmarks and hardware-topology caveat

`make bench` runs `python3 tools/bench.py`, which uses:
- `WORKLOADS`: `(w0, d=4, h=2, B=256, it_inf=1800, it_tape=350)`, `(w1, 32, 8, 1024, 160, 50)`, `(w2, 64, 16, 2048, 50, 16)` (names `w0_4x2x4`, `w1_32x8x32`, `w2_64x16x64`);
- `TOPOS` (CPU lists passed to `taskset -c` and `OMP_PLACES`, with `OMP_PROC_BIND=true`):
  - `"P2"` → `"0,2"` (two physical P cores on i5-1335U, logical CPUs 0–3 are P-core SMT threads), thread counts `[1, 2]`;
  - `"E8"` → `"4,5,6,7,8,9,10,11"` (eight E cores), thread counts `[1, 2, 4, 8]`;
  - `"H10"` → `"0,2,4,5,6,7,8,9,10,11"` (10 physical P+E cores without SMT siblings), thread counts `[1, 2, 4, 8, 10]`.
- **7 AB/BA pairs** per point per binary (`PAIRS = 7`) alternating scalar and SIMD order to cancel thermal drift, taking the **best (maximum throughput)** sample count of the 7 runs; 66 total configurations per binary (`bench_scalar.csv`, `bench_simd.csv`), plus training benchmarks `train_bench.csv` (102 train samples, 8000 epochs, thread sweep on P2/E8/H10) and `bench_meta.json` (max scalar-vs-SIMD relative checksum discrepancy: `0`).

> **Adapting to your CPU**: before running `make bench`, open `tools/bench.py` and replace `TOPOS` CPU strings with logical CPU lists matching your machine (`lscpu -e` shows logical CPU IDs, cores, and sockets). Otherwise `taskset` may fail (`taskset: failed to set pid ... affinity`) or silently pin threads to unintended cores. Correctness (`make test`) and single runs of `benchone`/`trainbench` do not depend on `TOPOS`.

### Headline performance findings on i5-1335U (12 logical threads: 2 P cores with HT + 8 E cores)
- **SIMD gain at 1 thread** (`SCALAR` vs `SIMD` binary, ratio of best throughput): up to **2.35×** on P cores (`SimdTPMax`, workload `w2`) and **1.90×** on E cores (`SimdTEMax`).
- **Parallel scaling on 8 E cores (SIMD binary, E8)**: relative speedup up to **6.39×** for scalar reference (`ParESMax`) and **5.83×** for SIMD (`ParEMMax`); a small layer (`w0`, `d=4, h=2`) gets almost no single-thread SIMD gain (`SimdTWZeroInf` = `1.05×`) and is dominated by barrier overhead — parallelizing tiny per-sample vector kernels incurs synchronization friction.
- **Hybrid P/E training (`trainbench`, 102×8000 samples/epochs)**:
  - P2 peaks at `T=2` (**1.64×** over `T=1` P2 time `0.38 s`);
  - E8 peaks at `T=8` (**2.91×** over `T=1` E8 time `0.547 s` → **0.188 s**);
  - H10 peaks at `T=8` (**1.85×** speedup over its `T=1` baseline of `0.368 s`, minimum wall time `0.199 s`) and then drops at `T=10` to `0.240 s` (**1.53×**), reflecting scheduling contention when SMT siblings share P cores with E cores; per-seed average training time measured in `train 4` on our machine is `~0.40 s` (same order of magnitude as `trainbench`; differences come from 20-epoch validation/logging and CPU load).
- **Dense BLAS reference (honesty check)**: OpenBLAS (NumPy linked to OpenBLAS 0.3.33 via `scipy-openblas`, threads capped with `threadpoolctl`, dense matrix-matrix batches of 2,048 examples on `w2` $64\to16\to64$) is faster than the sample-by-sample interpreted VM: on 1 thread, OpenBLAS reaches `24.79` GFLOP/s (`\BlasWTwoTOneGf`) vs `2.02` GFLOP/s (`\VMWTwoPGf`) for our scalar VM on P2 at 1 thread (ratio **12.3×**). Our SIMD VM on 8 E cores reaches `10.2` GFLOP/s (`\VMEWTwoInfGFEight`), leaving OpenBLAS still **2.44×** faster than our SIMD VM on 8 E cores (`2.41×` faster even when OpenBLAS is capped at 4 threads, because tiny `64×16` GEMMs gain no speedup from 4 threads: `5.98M` vs `6.05M` examples/s). This is a dense GEMM bound, not an equal-scope program comparison; the VM's purpose is compactness, transparency, self-hosting and end-to-end verifiability. Breakdowns are reported by `tools/analyze.py` (see `docs/REPRODUCIBILITY.md`).

---

## 8. Determinism and reproducibility

1. **Training trajectory determinism at fixed `T`**: with `schedule(static)` sample partitioning, per-thread private gradient/loss buffers, and fixed-order reduction, repeated runs with the same `T`, compiler flags and CPU produce byte-identical `seeds.csv`, `weights.csv`, `history.csv` and `latent.csv`.
2. **Reference SHA-256 fingerprints** (`train 4`, full 16 seeds × 8000 epochs, GCC 15.3.1 `-O3 -std=gnu11 -march=native -fopenmp`, i5-1335U):
   - `seeds.csv`: `3bf0b6b1c1f4c905bb730086e44ff4b2991dc18e9ab23c79de44d7d9b8946538`
   - `weights.csv`: `4cd13bd565dde8f83701fe9519eb95bbdde32c07c5e9036808e1f53b44b9156c`
   - `history.csv`: `d33bba1a14b989df13d117914c4643347c603cb2c682918994da39118749a50a`
   - `latent.csv`: `5a167e4c199e119a91311aae3e9b03661be4359189941a06c6612476bb2beabe`
3. **Across different CPUs or compilers**: changing `T`, `-march` (e.g. AVX-512 vs AVX2, or disabling FMA with `-ffp-contract=off`), or compiler version can change floating-point summation/reduction order and therefore alter low-order bits of `seeds.csv`. Even in that case, two runs with identical settings must still match each other bit for bit — which is the invariant asserted by `reproduce.py` (it prints reference-hash comparison as an informational note, not a failure on non-reference hardware). Self-hosting compilation artifacts (`meta2.s1`, `meta2.s2`, `model.vm`, `kcompiler.m2`) are integer-exact byte sequences and independent of FPU rounding.
4. **Wall times** in `metrics.txt` (`train_wall_s`), `bench_*.csv` and BLAS reference macros vary naturally with machine load, frequency scaling and cooling; they are expected to vary, while all accuracy and structural invariants are asserted numerically.

---

## 9. Portability summary (verified builds)

| Build configuration | Command flags | Result |
|---|---|---|
| Reference native SIMD | `make test` (`-O3 -std=gnu11 -march=native -fopenmp`) | PASS on `picoforge_scalar` and `picoforge` (`grad_rel` ≈ `1.22e-10`) |
| Generic x86-64 SSE2 (no `-march=native`) | `gcc -O3 -std=gnu11 -fopenmp -Wall -Wextra` | Compiles cleanly, `test` PASS |
| Strict ISO C11 (no GNU extensions) | `gcc -O3 -std=c11 -fopenmp -Wall -Wextra -Werror` | Compiles cleanly, `test` PASS |
| Scalar build | `-DSCALAR -fno-tree-vectorize -fno-tree-slp-vectorize` | Compiles cleanly, `test` PASS |
| Clang + OpenMP | needs `libomp`/`omp.h` installed | Not tested in our environment (`omp.h` absent for Clang) |
| OS | Linux x86-64 tested; code uses POSIX `mkdir("build",0755)` (`<sys/stat.h>`), C11 + OpenMP and optional `/proc/cpuinfo` | Expected portable to other POSIX systems with GCC/OpenMP; untested on macOS/Windows (without `/proc/cpuinfo`, only the informational `cpu_model` key in `metrics.txt` falls back to `inconnu`, never affecting numbers) |

---

## 10. Limitations (stated explicitly)

- **Grammar scope**: `k.meta` supports only `relu`, `sqr`, unary backtick pool symbol loading (`` `SYM ``), and left/nested parenthesized binary `+`, `-`, `.` (dot). There are no operator precedence levels, no user-defined functions, no loops in K, and `model.k` must be explicitly parenthesized.
- **Compilation quality**: the compiled model uses 25 optimized VM instructions (620 bytes), versus 13 instructions in hand-tuned `ref.asm` — the compiler prioritizes transparency and self-hosting over optimal register allocation. No CSE or linear scan register allocation is performed beyond the sliding-window peephole.
- **Training mode**: batch loss/gradient is accumulated sample by sample over per-thread tapes rather than fused matrix–matrix GEMM microkernels; as a consequence it is substantially slower than OpenBLAS dense kernels on large layers (quantified above).
- **CLI scope**: `picoforge train` is dedicated to the Iris 102/24/24 experiment protocol; general dimension/loss experiments use the C API (`pool_base`, `train_run`, `sample_pass`) or `model.k` + `model.vm`.
- **Scientific scope**: this is a software/methodology proof-of-compactness and a controlled study of bottleneck rank dynamics and small-validation-set selection bias on 150 Iris samples — it does **not** claim state-of-the-art Iris classification or dimensionality reduction.

---

## 11. Relationship to TinyK

The author has previously published **TinyK** (`https://github.com/thiry/TinyK`, archived on Zenodo at DOI `10.5281/zenodo.25651909`), a separate **478-line C99 K interpreter** with a garbage-collected K runtime and a hand-written 64-8-1 backpropagation OCR experiment on the scikit-learn digits dataset. **TinyK and PicoForge are distinct software artifacts with separate codebases and architectures**: no source file is shared between them. TinyK evaluates K expressions directly inside a GC-managed interpreter for an OCR task; PicoForge compiles a K-like grammar *through a self-hosting Meta II compiler* down to bytecode for a *pool-based vector virtual machine*, executes reverse-mode AD on a preallocated tape, parallelizes training with OpenMP/SIMD, and studies bottleneck autoencoders on Iris. The common link is the design philosophy of K/incunabulum-sized array software.

---

## 12. Licenses, dataset attribution and citation

- **Software license**: MIT License for all source code, grammars, build files and scripts in this repository (`Copyright (c) 2026 Laurent Thiry`). Both `Licence.txt` and `LICENSE` are provided at the repository root (`Licence.txt` is required by the SoftwareX template instructions).
- **Dataset license and attribution**: `data/iris.csv` is Fisher's Iris dataset, originally published by R. A. Fisher (1936), *Annals of Eugenics* 7(2):179–188, obtained from the UCI Machine Learning Repository (`https://archive.ics.uci.edu/dataset/53/iris`, DOI `https://doi.org/10.24432/C56C76`), which distributes this dataset under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Please cite both Fisher (1936) and the UCI repository DOI when reusing the dataset.
- **Citation**: please cite the software using `CITATION.cff` or the archived release DOI.
