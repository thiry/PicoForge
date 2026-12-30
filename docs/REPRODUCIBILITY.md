# Reproducibility and verification record (PicoForge v1.0.1)

This document records what was actually executed and verified on the software in this repository, how to reproduce it, and which numbers are deterministic versus environment-dependent.

## 1. Reference environment

- **CPU**: 13th Gen Intel(R) Core(TM) i5-1335U (`CPU max threads = 12` logical; 2 P cores with Hyper-Threading = logical CPUs 0–3, 8 E cores = logical CPUs 4–11).
- **OS / architecture**: Linux x86-64.
- **C compiler**: GCC 15.3.1 (`gcc (GCC) 15.3.1 20260722 (Red Hat 15.3.1-1)`), linking `libgomp` and `libm`.
- **Build flags** (from `Makefile`):
  - SIMD: `-O3 -std=gnu11 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -fopt-info-vec-optimized=build/vec.log`
  - Scalar: same plus `-DSCALAR -fno-tree-vectorize -fno-tree-slp-vectorize`
- **Python (only for `tools/analyze.py` and verification script)**: Python 3.14.10, NumPy 2.5.0, SciPy 1.18.0, scikit-learn 1.9.0, Matplotlib 3.10.9, threadpoolctl 3.6.0. `tools/bench.py` and `reproduce.py` use the Python standard library only.

## 2. Automated one-command verification

From a clean checkout of the repository (**run all commands from the repository root**, since `picoforge` opens `boot.m2s`, `meta2.meta`, `k.meta`, `model.k`, `ref.asm` and `data/iris.csv` relative to the current working directory; no `build/` directory is needed, `picoforge.c` creates it via `mkdir("build",0755)`):

```sh
python3 reproduce.py
```

Steps executed by `reproduce.py`:
1. `make test` — compiles `build/picoforge` and `build/picoforge_scalar` and runs `test` on both. Asserts two `tests OK` lines and exit code 0.
2. Reads `build/metrics.txt` (`picoforge test` truncates the file and writes 22 keys; `train` later appends 27 keys per run without truncating, so last-occurrence-wins parsing is used) and asserts:
   - `meta2_fixed_point = 1`, `meta2_canon = 1`;
   - `kcompiler_roundtrip = 1`, `vm_bin_roundtrip = 1`, `pool_bin_roundtrip = 1`;
   - `unit_vm_err < 1e-12`, `compiler_diff_out < 1e-12`, `compiler_diff_grad < 1e-12`;
   - `grad_max_rel < 1e-7`, `gen_6_3_6_grad_rel < 1e-7`, `gen_6_3_6_val1 < 0.5 * gen_6_3_6_val0`.
3. Runs `./build/picoforge train 4` **twice** with default `PICOFORGE_SEEDS=16`, `PICOFORGE_EPOCHS=8000` and asserts that all four files below have **identical SHA-256 hashes between run 1 and run 2**:
   - `build/seeds.csv`
   - `build/weights.csv`
   - `build/history.csv`
   - `build/latent.csv`
4. Prints reference-hash comparison notes and exits with `REPRODUCIBILITY CHECK PASSED` (exit code 0).

Options: `--quick` (4 seeds × 800 epochs for determinism check), `--threads T` (change training thread count `T`, default 4), `--bench` (also run `tools/bench.py` — only after editing `TOPOS` for your CPU topology).

## 3. Reference SHA-256 digests at fixed `T = 4`

On the reference environment (i5-1335U, GCC 15.3.1, `-march=native`, `T = 4`, `PICOFORGE_SEEDS`/`PICOFORGE_EPOCHS` unset), four independent full runs of `train 4` (executed in two separate directories on separate occasions) produced bit-identical outputs:

```text
3bf0b6b1c1f4c905bb730086e44ff4b2991dc18e9ab23c79de44d7d9b8946538  build/seeds.csv
4cd13bd565dde8f83701fe9519eb95bbdde32c07c5e9036808e1f53b44b9156c  build/weights.csv
d33bba1a14b989df13d117914c4643347c603cb2c682918994da39118749a50a  build/history.csv
5a167e4c199e119a91311aae3e9b03661be4359189941a06c6612476bb2beabe  build/latent.csv
```

Self-hosting artifacts produced by `./build/picoforge build` or `make test` are also deterministic integer/bytecode sequences:

- `build/meta2.s1` and `build/meta2.s2`: byte-identical to each other (2,589 bytes each, asserted by `meta2_fixed_point = 1`).
- `build/kcompiler.m2`: 1,039 bytes (113 instructions).
- `build/model.vm`: 620 bytes (25 optimized instructions from 33 raw instructions).

### Why runs are deterministic at fixed `T`
- Per-thread VMs and gradient buffers are private inside `#pragma omp parallel`.
- Sample iteration spaces are partitioned with `#pragma omp for schedule(static)`, which is deterministic for fixed `ntrain` and `T`.
- Per-thread gradient slices `Gall[t]` are summed in fixed `t = 0 .. T-1` order per parameter inside the parameter `#pragma omp for` after work-sharing barriers; thread-local scalar losses `Lall[16*t]` are summed in fixed `t = 0 .. T-1` order by the `omp single` thread after the explicit log-epoch barrier (and outside the parallel region after the parallel block in `bench_one`).
- A conditional OpenMP barrier (`if(hf && (ep==1 || ep%val_every==0 || ep==epochs)) _Pragma("omp barrier")`) synchronizes publication of the per-thread partial loss `Lall[16*tid]` before the master thread reads and sums `Lall` for logging. Without this barrier on logging epochs, concurrent writes to the next epoch could race with the master thread's read. The barrier is omitted when `hf == NULL` (`trainbench`), so microbenchmark timing loops execute the original three implicit OpenMP barriers per epoch (`for` split, plus inner work-sharing barriers as compiled in `train_run`).

Note on barriers in `trainbench` and `train`: every epoch of `train_run` has three implicit work-sharing barriers from `#pragma omp for schedule(static)` over samples, `#pragma omp single` (implicit exit barrier, no `nowait`), and `#pragma omp for schedule(static)` over parameter updates — that is `3 × 8000 = 24,000` implicit barriers over an 8,000-epoch run when `hf == NULL` (`trainbench`), plus **one** explicit barrier only on logged epochs (`ep==1 || ep%val_every==0 || ep==epochs`, i.e., 401 epochs per seed in `cmd_train`) when `hf != NULL`.

## 4. Conditions that legitimately change low-order floating-point bits

- Changing thread count `T` (e.g., `train 1` vs `train 4`): different `schedule(static)` block sizes and different per-thread partial sum trees.
- Changing ISA flags or compiler version: FMA contraction (`-ffp-contract=fast` by default in GCC `-std=gnu11`), AVX-512 vs AVX2 vector widths, or libm implementation changes can alter last-bit rounding.
- Wall-clock timings (`train_wall_s`, `train_bench.csv`, `bench_*.csv`, BLAS reference measurements in `analysis.json`): vary with system load and frequency scaling. On the reference machine, observed `train_wall_s` values for `train 4` (`T=4`) ranged from `~3.58 s` (unloaded session) and `4.09–4.18 s` (recent isolated runs) up to `5.28–6.43 s` (moderately loaded sessions); `make train` leaves 49 lines in `metrics.txt` (22 from `test` + 27 appended by `train`). Accuracy and invariants (`best_seed=4`, `iris_val_mse`, `iris_test_mse`, `compiler_diff_*`, `fixed_point`) are invariant on the reference hardware.

## 5. Build portability matrix (executed and verified)

All three GCC configurations below compiled `picoforge.c` cleanly and returned `tests OK ...` (exit 0) in isolated directories:

| Configuration | Exact flags | Outcome |
|---|---|---|
| Native AVX2 / AVX2+FMA reference | `-O3 -std=gnu11 -march=native -fopenmp -Wall -Wextra` | `test` PASS |
| Generic SSE2 baseline (no `-march=native`) | `-O3 -std=gnu11 -fopenmp` | `test` PASS, `grad_rel` ≈ `1.22e-10` |
| Strict ISO C11 + `-Werror` | `-O3 -std=c11 -fopenmp -Wall -Wextra -Werror` | `test` PASS, `grad_rel` ≈ `1.22e-10` |
| Scalar reference binary | `make build/picoforge_scalar` (`-DSCALAR -fno-tree-vectorize -fno-tree-slp-vectorize`) | `test` PASS, `grad_rel` ≈ `1.22e-10` |

Clang was not available with OpenMP headers on this machine (`fatal error: 'omp.h' file not found`), so Clang is documented as untested rather than claimed compatible out of the box. Installing `libomp` development headers enables OpenMP on Clang systems.

## 6. Reproducing the full manuscript tables and figures

Full pipeline on the reference machine (or after editing `TOPOS` in `tools/bench.py` for your topology):

```sh
make test
make train
python3 tools/bench.py
python3 tools/analyze.py
```

Outputs produced by these commands:
- `build/seeds.csv` (16 data rows), `build/history.csv` (16 × 401 = 6,416 data rows: epoch 1 plus the 400 multiples of 20 up to 8000), `build/weights.csv` (22 rows for the best seed), `build/latent.csv` (150 data rows), `build/split.csv` (150 data rows), `build/norm.txt` (4 rows).
- `build/bench_scalar.csv`, `build/bench_simd.csv` (66 rows each), `build/train_bench.csv` (thread-scaling rows), `build/bench_meta.json`.
- `build/results.tex` (198 `\newcommand` macros; this file is regenerated in full by `python3 tools/analyze.py`), `build/analysis.json` (all derived statistics, confidence intervals, Wilcoxon results, speedups, BLAS ratios), `build/tab_*.tex` (5 LaTeX tables) and `build/fig_*.pdf` (4 vector PDF figures, French labels in `analyze.py`).

For this software repository we deliberately keep source and data files identical to those of the reported experiments. Wall-time benchmark CSVs and `analysis.json` are machine-dependent; training/accuracy CSVs (`seeds.csv`, `weights.csv`, `history.csv`, `latent.csv`) at `T = 4` match the reference digests above.

## 7. Integrity verification of shipped files

From the repository root, run:

```sh
sha256sum -c SHA256SUMS
```

This verifies that the canonical source files, grammars and dataset match the exact bytes released under tag `v1.0.1`.

## 8. Note on release v1.0.1

Version v1.0.1 renames `golf.c` to `picoforge.c`, the binaries to `build/picoforge` and `build/picoforge_scalar`, and the environment overrides to `PICOFORGE_EPOCHS` and `PICOFORGE_SEEDS`. `picoforge.c` is 677 lines and 39,804 bytes. Numerical algorithms, seeds and reference training CSV hashes are unchanged from v1.0.0. Bare `make` runs `make test`; `make clean` removes only `build/`.
