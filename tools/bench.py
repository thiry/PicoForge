import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCALAR = str(ROOT / "build/picoforge_scalar")
SIMD = str(ROOT / "build/picoforge")

BASE_ENV = dict(os.environ, OMP_PROC_BIND="true")
BASE_ENV.pop("PICOFORGE_PIN", None)

TOPOS = [
    ("P2", "2 coeurs P", "0,2", [1, 2]),
    ("E8", "8 coeurs E", "4,5,6,7,8,9,10,11", [1, 2, 4, 8]),
    ("H10", "10 coeurs physiques P+E", "0,2,4,5,6,7,8,9,10,11", [1, 2, 4, 8, 10]),
]

WORKLOADS = [
    (0, 4, 2, 256, 1800, 350),
    (1, 32, 8, 1024, 160, 50),
    (2, 64, 16, 2048, 50, 16),
]

PAIRS = 7


def run_on(cpus, args):
    cmd = ["taskset", "-c", cpus] + args
    env = dict(BASE_ENV, OMP_PLACES=cpus)
    return subprocess.check_output(cmd, cwd=ROOT, env=env, text=True).strip()


def measure(binary, cpus, d, h, b, it, t, back):
    out = run_on(cpus, [binary, "benchone", str(d), str(h), str(b), str(it), str(t), str(back)]).split()
    return float(out[0]), float(out[1])


def main():
    rows = {False: [], True: []}
    max_ck_rel = 0.0
    for w, d, h, b, it_inf, it_tape in WORKLOADS:
        wn = f"w{w}_{d}x{h}x{d}"
        for back, it in [(0, it_inf), (1, it_tape)]:
            for topo, label, cpus, ts in TOPOS:
                ref_ck = None
                for t in ts:
                    vals = {False: [], True: []}
                    chks = {False: [], True: []}
                    for p in range(PAIRS):
                        order = [False, True] if p % 2 == 0 else [True, False]
                        for is_simd in order:
                            sp, ck = measure(SIMD if is_simd else SCALAR, cpus, d, h, b, it, t, back)
                            vals[is_simd].append(sp)
                            chks[is_simd].append(ck)
                    if ref_ck is None:
                        ref_ck = max(chks[False])
                    for is_simd in (False, True):
                        sp = max(vals[is_simd])
                        ck = chks[is_simd][vals[is_simd].index(sp)]
                        rel = abs(ck - ref_ck) / max(abs(ref_ck), 1e-30)
                        max_ck_rel = max(max_ck_rel, rel)
                        sec = (b * it) / sp
                        mode = "tape" if back else "infer"
                        rows[is_simd].append([topo, cpus, wn, d, h, b, mode, t, f"{sec:.9f}", f"{sp:.3f}", f"{ck:.9f}"])

    tr_rows = []
    tr_epochs = 8000
    tr_ntrain = 102
    for topo, label, cpus, ts in TOPOS:
        for t in ts:
            secs = []
            for p in range(5):
                out = run_on(cpus, [SIMD, "trainbench", "4", "2", str(tr_ntrain), str(tr_epochs), str(t)])
                secs.append(float(out))
            med = min(secs)
            tr_rows.append([topo, t, tr_ntrain, tr_epochs, f"{med:.9f}"])

    for is_simd, name in [(False, "bench_scalar.csv"), (True, "bench_simd.csv")]:
        with open(ROOT / "build" / name, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["topo", "cpus", "workload", "d", "h", "batch", "mode", "threads", "sec", "samples_s", "checksum"])
            wr.writerows(rows[is_simd])
        print(f"ecrit build/{name} ({len(rows[is_simd])} lignes)")

    with open(ROOT / "build/train_bench.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["topo", "threads", "ntrain", "epochs", "wall_s"])
        wr.writerows(tr_rows)

    meta = {"bench_checksum_max_rel_diff": max_ck_rel, "trainbench_epochs": tr_epochs, "trainbench_ntrain": tr_ntrain}
    with open(ROOT / "build/bench_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"bench termine, ecart checksum relatif max = {max_ck_rel:.3e}")


if __name__ == "__main__":
    sys.exit(main())
