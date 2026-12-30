import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF_HASHES = {
    "seeds.csv": "3bf0b6b1c1f4c905bb730086e44ff4b2991dc18e9ab23c79de44d7d9b8946538",
    "weights.csv": "4cd13bd565dde8f83701fe9519eb95bbdde32c07c5e9036808e1f53b44b9156c",
    "history.csv": "d33bba1a14b989df13d117914c4643347c603cb2c682918994da39118749a50a",
    "latent.csv": "5a167e4c199e119a91311aae3e9b03661be4359189941a06c6612476bb2beabe",
}


def run(cmd, env=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    p = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env, text=True, capture_output=True)
    out = p.stdout.strip()
    if out:
        print(out, flush=True)
    if p.returncode != 0:
        if p.stderr.strip():
            print(p.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"command failed with exit code {p.returncode}")
    return p.stdout, p.stderr


def read_metrics():
    m = {}
    lines = (ROOT / "build/metrics.txt").read_text().splitlines()
    for ln in lines:
        if "=" in ln:
            k, v = ln.split("=", 1)
            m[k] = v
    return m


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Automated verification and determinism check for PicoForge.")
    ap.add_argument("--quick", action="store_true", help="smoke determinism test with PICOFORGE_SEEDS=4 PICOFORGE_EPOCHS=800")
    ap.add_argument("--threads", type=int, default=4, help="threads for picoforge train (default 4)")
    ap.add_argument("--bench", action="store_true", help="also run full tools/bench.py (i5-1335U topology specific, takes minutes)")
    args = ap.parse_args()

    out, _ = run(["make", "test"])
    ok_lines = [ln for ln in out.splitlines() if ln.startswith("tests OK")]
    if len(ok_lines) != 2:
        raise SystemExit("expected 2 'tests OK' lines (scalar and vectorized binaries)")

    m = read_metrics()
    for key in ("meta2_fixed_point", "meta2_canon", "kcompiler_roundtrip", "vm_bin_roundtrip", "pool_bin_roundtrip"):
        assert int(m[key]) == 1, f"{key} != 1 ({m.get(key)})"
    for key in ("unit_vm_err", "compiler_diff_out", "compiler_diff_grad"):
        assert float(m[key]) < 1e-12, f"{key} too large ({m.get(key)})"
    assert float(m["grad_max_rel"]) < 1e-7, m["grad_max_rel"]
    assert float(m["gen_6_3_6_grad_rel"]) < 1e-7, m["gen_6_3_6_grad_rel"]
    assert float(m["gen_6_3_6_val1"]) < 0.5 * float(m["gen_6_3_6_val0"])
    print("Metrics assertions passed: grad_max_rel =", m["grad_max_rel"], ", gen_6_3_6_grad_rel =", m["gen_6_3_6_grad_rel"], flush=True)

    import os
    files = ("seeds.csv", "weights.csv", "history.csv", "latent.csv")
    snapshots = []
    for idx in (1, 2):
        env = dict(os.environ)
        if args.quick:
            env["PICOFORGE_SEEDS"] = "4"
            env["PICOFORGE_EPOCHS"] = "800"
        else:
            env.pop("PICOFORGE_SEEDS", None)
            env.pop("PICOFORGE_EPOCHS", None)
        _, err = run(["./build/picoforge", "train", str(args.threads)], env=env)
        lines = [ln for ln in err.splitlines() if ln.startswith("seed ")]
        print("\n".join(lines[:2] + (["..."] if len(lines) > 4 else []) + lines[-2:] if len(lines) > 4 else lines), flush=True)
        mrun = read_metrics()
        snapshots.append({fn: sha((ROOT / "build" / fn).read_bytes()) for fn in files})
        print(f"run {idx}: train_wall_s = {float(mrun['train_wall_s']):.3f} s, iris_test_mse = {mrun['iris_test_mse']}, best_seed = {mrun['best_seed']}", flush=True)

    for fn in files:
        h1, h2 = snapshots[0][fn], snapshots[1][fn]
        assert h1 == h2, f"non-deterministic output across identical runs: {fn}"
        ref = REF_HASHES.get(fn) if not args.quick else None
        note = " (matches reference hash)" if ref and h1 == ref else (" (differs from reference hardware hash, expected across different CPUs/FPUs)" if ref else "")
        print(f"deterministic {fn}: sha256={h1}{note}", flush=True)

    if args.bench:
        run(["python3", "tools/bench.py"])
    print("REPRODUCIBILITY CHECK PASSED", flush=True)


if __name__ == "__main__":
    main()
