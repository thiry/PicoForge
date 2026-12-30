import csv
import json
import math
import os
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

B = "build"
os.makedirs(B, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CBLUE = (0.0, 0.447, 0.698)
CORANGE = (0.902, 0.624, 0.0)
CGREEN = (0.0, 0.62, 0.451)
CVERM = (0.835, 0.369, 0.0)
CPURP = (0.8, 0.475, 0.655)
CGREY = (0.55, 0.55, 0.55)
CBLACK = (0.1, 0.1, 0.1)

macros = {}
an = {}

def add(name, val, prec=6, integer=False, raw=False):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in macros, name
    if raw:
        macros[name] = "\\newcommand{\\%s}{%s}\n" % (name, val)
    elif integer:
        macros[name] = "\\newcommand{\\%s}{\\num{%d}}\n" % (name, int(round(val)))
    else:
        s = ("%%.%dg" % prec) % val
        macros[name] = "\\newcommand{\\%s}{\\num{%s}}\n" % (name, s)

def num(v, prec=6):
    return "\\num{%.6g}" % v if prec is None else "\\num{%.*g}" % (prec, v)

def pct(v, prec=2):
    return f"{v:.{prec}f}".replace(".", ",")

metrics = {}
with open(f"{B}/metrics.txt", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            metrics[k] = v

def mf(k):
    return float(metrics[k])

def mi(k):
    return int(round(mf(k)))

raw = np.loadtxt("data/iris.csv", delimiter=",")
assert raw.shape == (150, 5)
sp = np.loadtxt(f"{B}/split.csv", delimiter=",", skiprows=1, dtype=int)
sp = sp[np.argsort(sp[:, 0])]
assert np.array_equal(sp[:, 0], np.arange(150))
orig = sp[:, 1]
labs = sp[:, 2]
splits = sp[:, 3]
assert np.array_equal(labs, raw[orig, 4].astype(int))
assert np.array_equal(splits, np.where(np.arange(150) < 102, 0, np.where(np.arange(150) < 126, 1, 2)))

lat = np.genfromtxt(f"{B}/latent.csv", delimiter=",", names=True)
assert np.array_equal(lat["pos"].astype(int), np.arange(150))
assert np.array_equal(lat["label"].astype(int), labs)
assert np.array_equal(lat["split"].astype(int), splits)

X = raw[orig, :4]
tr_m = splits == 0
va_m = splits == 1
te_m = splits == 2
mn = X[tr_m].min(axis=0)
mx = X[tr_m].max(axis=0)
Xn = (X - mn) / (mx - mn)

tarr = np.column_stack([lat[f"t{j}"] for j in range(4)])
norm_err = float(np.max(np.abs(tarr - Xn)))
normf = np.loadtxt(f"{B}/norm.txt")
norm_file_err = float(np.max(np.abs(normf[:, 0] - mn)) + np.max(np.abs(normf[:, 1] - 1.0 / (mx - mn))))
assert norm_err < 1e-8 and norm_file_err < 1e-9

mu = Xn[tr_m].mean(axis=0)
_, S, Vt = np.linalg.svd(Xn[tr_m] - mu, full_matrices=False)
evr = S**2 / np.sum(S**2)
V2 = Vt[:2]
Z = (Xn - mu) @ V2.T
Xp = Z @ V2 + mu
Z1 = ((Xn - mu) @ Vt[0])[:, None]
Xp1 = Z1 @ Vt[0:1] + mu
v1 = Vt[0]

def mse_split(P, m):
    return float(np.mean((Xn[m] - P[m])**2))

def r2_vec(P, m):
    sse = np.sum((Xn[m] - P[m])**2, axis=0)
    sst = np.sum((Xn[m] - Xn[m].mean(axis=0))**2, axis=0)
    return 1.0 - sse / sst

pca_mse = {k: mse_split(Xp, m) for k, m in (("train", tr_m), ("val", va_m), ("test", te_m))}
pca_r2 = {k: r2_vec(Xp, m) for k, m in (("train", tr_m), ("val", va_m), ("test", te_m))}
r1_mse = {k: mse_split(Xp1, m) for k, m in (("train", tr_m), ("val", va_m), ("test", te_m))}

p_ae = np.column_stack([lat[f"p{j}"] for j in range(4)])
h_ae = np.column_stack([lat["h1"], lat["h2"]])
ae_mse_file = {k: mse_split(p_ae, m) for k, m in (("train", tr_m), ("val", va_m), ("test", te_m))}
ae_r2_file = {k: r2_vec(p_ae, m) for k, m in (("train", tr_m), ("val", va_m), ("test", te_m))}

for k, key in (("train", "iris_train_mse"), ("val", "iris_val_mse"), ("test", "iris_test_mse")):
    assert abs(ae_mse_file[k] - mf(key)) < 1e-8, (k, ae_mse_file[k], mf(key))
for j in range(4):
    assert abs(ae_r2_file["test"][j] - mf(f"iris_test_r2_{j}")) < 1e-7

sil = {
    "four_all": float(silhouette_score(Xn, labs)),
    "four_test": float(silhouette_score(Xn[te_m], labs[te_m])),
    "pca_all": float(silhouette_score(Z, labs)),
    "pca_test": float(silhouette_score(Z[te_m], labs[te_m])),
    "ae_all": float(silhouette_score(h_ae, labs)),
    "ae_test": float(silhouette_score(h_ae[te_m], labs[te_m])),
    "r1_all": float(silhouette_score(Z1, labs)),
    "r1_test": float(silhouette_score(Z1[te_m], labs[te_m])),
}

seeds = np.genfromtxt(f"{B}/seeds.csv", delimiter=",", names=True)
history = np.loadtxt(f"{B}/history.csv", delimiter=",", skiprows=1)
best_seed = mi("best_seed")
best_row = seeds[seeds["seed"] == best_seed][0]
assert abs(float(best_row["val_mse"]) - mf("iris_val_mse")) < 1e-9

trapped_mask = seeds["val_mse"] > 0.005
basin_mask = ~trapped_mask
n_seeds = len(seeds)
n_trap = int(np.sum(trapped_mask))
n_bas = int(np.sum(basin_mask))
trap_rows = seeds[trapped_mask]
bas_rows = seeds[basin_mask]
trap_ids = [int(s) for s in trap_rows["seed"]]

trap_rel_err = []
for r in trap_rows:
    for col, mk in (("train_mse", "train"), ("val_mse", "val"), ("test_mse", "test")):
        trap_rel_err.append(abs(float(r[col]) - r1_mse[mk]) / r1_mse[mk])
trap_rel_max = float(max(trap_rel_err))

full_mask = basin_mask & (seeds["train_mse"] < 0.0031)
full_rows = seeds[full_mask]
n_full = len(full_rows)
bas_te_q = np.percentile(bas_rows["test_mse"], [25, 50, 75])
bas_tr_med = float(np.median(bas_rows["train_mse"]))
bas_r2_med = float(np.median(bas_rows["r2mean"]))
full_te_med = float(np.median(full_rows["test_mse"])) if n_full else float("nan")
full_r2_med = float(np.median(full_rows["r2mean"])) if n_full else float("nan")

best_test_idx = int(np.argmin(seeds["test_mse"]))
best_test_seed = int(seeds["seed"][best_test_idx])
best_test_mse = float(seeds["test_mse"][best_test_idx])
best_test_r2m = float(seeds["r2mean"][best_test_idx])

def per_ex_err(P, m):
    return np.mean((Xn[m] - P[m])**2, axis=1)

rng = np.random.default_rng(12345)
stats_bt = {}
for key, m in (("val", va_m), ("test", te_m)):
    ea = per_ex_err(p_ae, m)
    ep = per_ex_err(Xp, m)
    d = ea - ep
    wp = float(wilcoxon(d).pvalue)
    idx = rng.integers(0, len(d), size=(20000, len(d)))
    bm = d[idx].mean(axis=1)
    ci = np.percentile(bm, [2.5, 97.5])
    stats_bt[key] = (wp, float(ci[0]), float(ci[1]), float(np.mean(ea) - np.mean(ep)))

val_gain_pct = 100.0 * (pca_mse["val"] - mf("iris_val_mse")) / pca_mse["val"]
test_gap_pct = 100.0 * (mf("iris_test_mse") - pca_mse["test"]) / pca_mse["test"]
best_test_gain_pct = 100.0 * (pca_mse["test"] - best_test_mse) / pca_mse["test"]
full_te_rel_pct = 100.0 * (full_te_med - pca_mse["test"]) / pca_mse["test"]

def load_bench(path):
    d = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["topo"], r["workload"], r["mode"], int(r["threads"]))
            d[key] = float(r["samples_s"])
    return d

bs = load_bench(f"{B}/bench_scalar.csv")
bm = load_bench(f"{B}/bench_simd.csv")

with open(f"{B}/bench_meta.json", encoding="utf-8") as f:
    bmeta = json.load(f)

TOPOS = [("P2", [1, 2]), ("E8", [1, 2, 4, 8]), ("H10", [1, 2, 4, 8, 10])]
WLS = [("w0_4x2x4", "4→2→4"), ("w1_32x8x32", "32→8→32"), ("w2_64x16x64", "64→16→64")]
MODES = [("infer", "inférence"), ("tape", "tape AD")]

tr_bench = {}
with open(f"{B}/train_bench.csv", newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        tr_bench[(r["topo"], int(r["threads"]))] = float(r["wall_s"])
tr_epochs = int(next(iter([8000])))
with open(f"{B}/train_bench.csv", newline="", encoding="utf-8") as f:
    first_tr = next(csv.DictReader(f))
tr_epochs = int(first_tr["epochs"])
tr_ntrain = int(first_tr["ntrain"])

tr_stats = {}
for topo, ts in TOPOS:
    w1 = tr_bench[(topo, 1)]
    spds = [(t, w1 / tr_bench[(topo, t)]) for t in ts]
    best_t, best_sp = max(spds, key=lambda x: x[1])
    tmax = ts[-1]
    tr_stats[topo] = (w1, best_t, best_sp, tmax, w1 / tr_bench[(topo, tmax)], spds)

def amdahl_serial(sp, t):
    s = (1.0 / sp - 1.0 / t) / (1.0 - 1.0 / t)
    return max(0.0, min(1.0, s))

amd_e = amdahl_serial(tr_stats["E8"][2], tr_stats["E8"][1])

def blas_forward(Xb, W1, b1, W2, b2):
    H = np.maximum(Xb @ W1.T + b1, 0.0)
    return H @ W2.T + b2

blas_res = {}
for wl, d, h in (("w1_32x8x32", 32, 8), ("w2_64x16x64", 64, 16)):
    rngb = np.random.default_rng(7 + d)
    Xb = rngb.standard_normal((2048, d))
    W1 = rngb.standard_normal((h, d)) * 0.1
    b1 = np.zeros(h)
    W2 = rngb.standard_normal((d, h)) * 0.1
    b2 = np.zeros(d)
    flop = 2.0 * 2048 * (d * h + h * d)
    out = {}
    for nt in (1, 4):
        with threadpool_limits(limits=nt):
            for _ in range(10):
                blas_forward(Xb, W1, b1, W2, b2)
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                blas_forward(Xb, W1, b1, W2, b2)
                ts.append(time.perf_counter() - t0)
        dt = min(ts)
        out[nt] = (2048.0 / dt, flop / dt / 1e9)
    blas_res[wl] = out

bl_w2_ms = blas_res["w2_64x16x64"][1][0] / 1e6
bl_w2_gf = blas_res["w2_64x16x64"][1][1]
vm_w2_p2_ms = bs[("P2", "w2_64x16x64", "infer", 1)] / 1e6
vm_w2_e8_ms = bs[("E8", "w2_64x16x64", "infer", 1)] / 1e6
vmto_bl_ratio = bl_w2_ms / vm_w2_p2_ms

def file_info(path):
    data = open(path, "rb").read()
    txt = data.decode("utf-8")
    lines = txt.splitlines()
    nonempty = sum(1 for l in lines if l.strip())
    return len(lines), nonempty, len(data), len(txt)

golf_lines, golf_nonempty, golf_bytes, _ = file_info("picoforge.c")
km_lines, km_nonempty, km_bytes, _ = file_info("k.meta")
mk_lines, mk_nonempty, mk_bytes, mk_chars = file_info("model.k")
meta_lines, meta_nonempty, meta_bytes, _ = file_info("meta2.meta")
ref_lines, _, _, _ = file_info("ref.asm")

vec_loops = set()
vec_32b = 0
vec_opt_lines = 0
if os.path.exists(f"{B}/vec.log"):
    for line in open(f"{B}/vec.log", encoding="utf-8", errors="ignore"):
        if "optimized: loop vectorized" in line:
            vec_opt_lines += 1
            if "32 byte vectors" in line:
                vec_32b += 1
            m = re.search(r"picoforge\.c:(\d+):\d+", line)
            if m:
                vec_loops.add(int(m.group(1)))

add("VMbcBytes", mf("vm_bc_bytes"), integer=True)
add("VMrawInstr", mf("vm_instr_raw"), integer=True)
add("VMoptInstr", mf("vm_instr_opt"), integer=True)
add("VMrefInstr", mf("vm_ref_instr"), integer=True)
add("MMmetaInstr", mf("m2_meta_instr"), integer=True)
add("MKInstr", mf("m2_k_instr"), integer=True)
add("MKbcBytes", mf("m2_k_bc_bytes"), integer=True)
add("ModelKChars", mk_chars, integer=True)
add("KMetaLines", km_lines, integer=True)
add("MetaLines", meta_lines, integer=True)
add("GolfLines", golf_lines, integer=True)
add("GolfBytes", golf_bytes, integer=True)
add("VecLoopsDistinct", len(vec_loops), integer=True)
add("VecAvxLines", vec_32b, integer=True)

add("GradMaxAbs", mf("grad_max_abs"), prec=3)
add("GradMaxRel", mf("grad_max_rel"), prec=3)
add("GenSixGradRel", mf("gen_6_3_6_grad_rel"), prec=3)
add("GenSixNp", mf("gen_6_3_6_np"), integer=True)
add("VMnp", 22, integer=True)
add("VMmathMseDiff", mf("vm_math_mse_diff"), prec=3)
add("UnitVMErr", mf("unit_vm_err"), prec=2)
add("CompOutDiff", mf("compiler_diff_out"), prec=2)
add("CompGradDiff", mf("compiler_diff_grad"), prec=2)
add("BenchCkDiff", float(bmeta["bench_checksum_max_rel_diff"]), prec=2)

add("IrisTrN", int(tr_m.sum()), integer=True)
add("IrisVaN", int(va_m.sum()), integer=True)
add("IrisTeN", int(te_m.sum()), integer=True)
add("NumEpochs", int(history[:, 1].max()), integer=True)
add("TrainBenchEpochs", tr_epochs, integer=True)
add("TrainBenchNtrain", tr_ntrain, integer=True)
add("NumSeeds", n_seeds, integer=True)
add("TrainParallelT", mi("train_parallel_threads"), integer=True)
add("TrainWallS", mf("train_wall_s"), prec=3)
add("TrainWallPlainS", mf("train_wall_s"), prec=3)
add("CpuThreadsMax", mi("cpu_threads_max"), integer=True)
if "cpu_model" in metrics:
    add("CpuModelStr", metrics["cpu_model"].replace("_", "\\_"), raw=True)

add("NormCheckErr", norm_err, prec=2)
add("PCAEvrOnePct", 100.0 * evr[0], prec=3)
add("PCAEvrTwoIndPct", 100.0 * evr[1], prec=3)
add("PCAEvrTwoPct", 100.0 * (evr[0] + evr[1]), prec=4)
add("PCAEvrThreePct", 100.0 * evr[2], prec=3)
add("PCATrMse", pca_mse["train"])
add("PCAVaMse", pca_mse["val"])
add("PCATeMse", pca_mse["test"])
add("PCATeRTwoMean", float(np.mean(pca_r2["test"])))
add("PCATrRTwoMean", float(np.mean(pca_r2["train"])))
add("PCAVaRTwoMean", float(np.mean(pca_r2["val"])))
for j in range(4):
    add("PCATeRTwo" + ("One", "Two", "Three", "Four")[j], float(pca_r2["test"][j]))
    add("PCATrRTwo" + ("One", "Two", "Three", "Four")[j], float(pca_r2["train"][j]))
    add("PCAVaRTwo" + ("One", "Two", "Three", "Four")[j], float(pca_r2["val"][j]))

add("ROneTrMse", r1_mse["train"])
add("ROneVaMse", r1_mse["val"])
add("ROneTeMse", r1_mse["test"])
add("ROneFormulaTrMse", float((np.sum(S**2) / len(Xn[tr_m]) - evr[0] * np.sum(S**2) / len(Xn[tr_m])) / 4))

add("SilFourAll", sil["four_all"])
add("SilFourTest", sil["four_test"])
add("SilPCAGlobal", sil["pca_all"])
add("SilPCATest", sil["pca_test"])
add("SilAEGlobal", sil["ae_all"])
add("SilAETest", sil["ae_test"])
add("SilROneGlobal", sil["r1_all"])
add("SilROneTest", sil["r1_test"])

add("BestSeedNum", best_seed, integer=True)
add("BestValEp", mf("best_ep") if "best_ep" in metrics else best_row["best_ep"], integer=True)
add("AeTrMse", mf("iris_train_mse"))
add("AeVaMse", mf("iris_val_mse"))
add("AeTeMse", mf("iris_test_mse"))
add("AeTrRTwoMean", float(np.mean([mf(f"iris_train_r2_{j}") for j in range(4)])))
add("AeVaRTwoMean", float(np.mean([mf(f"iris_val_r2_{j}") for j in range(4)])))
add("AeTeRTwoMean", float(np.mean([mf(f"iris_test_r2_{j}") for j in range(4)])))
add("AeTeRTwoMin", float(min(mf(f"iris_test_r2_{j}") for j in range(4))))
add("PCATeRTwoMin", float(np.min(pca_r2["test"])))
for j, nm in enumerate(("One", "Two", "Three", "Four")):
    add("AeTeRTwo" + nm, mf(f"iris_test_r2_{j}"))

add("ValGainVsPcaPct", val_gain_pct, prec=3)
add("TestGapVsPcaPct", test_gap_pct, prec=3)
add("WilcValP", stats_bt["val"][0], prec=3)
add("WilcTestP", stats_bt["test"][0], prec=3)
add("CiValLo", stats_bt["val"][1])
add("CiValHi", stats_bt["val"][2])
add("CiTestLo", stats_bt["test"][1])
add("CiTestHi", stats_bt["test"][2])

add("BasinCount", n_bas, integer=True)
add("TrapCount", n_trap, integer=True)
add("BasinPct", 100.0 * n_bas / n_seeds, prec=3)
add("TrapPct", 100.0 * n_trap / n_seeds, prec=3)
add("TrapIdsList", ", ".join(str(i) for i in trap_ids) if trap_ids else "aucune", raw=True)
add("TrapTrMseMean", float(np.mean(trap_rows["train_mse"])))
add("TrapTeMseMean", float(np.mean(trap_rows["test_mse"])))
add("TrapRrMean", float(np.mean(trap_rows["r2mean"])))
add("TrapRelToRankOneMaxPct", 100.0 * trap_rel_max, prec=3)
add("TrapMseRatioVsPca", float(np.mean(trap_rows["train_mse"])) / pca_mse["train"], prec=3)

add("BasinTrMseMed", bas_tr_med)
add("BasinTeMseMed", float(bas_te_q[1]))
add("BasinTeMseQOne", float(bas_te_q[0]))
add("BasinTeMseQThree", float(bas_te_q[2]))
add("BasinRrMed", bas_r2_med)
add("FullConvCount", n_full, integer=True)
add("FullConvTrMed", float(np.median(full_rows["train_mse"])) if n_full else 0.0)
add("FullConvTeMed", full_te_med if n_full else 0.0)
add("FullConvRrMed", full_r2_med if n_full else 0.0)
add("FullConvTeDiffPcaPct", full_te_rel_pct if n_full else 0.0, prec=3)
add("BestTestSeedNum", best_test_seed, integer=True)
add("BestTestMse", best_test_mse)
add("BestTestRTwoMean", best_test_r2m)
add("BestTestGainVsPcaPct", best_test_gain_pct, prec=3)
add("BestValTrainAtEndEpochMse", float(history[(history[:, 0] == best_seed) & (history[:, 1] == 8000)][0][2]) if len(history) else 0.0)
last_row_h = history[(history[:, 0] == best_seed)][-1]
add("BestSeedLastHistEp", int(last_row_h[1]), integer=True)
add("BestSeedLastHistTrainMse", float(last_row_h[2]))
add("TrapLastHistTrainMse", float(np.mean([history[(history[:, 0] == s)][-1][2] for s in trap_ids])) if trap_ids else 0.0)

par_e8_s_max = 0.0
par_e8_m_max = 0.0
simd_t1_p2_max = 0.0
simd_t1_e8_max = 0.0
for wl, _ in WLS:
    for md, _ in MODES:
        s1 = bs[("E8", wl, md, 1)]
        m1 = bm[("E8", wl, md, 1)]
        par_e8_s_max = max(par_e8_s_max, max(bs[("E8", wl, md, t)] / s1 for t in (1, 2, 4, 8)))
        par_e8_m_max = max(par_e8_m_max, max(bm[("E8", wl, md, t)] / m1 for t in (1, 2, 4, 8)))
        simd_t1_e8_max = max(simd_t1_e8_max, m1 / s1)
        simd_t1_p2_max = max(simd_t1_p2_max, bm[("P2", wl, md, 1)] / bs[("P2", wl, md, 1)])

add("ParESMax", par_e8_s_max, prec=3)
add("ParEMMax", par_e8_m_max, prec=3)
add("SimdTPMax", simd_t1_p2_max, prec=3)
add("SimdTEMax", simd_t1_e8_max, prec=3)
add("SimdTWOneInfP", bm[("P2", "w1_32x8x32", "infer", 1)] / bs[("P2", "w1_32x8x32", "infer", 1)], prec=3)
add("SimdTWTwoInfP", bm[("P2", "w2_64x16x64", "infer", 1)] / bs[("P2", "w2_64x16x64", "infer", 1)], prec=3)
add("ParEWOneInfS", bs[("E8", "w1_32x8x32", "infer", 8)] / bs[("E8", "w1_32x8x32", "infer", 1)], prec=3)
add("ParEWOneInfM", bm[("E8", "w1_32x8x32", "infer", 8)] / bm[("E8", "w1_32x8x32", "infer", 1)], prec=3)
add("ParEWOneTapeS", bs[("E8", "w1_32x8x32", "tape", 8)] / bs[("E8", "w1_32x8x32", "tape", 1)], prec=3)
add("ParEWOneTapeM", bm[("E8", "w1_32x8x32", "tape", 8)] / bm[("E8", "w1_32x8x32", "tape", 1)], prec=3)
add("ParEWZeroInfS", bs[("E8", "w0_4x2x4", "infer", 8)] / bs[("E8", "w0_4x2x4", "infer", 1)], prec=3)
add("ParEWZeroInfM", bm[("E8", "w0_4x2x4", "infer", 8)] / bm[("E8", "w0_4x2x4", "infer", 1)], prec=3)
add("SimdTWZeroInf", bm[("E8", "w0_4x2x4", "infer", 1)] / bs[("E8", "w0_4x2x4", "infer", 1)], prec=3)
add("VMEWOneInfMTOne", bm[("E8", "w1_32x8x32", "infer", 1)] / 1e6, prec=4)
add("VMEWOneInfMTEight", bm[("E8", "w1_32x8x32", "infer", 8)] / 1e6, prec=4)
add("VMPWOneInfMTOne", bm[("P2", "w1_32x8x32", "infer", 1)] / 1e6, prec=4)
add("VMPWOneInfMTTwo", bm[("P2", "w1_32x8x32", "infer", 2)] / 1e6, prec=4)
add("VMHEWOneInfMTTen", bm[("H10", "w1_32x8x32", "infer", 10)] / 1e6, prec=4)
add("VMHEParWOneInfS", bs[("H10", "w1_32x8x32", "infer", 10)] / bs[("H10", "w1_32x8x32", "infer", 1)], prec=3)

add("TrbSpeedPPeak", tr_stats["P2"][2], prec=3)
add("TrbSpeedEPeak", tr_stats["E8"][2], prec=3)
add("TrbSpeedHPeak", tr_stats["H10"][2], prec=3)
add("TrbSpeedEPeakT", tr_stats["E8"][1], integer=True)
add("TrbSpeedPTimeOne", tr_stats["P2"][0], prec=3)
add("TrbSpeedETimeOne", tr_stats["E8"][0], prec=3)
add("TrbSpeedHTimeOne", tr_stats["H10"][0], prec=3)
add("TrbSpeedETimePeak", tr_bench[("E8", tr_stats["E8"][1])], prec=3)
add("TrbSpeedPTTwo", tr_stats["P2"][5][1][1], prec=3)
add("AmdahlSerialEPct", 100.0 * amd_e, prec=3)

add("BlasWTwoTOneMs", bl_w2_ms, prec=4)
add("BlasWTwoTFourMs", blas_res["w2_64x16x64"][4][0] / 1e6, prec=4)
add("BlasWTwoTOneGf", bl_w2_gf, prec=4)
add("VMWTwoPMs", vm_w2_p2_ms, prec=4)
add("VMWTwoEMs", vm_w2_e8_ms, prec=4)
add("VmToBlasWTwoRatio", vmto_bl_ratio, prec=3)
add("VMWTwoPGf", vm_w2_p2_ms * 1e6 * 4096 / 1e9, prec=3)
add("VMEWOneInfGFTOne", bm[("E8", "w1_32x8x32", "infer", 1)] * 1024 / 1e9, prec=3)
add("VMEWOneInfGFTEight", bm[("E8", "w1_32x8x32", "infer", 8)] * 1024 / 1e9, prec=3)


b0_tr = np.bincount(labs[tr_m], minlength=3)
b0_va = np.bincount(labs[va_m], minlength=3)
b0_te = np.bincount(labs[te_m], minlength=3)
assert np.array_equal(b0_tr, [34, 34, 34]) and np.array_equal(b0_va, [8, 8, 8]) and np.array_equal(b0_te, [8, 8, 8])
add("TrPerClass", int(b0_tr[0]), integer=True)
add("VaPerClass", int(b0_va[0]), integer=True)
add("TePerClass", int(b0_te[0]), integer=True)
add("GenSixValZero", mf("gen_6_3_6_val0"), prec=4)
add("GenSixValOne", mf("gen_6_3_6_val1"), prec=4)
add("GenSixDropPct", 100.0 * (mf("gen_6_3_6_val0") - mf("gen_6_3_6_val1")) / mf("gen_6_3_6_val0"), prec=3)
add("MonoCorePtoERatio", bm[("P2", "w1_32x8x32", "infer", 1)] / bm[("E8", "w1_32x8x32", "infer", 1)], prec=3)
tape_ratios = [bm[("E8", wl, "infer", 1)] / bm[("E8", wl, "tape", 1)] for wl, _ in WLS]
add("TapeCostFactorMinE", min(tape_ratios), prec=3)
add("TapeCostFactorMaxE", max(tape_ratios), prec=3)
n_tr_total = int(len(seeds)) * int(history[:, 1].max()) * 102
add("TrainTotalSamplesM", n_tr_total / 1e6, prec=4)
add("TrainSamplesPerSecM", n_tr_total / mf("train_wall_s") / 1e6, prec=3)
add("HTenSimdAbsVsEEightPct", 100.0 * (bm[("H10", "w1_32x8x32", "infer", 10)] - bm[("E8", "w1_32x8x32", "infer", 8)]) / bm[("E8", "w1_32x8x32", "infer", 8)], prec=3)
add("BlasVsVMEEightSimdWTwoRatio", bl_w2_ms / (bm[("E8", "w2_64x16x64", "infer", 8)] / 1e6), prec=3)

add("HTenWOneInfMSpeedTen", bm[("H10", "w1_32x8x32", "infer", 10)] / bm[("H10", "w1_32x8x32", "infer", 1)], prec=3)
add("VMEWTwoInfMTEight", bm[("E8", "w2_64x16x64", "infer", 8)] / 1e6, prec=3)
add("VMEWTwoInfGFEight", bm[("E8", "w2_64x16x64", "infer", 8)] * 4096 / 1e9, prec=3)
add("TrainAvgPerSeedS", mf("train_wall_s") / float(len(seeds)), prec=4)
add("TrapValMseMean", float(np.mean(trap_rows["val_mse"])), prec=6)
add("BasinValMseMin", float(np.min(bas_rows["val_mse"])), prec=6)
add("AllValMseMin", float(np.min(seeds["val_mse"])), prec=6)
add("AllValMseMax", float(np.max(seeds["val_mse"])), prec=6)
add("BlasWOneTOneGf", blas_res["w1_32x8x32"][1][1], prec=3)
add("BlasWOneTOneMs", blas_res["w1_32x8x32"][1][0] / 1e6, prec=3)
add("BlasFourToVMEightRatio", blas_res["w2_64x16x64"][4][0] / bm[("E8", "w2_64x16x64", "infer", 8)], prec=3)

with open(f"{B}/results.tex", "w", encoding="utf-8") as f:
    f.write("".join(macros.values()))

var_names = ["long. sépale", "larg. sépale", "long. pétale", "larg. pétale"]

with open(f"{B}/tab_metrics.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{lrrrrr}\n\\toprule\n")
    f.write("Méthode & MSE train & MSE val. & MSE test & $R^2$ moy. test & Silhouette (test) \\\\\n\\midrule\n")
    f.write(f"PCA rang 2 (Eckart--Young) & {num(pca_mse['train'])} & {num(pca_mse['val'])} & {num(pca_mse['test'])} & {num(float(np.mean(pca_r2['test'])))} & {num(sil['pca_test'])} \\\\\n")
    f.write(f"Autoencodeur (meilleure val., graine {best_seed}) & {num(mf('iris_train_mse'))} & {num(mf('iris_val_mse'))} & {num(mf('iris_test_mse'))} & {num(float(np.mean([mf(f'iris_test_r2_{j}') for j in range(4)])))} & {num(sil['ae_test'])} \\\\\n")
    f.write(f"Projection rang 1 sur PC1 (théorie) & {num(r1_mse['train'])} & {num(r1_mse['val'])} & {num(r1_mse['test'])} & {num(float(np.mean(r2_vec(Xp1, te_m))))} & {num(sil['r1_test'])} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

with open(f"{B}/tab_seeds.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{rrrrrrl}\n\\toprule\n")
    f.write("Graine & Meilleure ép. & MSE train & MSE val. & MSE test & $R^2$ moy. test & Issue \\\\\n\\midrule\n")
    for i, r in enumerate(seeds):
        issue = "bassin rang 2" if not trapped_mask[i] else "collapse rang 1"
        vals = [str(int(r["seed"])), num(int(r["best_ep"]), None), num(r["train_mse"]), num(r["val_mse"]), num(r["test_mse"]), num(r["r2mean"], 4)]
        if int(r["seed"]) == best_seed:
            vals[3] = "\\textbf{" + vals[3] + "}"
            vals[0] = "\\textbf{" + vals[0] + "}"
        f.write(" & ".join(vals) + " & " + issue + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

def perf_table_body(f, topos):
    for topo, ts in topos:
        tmax = ts[-1]
        for wl, lbl in WLS:
            for md, mlbl in MODES:
                s1 = bs[(topo, wl, md, 1)]
                m1 = bm[(topo, wl, md, 1)]
                st = bs[(topo, wl, md, tmax)]
                mt = bm[(topo, wl, md, tmax)]
                cols = [topo, lbl.replace("→", "$\\to$"), mlbl, num(s1 / 1e6, 3), num(m1 / s1, 3), num(st / s1, 3), num(mt / m1, 3), num(mt / 1e6, 3)]
                f.write(" & ".join(cols) + " \\\\\n")

with open(f"{B}/tab_perf.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{lllrrrrr}\n\\toprule\n")
    f.write("Topo. & Charge & Mode & SCAL $T{=}1$ (M/s) & Gain SIMD ($T{=}1$) & Speedup SCAL ($T_{\\max}$) & Speedup SIMD ($T_{\\max}$) & SIMD $T_{\\max}$ (M/s) \\\\\n\\midrule\n")
    perf_table_body(f, [TOPOS[1]])
    f.write("\\bottomrule\n\\end{tabular}\n")

with open(f"{B}/tab_perf_all.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{lllrrrrr}\n\\toprule\n")
    f.write("Topo. & Charge & Mode & SCAL $T{=}1$ (M/s) & Gain SIMD ($T{=}1$) & Speedup SCAL ($T_{\\max}$) & Speedup SIMD ($T_{\\max}$) & SIMD $T_{\\max}$ (M/s) \\\\\n\\midrule\n")
    for ti, tp in enumerate(TOPOS):
        if ti:
            f.write("\\midrule\n")
        perf_table_body(f, [tp])
    f.write("\\bottomrule\n\\end{tabular}\n")

with open(f"{B}/tab_train_bench.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n")
    f.write("Topologie & $T{=}1$ (s) & Meilleur $T$ & Temps (s) & Speedup max & $T_{\\max}$ & Speedup à $T_{\\max}$ \\\\\n\\midrule\n")
    names_t = {"P2": "2 cœurs P physiques", "E8": "8 cœurs E", "H10": "10 cœurs physiques P+E"}
    for topo, ts in TOPOS:
        w1, bt, bsp, tmax, tsp, _ = tr_stats[topo]
        f.write(f"{names_t[topo]} & {num(w1, 3)} & {bt} & {num(tr_bench[(topo, bt)], 3)} & {num(bsp, 3)} & {tmax} & {num(tsp, 3)} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

sp_cols = {0: CBLUE, 1: CORANGE, 2: CGREEN}
sp_names = ["setosa", "versicolor", "virginica"]
sp_marks = {0: "o", 1: "s", 2: "^"}

def scatter_by_class(ax, A, title, xlabel, ylabel):
    for c in range(3):
        for sp_id, mk in sp_marks.items():
            mask = (labs == c) & (splits == sp_id)
            ax.scatter(A[mask, 0], A[mask, 1], s=17 if sp_id == 0 else 25, c=[sp_cols[c]], marker=mk,
                       alpha=0.85 if sp_id == 0 else 0.95, edgecolors="white", linewidths=0.25)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.2, linewidth=0.5)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.55), layout="constrained")
for i, r in enumerate(seeds):
    s = int(r["seed"])
    h = history[history[:, 0] == s]
    if trapped_mask[i]:
        ax1.plot(h[:, 1], h[:, 2], color=CVERM, lw=1.5, alpha=0.9, label="Collapse rang 1" if s == trap_ids[0] else None)
    else:
        ax1.plot(h[:, 1], h[:, 2], color=CBLUE if s == best_seed else CGREY, lw=1.5 if s == best_seed else 0.7,
                 alpha=0.95 if s == best_seed else 0.45, label=f"Graine {best_seed} (meilleure val.)" if s == best_seed else ("Autres graines du bassin" if s == 0 else None))
hv = history[history[:, 0] == best_seed]
ax1.plot(hv[:, 1], hv[:, 3], color=CBLUE, lw=1.0, ls="--", label=f"Validation graine {best_seed}")
ax1.axhline(pca_mse["train"], color=CBLACK, ls="-.", lw=1.0, label="Plafond global PCA (rang 2)")
ax1.axhline(r1_mse["train"], color=CVERM, ls=":", lw=1.1, label="Plafond théorique rang 1 (PC1)")
ax1.set_xscale("symlog", linthresh=100)
ax1.set_yscale("log")
ax1.set_xlim(0, 8300)
ax1.set_ylim(0.002, 0.09)
ax1.set_xlabel("Époque (échelle linéaire < 100 puis log)")
ax1.set_ylabel("MSE d'entraînement")
ax1.set_title("Trajectoires d'apprentissage (16 graines)")
ax1.grid(True, which="both", alpha=0.2, linewidth=0.5)
ax1.legend(loc="upper right", frameon=True, fontsize=6.2)

bins = np.linspace(math.log10(min(seeds["test_mse"]) * 0.85), math.log10(max(seeds["test_mse"]) * 1.15), 20)
ax2.hist(np.log10(bas_rows["test_mse"]), bins=bins, color=CBLUE, alpha=0.85, label=f"Bassin rang 2 ({n_bas})")
ax2.hist(np.log10(trap_rows["test_mse"]), bins=bins, color=CVERM, alpha=0.9, label=f"Collapse rang 1 ({n_trap})")
for val, col, ls, lbl in [(pca_mse["test"], CBLACK, "-.", "PCA test"), (mf("iris_test_mse"), CBLUE, "--", f"Meilleure val. (graine {best_seed})")]:
    ax2.axvline(math.log10(val), color=col, ls=ls, lw=1.2, label=lbl)
xt = np.array([0.0025, 0.003, 0.004, 0.01])
ax2.set_xticks(np.log10(xt))
ax2.set_xticklabels([str(v).replace(".", ",") for v in xt])
ax2.set_xlabel("MSE test à la meilleure époque de validation")
ax2.set_ylabel("Nombre de graines")
ax2.set_title("Bimodalité des solutions après sélection")
ax2.grid(True, axis="y", alpha=0.2, linewidth=0.5)
ax2.legend(loc="upper center", frameon=True, fontsize=6.2)
fig.savefig(f"{B}/fig_loss.pdf", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), layout="constrained")
scatter_by_class(axes[0], Z, "Projection PCA (2D)", f"PC1 ({pct(100*evr[0],1)} %)", f"PC2 ({pct(100*evr[1],1)} %)")
axes[0].axhline(0.0, color=CBLACK, ls=":", lw=0.8, alpha=0.6)
scatter_by_class(axes[1], h_ae, f"Code latent AE ({best_seed})", "Neurone latent $h_1$", "Neurone latent $h_2$")

for j, col in enumerate([CBLUE, CORANGE, CGREEN, CPURP]):
    ax_x = Xn[te_m, j]
    ax_y = p_ae[te_m, j]
    axes[2].scatter(ax_x, ax_y, s=16, color=col, alpha=0.85, label=var_names[j])
axes[2].plot([0, 1], [0, 1], color=CBLACK, ls="--", lw=0.9)
axes[2].set_xlim(0, 1.03)
axes[2].set_ylim(0, 1.03)
axes[2].set_aspect("equal")
axes[2].set_xlabel("Cible normalisée")
axes[2].set_ylabel("Reconstruction AE")
axes[2].set_title("Prédictions test par variable")
axes[2].grid(True, alpha=0.2, linewidth=0.5)
axes[2].legend(loc="lower right", frameon=True, fontsize=6.2)

handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=sp_cols[c], markersize=6, label=sp_names[c]) for c in range(3)]
handles += [Line2D([0], [0], marker=mk, color="w", markerfacecolor=(0.35, 0.35, 0.35), markersize=5, label=lbl)
            for mk, lbl in (("o", "train"), ("s", "val."), ("^", "test"))]
fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False, fontsize=6.5)
fig.savefig(f"{B}/fig_latent.pdf", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), layout="constrained")
xpos = np.arange(4)
wbar = 0.35
axes[0].bar(xpos - wbar / 2, pca_r2["test"], width=wbar, color=CBLUE, label="PCA rang 2")
axes[0].bar(xpos + wbar / 2, ae_r2_file["test"], width=wbar, color=CORANGE, label="AE meilleure val.")
axes[0].set_xticks(xpos)
axes[0].set_xticklabels(["L. sép.", "l. sép.", "L. pét.", "l. pét."], fontsize=7)
axes[0].set_ylim(0.6, 1.03)
axes[0].set_ylabel("$R^2$ sur le test")
axes[0].set_title("$R^2$ par variable (test)")
axes[0].grid(True, axis="y", alpha=0.2, linewidth=0.5)
axes[0].legend(loc="lower right", frameon=True, fontsize=6.5)

cats = ["4D norm.", "PCA 2D", "AE 2D"]
v_all = [sil["four_all"], sil["pca_all"], sil["ae_all"]]
v_te = [sil["four_test"], sil["pca_test"], sil["ae_test"]]
xp2 = np.arange(3)
axes[1].bar(xp2 - wbar / 2, v_all, width=wbar, color=CBLUE, label="Tout ($n=150$)")
axes[1].bar(xp2 + wbar / 2, v_te, width=wbar, color=CGREEN, label="Test ($n=24$)")
for xi, v in zip(xp2 - wbar / 2, v_all):
    axes[1].text(xi, v + 0.008, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=6.5)
for xi, v in zip(xp2 + wbar / 2, v_te):
    axes[1].text(xi, v + 0.008, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=6.5)
axes[1].set_xticks(xp2)
axes[1].set_xticklabels(cats)
axes[1].set_ylim(0, 0.62)
axes[1].set_ylabel("Score de silhouette moyen")
axes[1].set_title("Séparation des 3 espèces")
axes[1].grid(True, axis="y", alpha=0.2, linewidth=0.5)
axes[1].legend(loc="lower right", frameon=True, fontsize=6.5)

for i, r in enumerate(seeds):
    c = CVERM if trapped_mask[i] else CBLUE
    m = "X" if trapped_mask[i] else "o"
    ax_mark = "*" if int(r["seed"]) == best_seed else m
    axes[2].scatter(r["val_mse"], r["test_mse"], color=c, marker=ax_mark, s=48 if int(r["seed"]) == best_seed else 22, zorder=4 if int(r["seed"]) == best_seed else 3)
lim = [0.0019, 0.014]
axes[2].plot(lim, lim, color=CGREY, ls=":", lw=0.9, label="$y = x$")
axes[2].axvline(pca_mse["val"], color=CBLACK, ls="--", lw=0.8)
axes[2].axhline(pca_mse["test"], color=CBLACK, ls="--", lw=0.8, label="MSE PCA")
axes[2].annotate(f"meilleure val.\n(graine {best_seed})", xy=(mf("iris_val_mse"), mf("iris_test_mse")),
                 xytext=(0.00255, 0.0062), arrowprops=dict(arrowstyle="->", lw=0.7, color=CBLACK), fontsize=6.3)
axes[2].set_xscale("log")
axes[2].set_yscale("log")
axes[2].set_xlim(0.00205, 0.0092)
axes[2].set_ylim(0.0022, 0.014)
axes[2].set_xticks([0.0025, 0.004, 0.007])
axes[2].set_xticklabels(["0,0025", "0,004", "0,007"])
axes[2].set_yticks([0.0025, 0.004, 0.007, 0.012])
axes[2].set_yticklabels(["0,0025", "0,004", "0,007", "0,012"])
axes[2].set_xlabel("MSE validation (log)")
axes[2].set_ylabel("MSE test (log)")
axes[2].set_title("Validation contre test (16 graines)")
axes[2].grid(True, which="both", alpha=0.2, linewidth=0.5)
axes[2].legend(loc="lower right", frameon=True, fontsize=6.3)
fig.savefig(f"{B}/fig_metrics.pdf", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.7), layout="constrained")
ax = axes[0][0]
styles = [(CBLUE, "-", "SCAL"), (CBLUE, "--", "SIMD")]
for (wl, lbl), (col, _, _) in zip(WLS[1:], [(CBLUE, "", ""), (CGREEN, "", "")]):
    for md, mshort in MODES:
        pass
for (wl, lbl), col in ((WLS[1], CBLUE), (WLS[2], CGREEN)):
    for md, mshort in (("infer", "inf."), ("tape", "AD")):
        ls = "-" if md == "infer" else "--"
        ts = [1, 2, 4, 8]
        ys_s = [bs[("E8", wl, md, t)] / bs[("E8", wl, md, 1)] for t in ts]
        ys_m = [bm[("E8", wl, md, t)] / bm[("E8", wl, md, 1)] for t in ts]
        ax.plot(ts, ys_s, color=col, ls=ls, marker="o", markersize=3, lw=1.2, label=f"{lbl} {mshort} SCAL")
        ax.plot(ts, ys_m, color=col, ls=ls, marker="s", markersize=2.5, lw=1.0, alpha=0.6, label=f"{lbl} {mshort} SIMD")
ax.plot([1, 8], [1, 8], color=CBLACK, ls=":", lw=0.9, label="Idéal ($y=T$)")
ax.set_xticks([1, 2, 4, 8])
ax.set_ylim(0.8, 7.2)
ax.set_xlabel("Threads $T$ (cœurs E uniquement)")
ax.set_ylabel("Speedup par rapport à $T=1$")
ax.set_title("Passage à l'échelle sur les 8 cœurs E")
ax.grid(True, alpha=0.2, linewidth=0.5)
ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=5.8)

ax = axes[0][1]
for (topo, ts), col, lbl in zip(TOPOS, [CBLUE, CGREEN, CORANGE], ["2 cœurs P physiques", "8 cœurs E", "10 cœurs P+E"]):
    ys_s = [bs[(topo, "w1_32x8x32", "infer", t)] / bs[(topo, "w1_32x8x32", "infer", 1)] for t in ts]
    ys_m = [bm[(topo, "w1_32x8x32", "infer", t)] / bm[(topo, "w1_32x8x32", "infer", 1)] for t in ts]
    ax.plot(ts, ys_s, color=col, ls="-", marker="o", markersize=3, lw=1.2, label=f"{lbl} SCAL")
    ax.plot(ts, ys_m, color=col, ls="--", marker="s", markersize=2.5, lw=1.0, alpha=0.65, label=f"{lbl} SIMD")
ax.plot([1, 10], [1, 10], color=CBLACK, ls=":", lw=0.9, label="Idéal ($y=T$)")
ax.set_xticks([1, 2, 4, 8, 10])
ax.set_ylim(0.8, 7.2)
ax.set_xlabel("Threads $T$ (topologie CPU affinitaire)")
ax.set_ylabel("Speedup inférence (32→8→32)")
ax.set_title("Effet de la topologie hybride P/E")
ax.grid(True, alpha=0.2, linewidth=0.5)
ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=5.8)

ax = axes[1][0]
labels_g = ["4x2 inf.", "4x2 AD", "32x8 inf.", "32x8 AD", "64x16 inf.", "64x16 AD"]
gx = np.arange(6)
gb_p = [bm[("P2", wl, md, 1)] / bs[("P2", wl, md, 1)] for wl, _ in WLS for md, _ in MODES]
gb_e = [bm[("E8", wl, md, 1)] / bs[("E8", wl, md, 1)] for wl, _ in WLS for md, _ in MODES]
ax.bar(gx - wbar / 2, gb_p, width=wbar, color=CBLUE, label="Cœurs P (T=1)")
ax.bar(gx + wbar / 2, gb_e, width=wbar, color=CORANGE, label="Cœurs E (T=1)")
for xi, v in zip(gx - wbar / 2, gb_p):
    ax.text(xi, v + 0.04, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=5.8, rotation=90)
ax.axhline(1.0, color=CBLACK, ls="--", lw=0.8)
ax.set_xticks(gx)
ax.set_xticklabels(labels_g, rotation=25, ha="right", fontsize=6.5)
ax.set_ylim(0, 2.85)
ax.set_ylabel("Débit SIMD / débit SCAL")
ax.set_title("Gain de la vectorisation AVX2 à 1 thread")
ax.grid(True, axis="y", alpha=0.2, linewidth=0.5)
ax.legend(loc="upper left", frameon=True, fontsize=6.5)

ax = axes[1][1]
for topo, col, lbl in zip(("P2", "E8", "H10"), (CBLUE, CGREEN, CORANGE), ("2 cœurs P physiques", "8 cœurs E", "10 cœurs P+E")):
    ts = [t for t in tr_stats[topo][5] if True]
    ax.plot([x[0] for x in ts], [x[1] for x in ts], color=col, marker="o", markersize=3.5, lw=1.2, label=lbl)
ax.plot([1, 10], [1, 10], color=CBLACK, ls=":", lw=0.9, label="Idéal ($y=T$)")
ax.set_xticks([1, 2, 4, 8, 10])
ax.set_xlabel("Threads $T$ pendant l'entraînement")
ax.set_ylabel("Speedup d'entraînement")
ax.set_title(f"Entraînement ({tr_ntrain} éch., {tr_epochs} époques)")
ax.grid(True, alpha=0.2, linewidth=0.5)
ax.legend(loc="upper left", frameon=True, fontsize=6.5)
fig.savefig(f"{B}/fig_perf.pdf", bbox_inches="tight")
plt.close(fig)

an = {
    "metrics": metrics,
    "pca": {
        "mse": pca_mse,
        "r2": {k: list(v) for k, v in pca_r2.items()},
        "evr": list(evr),
        "rank1_mse": r1_mse,
        "silhouette": sil,
    },
    "ae_best_val": {
        "seed": best_seed,
        "best_ep": int(best_row["best_ep"]),
        "r2_file": {k: list(v) for k, v in ae_r2_file.items()},
        "mse_file": ae_mse_file,
    },
    "norm_check": {"max_abs_t_minus_xn": norm_err, "norm_file_err": norm_file_err},
    "seeds_stats": {
        "n_seeds": n_seeds, "basin_count": n_bas, "trap_count": n_trap, "trap_ids": trap_ids,
        "trap_rel_rank1_max": trap_rel_max, "basin_test_q": list(bas_te_q),
        "full_conv_count": n_full, "full_conv_te_med": full_te_med,
        "best_test_seed": best_test_seed, "best_test_mse": best_test_mse,
        "stats_bt": stats_bt, "val_gain_pct": val_gain_pct, "test_gap_pct": test_gap_pct,
        "best_test_gain_pct": best_test_gain_pct,
    },
    "bench": {
        "tr_stats": {k: v for k, v in tr_stats.items()},
        "amdahl_serial_e": amd_e,
        "blas": blas_res,
        "simd_t1_p2_max": simd_t1_p2_max,
        "simd_t1_e8_max": simd_t1_e8_max,
        "par_e8_s_max": par_e8_s_max,
        "par_e8_m_max": par_e8_m_max,
    },
    "code": {
        "golf_lines": golf_lines, "golf_bytes": golf_bytes,
        "kmeta_lines": km_lines, "kmeta_bytes": km_bytes,
        "modelk_chars": mk_chars, "meta_lines": meta_lines, "meta_bytes": meta_bytes,
        "vec_distinct_loops": len(vec_loops), "vec_32b_lines": vec_32b, "vec_opt_lines": vec_opt_lines,
    },
}
add("CiValDiffMean", stats_bt["val"][3])
add("CiTestDiffMean", stats_bt["test"][3])
add("CiBootN", 20000, integer=True)
nm = np.loadtxt(B + "/norm.txt")
add("NormMinOne", float(nm[0,0]), prec=2)
add("NormMinTwo", float(nm[1,0]), prec=2)
add("NormMinThree", float(nm[2,0]), prec=2)
add("NormMinFour", float(nm[3,0]), prec=2)
add("NormMaxOne", float(nm[0,0] + 1.0/nm[0,1]), prec=2)
add("NormMaxTwo", float(nm[1,0] + 1.0/nm[1,1]), prec=2)
add("NormMaxThree", float(nm[2,0] + 1.0/nm[2,1]), prec=2)
add("NormMaxFour", float(nm[3,0] + 1.0/nm[3,1]), prec=2)
add("BenchConfigs", 66, integer=True)
add("BenchPairs", 7, integer=True)
add("BenchRunsPerPoint", 14, integer=True)
add("GradFdEps", 1e-6, prec=2)

os.makedirs(B, exist_ok=True)
with open(B + "/results.tex", "w", encoding="utf-8") as f:
    for name, body in macros.items():
        f.write(body)
with open(f"{B}/analysis.json", "w", encoding="utf-8") as f:
    json.dump(an, f, indent=2, ensure_ascii=False)

print(f"analyse OK: {len(macros)} macros, 4 figures, 5 tableaux")
print(f"PCA test MSE={pca_mse['test']:.6f} AE best-val={mf('iris_test_mse'):.6f} basin med={float(bas_te_q[1]):.6f} trap rel rank1 max={100*trap_rel_max:.3f}%")
print(f"Speedups E8 max SCAL={par_e8_s_max:.2f} SIMD={par_e8_m_max:.2f}; train E8 peak={tr_stats['E8'][2]:.2f} (T={tr_stats['E8'][1]})")
