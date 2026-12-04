"""score_mountain.py - single read of the mountain test. Labels: frozen_mountain. Usable = sure wall answer, no BAD flag
(NOT_A_BUILDING | FOOTPRINT_WRONG), as the earthen-region test: y = 1 ADOBE_PISE / RUBBLE_STONE, 0 CONCRETE_BLOCK_OR_RC. Predictors (from
the sample file mountain_sample = the mountain read-out of the held-out zone fit, V2; replaced by score_mountain_run.py): current-stock
P(ES) p_nat, building-ranking model alone p_s2; baselines census commune PS share (census_targets), GEM 1 km cell earthen-or-stone share
(gem_1km; nearest cell centre <= 1.5 km), constant rate (the training label rate as printed by the earthen-region run). Metrics: AUC,
log loss, Brier, mean P vs observed. Commune-cluster bootstrap 2,000, seed 20261116; paired differences against the census share.
PRIMARY: weighted (column 'weight', the earthen-region test rule) AUC difference current-stock minus census share. Secondary:
unweighted; design weight N_h / n_h; building-ranking model alone; GEM; by stratum (counts and observed shares). Code test: env
TM_DRYRUN=1 uses fake labels and writes to the folder in TM_OUT. Outputs in 'out'. Usage: python -I -X utf8 score_mountain.py"""
import os, re, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, log_loss
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common; common.set_data(os.environ["EXPOSURE_DATA"])
NS = common.data_path("out"); DRY = os.environ.get("TM_DRYRUN") == "1"
OUTP = os.path.join(os.environ["TM_OUT"], "score_mountain_DRYRUN.txt") if DRY else os.path.join(NS, "score_mountain.txt")
assert DRY or not os.path.exists(OUTP), "test M was already scored once (single use)"
OUT = open(OUTP, "w", encoding="utf-8", newline="\n")
def say(s=""): print(s, flush=True); OUT.write(str(s) + "\n"); OUT.flush()
S = pd.read_csv(common.data_path("mountain_sample"), dtype={"id": str})
if DRY:
    rng = np.random.default_rng(1); L = S[["task_id"]].copy()
    L["wall"] = rng.choice(["ADOBE_PISE", "RUBBLE_STONE", "CONCRETE_BLOCK_OR_RC", None], len(L), p=[0.2, 0.2, 0.45, 0.15]); L["flags"] = ""
    say("DRY RUN WITH FAKE LABELS — not a result")
else:
    L = pd.read_csv(common.data_path("frozen_mountain"), dtype={"id": str})[["task_id", "wall", "flags"]]
X = S.merge(L, on="task_id", how="left", validate="1:1"); fl = X["flags"].fillna("").astype(str)
bad = fl.str.contains("NOT_A_BUILDING|FOOTPRINT_WRONG", regex=True)
X["y"] = X.wall.map({"ADOBE_PISE": 1, "RUBBLE_STONE": 1, "CONCRETE_BLOCK_OR_RC": 0})
say(f"drawn {len(S)}; labelled {int(X.wall.notna().sum() + (X.wall.isna() & (fl != '')).sum())} with a wall answer or a flag; BAD flag {int(bad.sum())}; "
    f"no sure wall answer (not flagged) {int((X.y.isna() & ~bad).sum())}")
say("  by stratum: drawn / BAD / no answer / usable / earthen or stone: " + "; ".join(
    f"{s} {int((X.stratum == s).sum())} / {int((bad & (X.stratum == s)).sum())} / {int((X.y.isna() & ~bad & (X.stratum == s)).sum())} / "
    f"{int((X.y.notna() & ~bad & (X.stratum == s)).sum())} / {int(((X.y == 1) & ~bad & (X.stratum == s)).sum())}" for s in ("H", "M", "L")))
X = X[X.y.notna() & ~bad].reset_index(drop=True); y = X.y.values.astype(int)
say(f"usable {len(X)}: earthen or stone {y.sum()}, concrete {(y == 0).sum()}; communes {X.iso.nunique()}")
# baselines
T = pd.read_csv(common.data_path("census_targets")).set_index("iso")
def ecef(lon, lat):
    lo, la = np.radians(lon), np.radians(lat); R = 6_371_000
    return np.c_[R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)]
G = pd.read_csv(common.data_path("gem_1km"), usecols=["LONGITUDE", "LATITUDE", "TAXONOMY", "BUILDINGS"])
mat = G.TAXONOMY.str.split("/").str[0]; G["ps"] = np.where(mat.isin(["MUR+ADO", "E+ETO"]) | mat.str.startswith("MUR+ST"), G.BUILDINGS, 0.0)
GP = G.groupby(["LONGITUDE", "LATITUDE"])[["BUILDINGS", "ps"]].sum().reset_index(); GP["share"] = GP.ps / GP.BUILDINGS
d, i = cKDTree(ecef(GP.LONGITUDE.values, GP.LATITUDE.values)).query(ecef(X.lon.values, X.lat.values))
line = [l for l in open(os.path.join(NS, "zone_fit_earthen_region_reference.txt"), encoding="utf-8") if "baseline: constant rate" in l and "|" in l and "paired" not in l][0]
rate = float(re.search(r"\| ([\d.]+) vs [\d.]+\s*$", line).group(1))
PRED = {"current-stock (V2 NATIONAL)": X.p_nat.values, "building-ranking model alone": X.p_s2.values,
        "baseline: census commune PS": T.PS.reindex(X.iso).values, "baseline: GEM 1 km cell": np.where(d <= 1500, GP.share.values[i], np.nan),
        "baseline: constant rate": np.full(len(X), rate)}
say(f"constant rate {rate:.3f} (reference earthen_region print); GEM cell within 1.5 km for {int(np.isfinite(PRED['baseline: GEM 1 km cell']).sum())} of {len(X)}")
def wauc(yy, p, w): return roc_auc_score(yy, p, sample_weight=w) if 0 < yy.sum() < len(yy) and np.ptp(p) > 0 else np.nan
def metrics(p, yy, w):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return (wauc(yy, p, w), log_loss(yy, pc, sample_weight=w, labels=[0, 1]), np.average((p - yy) ** 2, weights=w), np.average(p, weights=w), np.average(yy, weights=w))
def ci(v):
    v = np.array(v, float); v = v[~np.isnan(v)]; return f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]" if len(v) else "[n/a]"
def report(title, w, seed=20261116, base="baseline: census commune PS"):
    ok = np.all([np.isfinite(p) for p in PRED.values()], 0); com = X.iso.values
    say(f"\n=== {title}: n {len(y)}; every predictor available {ok.sum()} (earthen or stone {y[ok].sum()}) ===")
    uc = np.array(sorted(set(com[ok]))); ib = {c: np.where(ok & (com == c))[0] for c in uc}; rb = np.random.default_rng(seed)
    BOOT = [np.concatenate([ib[c] for c in rb.choice(uc, len(uc), replace=True)]) for _ in range(2000)]
    say(f"  bootstrap 2,000 commune resamples ({len(uc)} communes), seed {seed}")
    M0, BM = {}, {}
    for k, p in PRED.items():
        M0[k] = metrics(p[ok], y[ok], w[ok]); BM[k] = [metrics(p[b], y[b], w[b]) for b in BOOT]
        say(f"  {k:30} | AUC {M0[k][0]:.3f} {ci([b[0] for b in BM[k]])} | log loss {M0[k][1]:.4f} {ci([b[1] for b in BM[k]])} | "
            f"Brier {M0[k][2]:.4f} {ci([b[2] for b in BM[k]])} | mean P {M0[k][3]:.3f} vs observed {M0[k][4]:.3f}")
    for k in [k for k in PRED if k != base]:
        say(f"  paired {k:30} - census share | dAUC {M0[k][0] - M0[base][0]:+.3f} {ci([a[0] - b[0] for a, b in zip(BM[k], BM[base])])} | "
            f"dlog loss {M0[k][1] - M0[base][1]:+.4f} {ci([a[1] - b[1] for a, b in zip(BM[k], BM[base])])}")
report("test M, WEIGHTED (primary: dAUC current-stock - census share)", X.weight.values.astype(float))
report("test M, UNWEIGHTED (secondary)", np.ones(len(X)))
report("test M, DESIGN WEIGHT N_h / n_h (secondary)", X.design_weight.values.astype(float))
O = X[["task_id", "source", "id", "iso", "stratum", "weight", "design_weight", "y"]].copy()
for k, v in PRED.items(): O[k] = v
O.to_csv(os.path.join(os.environ["TM_OUT"], "score_mountain_predictions_DRYRUN.csv") if DRY else os.path.join(NS, "score_mountain_predictions.csv"), index=False)
OUT.close()
