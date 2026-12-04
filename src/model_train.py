"""model_train.py - label- and census-supervised building-type model (4 classes: PS earthen / stone, CH concrete house,
AV apartment / villa, MK makeshift / other): loss = mean commune KL(census || model dwelling share) + lambda x mean label log loss +
L2 x sum w^2, lambda / L2 by inner grouped cross-validation (province); held-out whole provinces for the tests, then a refit on all
provinces outside the earthquake zone and a prediction of the zone. Storeys from the GBA height rule and the visible-class mix.
The header (everything above the 'bags (national sample)' marker line) defines the covariates (rfeat), the visible-class model
(vis_probs), the medina flag and the storey rule, and is executed on its own by zone_frame.py; two_stage.py and model_refit.py execute
slices of this file. Usage: python -I -X utf8 model_train.py [suffix]   (data json named by EXPOSURE_DATA; outputs in its 'out')"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "3"); os.environ.setdefault("MKL_NUM_THREADS", "3"); os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import glob, pickle, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, torch
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False); torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
SUF = sys.argv[1] if len(sys.argv) > 1 else ""; SEED = 20261103; C = ["PS", "CH", "AV", "MK"]; OUT = []
LAMS, L2S = [0.3, 1.0, 3.0], [1e-2, 3e-2, 1e-1, 3e-1, 1.0]   # L2 grid (extended below while the best L2 is at an edge)
def say(s=""): print(s, flush=True); OUT.append(str(s))
def stack(ps):   # = np.vstack([np.hstack([cls, fp]) ...]).astype(float32), filled part by part (lower peak memory)
    n = sum(len(q["source"]) for q in ps); out = np.empty((n, 1536), np.float32); i = 0
    for q in ps: c, f = q["esri_cls"], q["esri_fp"]; out[i:i + len(c), :c.shape[1]] = c; out[i:i + len(c), c.shape[1]:] = f; i += len(c)
    return out
REG = pickle.load(open(Path(common.data_path("visual_model")), "rb"))["regions"]
CATS = {"epoch": ["-1", "0", "1", "2", "3", "4", "5"], "region": REG}
DROP = set(open(Path(common.data_path("no_imagery"))).read().split()) | {"MA-01-573-0100", "MA-02-381-0100"}

def rfeat(a):   # building covariates + missing indicator for census_rural
    X = pd.DataFrame({"elev": a.elev_m, "slope": a.slope_deg_1km, "relief": a.relief_7km_m, "census_rural": a.census_rural_dwelling_norm,
                      "log_road": np.log1p(a.road_dist_m.clip(lower=0)), "log_urb": np.log1p(a.dist_urban_centre_m.clip(lower=0)),
                      "log_n100": np.log1p(a.n_bldg_100m.clip(lower=0)), "log_area": np.log1p(a.area_m2.clip(lower=0)),
                      "wsf_missing": a.wsf_first_year.isna().astype(float), "kapos": a.kapos.astype(float)}).astype(float).reset_index(drop=True)
    X["census_rural_missing"] = X.census_rural.isna().astype(float)
    ep = a.obat_epoch.fillna(-1).astype(int).astype(str).values
    for v in CATS["epoch"]: X[f"epoch={v}"] = (ep == v).astype(float)
    for r in CATS["region"]: X[f"region={r}"] = (a.region.values == r).astype(float)
    return X
M21 = pickle.load(open(Path(common.data_path("visual_model")), "rb")); CL21 = M21["classes"]; RS = "RURAL_SMALL_CONCRETE_OR_RUBBLE"
MED = gpd.read_file(Path(common.data_path("medina")))
def in_medina(a): return np.isin(np.arange(len(a)), gpd.sjoin(gpd.GeoDataFrame(geometry=gpd.points_from_xy(a.lon, a.lat), crs=4326), MED[["geometry"]], predicate="within").index)
def vis_probs(a, img):   # visible-class model (visual_model); img(c0, c1) -> image rows
    S = pd.DataFrame({"urban": a.urban.astype(float).values, "mountain": a.mountain.astype(float).values})
    for r in REG: S[f"region={r}"] = (a.region.values == r).astype(float)
    P = np.zeros((len(a), len(CL21)))
    for c0 in range(0, len(a), 10000):
        z = np.full((min(10000, len(a) - c0), len(CL21)), -1e9)
        z[:, M21["model"].classes_] = M21["model"].decision_function(np.hstack([S.values[c0:c0 + 10000], img(c0, c0 + 10000)])); P[c0:c0 + 10000] = softmax(z / M21["T"], axis=1)
    return P
def hclass(h): return np.select([h <= 4.5, h <= 7.5, h <= 10.5, h <= 13.5, h <= 22], [1, 2, 3, 4, 5], 8).astype(float)
def v32_storeys(a, P, med):   # height rule: GBA band; GBA missing / low -> fallback by kind and locality
    h = a.gba_height_m.values.astype(float); k = hclass(np.nan_to_num(h, nan=0.0)); ok3 = np.isfinite(h) & (h >= 3); ok5 = np.isfinite(h) & (h >= 5)
    E_rc, P_rc = np.where(ok3, k, 2.5), np.where(ok3, (k >= 3).astype(float), 0.5)                       # RC suburban / rural: H2 / H3
    E_uc = np.where(med, np.where(ok3, k, 1.5), np.where(ok5, k, 3.5))                                    # urban city: H3 / H4; medina H1 / H2
    P_uc = np.where(med, np.where(ok3, k >= 3, False), np.where(ok5, k >= 3, True)).astype(float)
    uc, rs = P[:, CL21.index("URBAN_CITY")], P[:, CL21.index(RS)]; w = np.where(a.smod.values >= 21, uc / np.maximum(uc + rs, 1e-12), 0.0)
    return w * E_uc + (1 - w) * E_rc, w * P_uc + (1 - w) * P_rc, ~ok3, w

# ---------------- bags (national sample) ----------------
A = pd.read_parquet(Path(common.data_path("national_attributes"))); A["id"] = A.id.astype(str); A = A.drop_duplicates(["source", "id"]).reset_index(drop=True)
parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(Path(common.data_path("national_features_dir")) / "part_*.npz")))]
fk = np.concatenate([np.char.add(np.char.add(p["source"].astype(str), "|"), p["id"].astype(str)) for p in parts])
fi = pd.Series(np.arange(len(fk)), index=fk); pos = fi.reindex(A.source + "|" + A.id).values; assert np.isfinite(pos).all()
A = A[~A.iso.isin(DROP)].reset_index(drop=True)
pos = fi.reindex(A.source + "|" + A.id).values.astype(int)
IMGB = stack(parts); del parts
PvB = vis_probs(A, lambda c0, c1: IMGB[pos[c0:c1]]); medB = in_medina(A)
stB, p3B, flagB, wB = v32_storeys(A, PvB, medB); DW = np.maximum(1.0, stB * A.area_m2.values / 80.0)
T = pd.read_csv(Path(common.data_path("census_targets"))).set_index("iso")
resid = (A.obat_use.values != 2); A["prov"] = A.iso.str[:9]
say(f"bag buildings {len(A):,} in {A.iso.nunique()} communes; OBAT non-residential left out of shares {int((~resid).sum())}; "
    f"GBA missing / < 3 m (storeys from the fallback) {flagB.mean():.3f}; mean urban-city weight {wB.mean():.3f}; medina {medB.sum()}; mean storeys {stB.mean():.2f}; all communes with census targets: {set(A.iso) <= set(T.index)}")

# ---------------- labels (non-frozen) ----------------
BAD = "NOT_A_BUILDING|FOOTPRINT_WRONG"
SA = pd.read_csv(Path(common.data_path("sample_attributes")), dtype={"id": str}); SA["task_id"] = [f"N{i + 1:04d}" for i in range(len(SA))]
L1 = pd.read_csv(Path(common.data_path("labels_train")))[["task_id", "cls", "flags", "wall"]].merge(SA, on="task_id")
L2_ = pd.read_csv(Path(common.data_path("labels_targeted")), dtype={"id": str}); L3 = pd.read_csv(Path(common.data_path("labels_adobe_areas")), dtype={"id": str})
Lb = pd.concat([L1.assign(origin="train"), L2_.assign(origin="targeted"), L3.assign(origin="adobe_areas")], ignore_index=True)
n0 = len(Lb); Lb = Lb[~Lb["flags"].fillna("").str.contains(BAD, regex=True)]
Lb["y"] = Lb.wall.map({"ADOBE_PISE": 1, "RUBBLE_STONE": 1, "CONCRETE_BLOCK_OR_RC": 0}); Lb = Lb[Lb.y.notna() & ~Lb.iso.isin(DROP)].reset_index(drop=True)
Lb["prov"] = Lb.iso.str[:9]
FEAT = {"N": np.load(Path(common.data_path("image_features_sample")), allow_pickle=True), "T": np.load(Path(common.data_path("image_features_targeted")), allow_pickle=True),
        "H": np.load(Path(common.data_path("image_features_adobe_areas")), allow_pickle=True)}
IMGL = np.zeros((len(Lb), 1536))
for p, F in FEAT.items():
    m = Lb.task_id.str.startswith(p).values
    if m.any(): q = pd.Index(F["task_id"]).get_indexer(Lb.task_id[m]); assert (q >= 0).all(); IMGL[m] = np.hstack([F["esri_cls"][q], F["esri_fp"][q]])
say(f"labels: {n0} rows -> {len(Lb)} used (PS {int(Lb.y.sum())}, concrete {int((Lb.y == 0).sum())}); by origin {Lb.origin.value_counts().to_dict()}")

# ---------------- held-out provinces ----------------
B0 = pd.read_parquet(Path(common.data_path("strata")), columns=["source", "id", "iso"]); B0["id"] = B0.id.astype(str)
E0 = pd.read_parquet(Path(common.data_path("event_keys")), columns=["source", "id"]); E0["id"] = E0.id.astype(str)
tz_prov = set(B0.merge(E0, on=["source", "id"]).iso.str[:9]); del B0
elig = sorted(set(A.prov) - tz_prov); rng = np.random.default_rng(SEED); HO = []
for r in sorted({p[:5] for p in elig}):
    ps = [p for p in elig if p[:5] == r]; k = max(1, int(np.floor(0.2 * len(ps) + 0.5))); HO += sorted(rng.choice(ps, k, replace=False).tolist())
say(f"provinces: sample {A.prov.nunique()}, with a touched-zone commune {len(tz_prov & set(A.prov))}, eligible {len(elig)}; HELD OUT {len(HO)}: {HO}")
hoB, hoL = A.prov.isin(HO).values, Lb.prov.isin(HO).values
say(f"held-out: {hoB.sum():,} bag buildings in {A.iso[hoB].nunique()} communes; labels {hoL.sum()} (PS {int(Lb.y[hoL].sum())})")

# ---------------- design matrices ----------------
XcB, XcL = rfeat(A), rfeat(Lb); cov_cols = list(XcB.columns)
med = pd.concat([XcB[~hoB], XcL[~hoL]]).median()
XB = np.empty((len(A), len(cov_cols) + 1536)); XB[:, :len(cov_cols)] = XcB.fillna(med).values
for c0 in range(0, len(A), 20000): XB[c0:c0 + 20000, len(cov_cols):] = IMGB[pos[c0:c0 + 20000]]
del IMGB, XcB
XL = np.hstack([XcL.fillna(med).values, IMGL]); NF = XB.shape[1]
say(f"inputs: {len(cov_cols)} covariates + 1536 image = {NF}")
cidx_all = pd.Categorical(A.iso).codes; CI = pd.Categorical(A.iso).categories; Tt = T.loc[CI, C].values
MULT = np.ones((len(A), 4)); MULT[:, 2] = DW
XBt, XLt = torch.from_numpy(XB), torch.from_numpy(XL)

def stats(mb, ml):
    s = np.zeros(NF); s2 = np.zeros(NF); n = 0
    for c0 in range(0, len(XB), 20000):
        x = XB[c0:c0 + 20000][mb[c0:c0 + 20000]]; s += x.sum(0); s2 += (x * x).sum(0); n += len(x)
    x = XL[ml]; s += x.sum(0); s2 += (x * x).sum(0); n += len(x)
    mu = s / n; sd = np.sqrt(np.maximum(s2 / n - mu * mu, 0)); sd[sd < 1e-9] = 1.0; return mu, sd
def eff(W, b, mu, sd): Weff = W / torch.from_numpy(sd)[:, None]; return Weff, b - torch.from_numpy(mu) @ Weff
def shares(logit, mb):
    q = torch.softmax(logit[mb], 1) * torch.from_numpy(MULT[mb]); ci = torch.from_numpy(cidx_all[mb].astype(np.int64))
    num = torch.zeros(len(CI), 4, dtype=torch.float64).index_add_(0, ci, q); u = np.unique(cidx_all[mb])
    return num[u] / num[u].sum(1, keepdim=True), u
def kl(s, u): t = torch.from_numpy(Tt[u]); return (t * (torch.log(t.clamp_min(1e-300)) - torch.log(s.clamp_min(1e-12)))).sum(1)
def label_ll(logit_l, yl):
    lp = torch.log_softmax(logit_l, 1); yt = torch.from_numpy(yl)
    return -(yt * lp[:, 0] + (1 - yt) * torch.logsumexp(lp[:, 1:3], 1))
def fit(mb, ml, lam, l2):
    mb = mb & resid; mu, sd = stats(mb, ml)
    W = torch.zeros(NF, 4, dtype=torch.float64, requires_grad=True); b = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    yl = Lb.y.values[ml].astype(np.float64); xl = XLt[torch.from_numpy(np.where(ml)[0])]
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=500, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)
    def closure():
        opt.zero_grad(); We, be = eff(W, b, mu, sd); s, u = shares(XBt @ We + be, mb)
        loss = kl(s, u).mean() + lam * label_ll(xl @ We + be, yl).mean() + l2 * (W * W).sum(); loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad(): We, be = eff(W, b, mu, sd)
    return We.detach(), be.detach(), opt.state[W]["n_iter"]
def evaluate(We, be, mb, ml):
    with torch.no_grad():
        s, u = shares(XBt @ We + be, mb & resid); k = kl(s, u).numpy()
        ll = label_ll(XLt[torch.from_numpy(np.where(ml)[0])] @ We + be, Lb.y.values[ml].astype(np.float64)).numpy()
    return k, ll, s.numpy(), u

# ---------------- inner CV on training provinces ----------------
trB, trL = ~hoB, ~hoL
grp = np.concatenate([A.prov.values[trB], Lb.prov.values[trL]]); up = sorted(set(grp)); perm = dict(zip(up, rng.permutation(len(up))))
fold = np.empty(len(grp), int)
for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(grp)), groups=[perm[g] for g in grp])): fold[te] = k
fB = np.full(len(A), -1); fB[trB] = fold[:trB.sum()]; fL = np.full(len(Lb), -1); fL[trL] = fold[trB.sum():]
say("\nInner grouped CV (5 folds by province, training provinces only); criterion = mean commune KL + mean label log loss (pooled)")
GRID = {}
def up(v): return round(v * (3 if round(v / 10 ** np.floor(np.log10(v)), 6) == 1 else 10 / 3), 12)
def down(v): return round(v / (10 / 3 if round(v / 10 ** np.floor(np.log10(v)), 6) == 1 else 3), 12)
for ext in range(5):   # extend the L2 grid by x3 steps while the best L2 is at an edge (at most 4 extensions)
    for lam in LAMS:
        for l2 in L2S:
            if (lam, l2) in GRID: continue
            K_, LL_, its = [], [], []
            for k in range(5):
                We, be, it = fit(trB & (fB != k), trL & (fL != k), lam, l2); kk, ll, _, _ = evaluate(We, be, fB == k, fL == k)
                K_.append(kk); LL_.append(ll); its.append(it)
            K_, LL_ = np.concatenate(K_), np.concatenate(LL_); GRID[(lam, l2)] = (K_.mean() + LL_.mean(), K_.mean(), LL_.mean())
            say(f"  lambda {lam:<4} L2 {l2:<7g} criterion {GRID[(lam, l2)][0]:.4f} (KL {K_.mean():.4f}, label LL {LL_.mean():.4f}) | L-BFGS iterations {its}")
    best = min(GRID, key=lambda t: (round(GRID[t][0], 10), t[0], -t[1])); LAM, L2 = best
    if L2 == max(L2S) and ext < 4: L2S.append(up(max(L2S))); say(f"  best L2 at the upper edge -> grid extended to {L2S[-1]:g}")
    elif L2 == min(L2S) and ext < 4: L2S.insert(0, down(min(L2S))); say(f"  best L2 at the lower edge -> grid extended to {L2S[0]:g}")
    else: break
say(f"CHOSEN lambda {LAM}, L2 {L2}")

# ---------------- held-out province tests ----------------
We, be, it = fit(trB, trL, LAM, L2); kk, ll, S_, U_ = evaluate(We, be, hoB, hoL)
cen = T.loc[CI[U_], C].values; wcen = (T.n_rural + T.n_urban)
nat = np.average(T.loc[CI[np.unique(cidx_all[trB])], C].values, axis=0, weights=wcen.loc[CI[np.unique(cidx_all[trB])]].values)
say(f"\nHELD-OUT PROVINCES ({len(U_)} communes, {hoL.sum()} labels); fit on training provinces ({it} iterations)")
say(f"(1) commune shares vs 2024 census: mean KL {kk.mean():.4f} (national-mean baseline {np.mean([(t * np.log(np.clip(t, 1e-300, None) / nat)).sum() for t in cen]):.4f})")
for j, c in enumerate(C):
    say(f"    {c}: r {np.corrcoef(S_[:, j], cen[:, j])[0, 1]:.3f} | MAE {np.abs(S_[:, j] - cen[:, j]).mean():.4f} (national mean {nat[j]:.3f}: MAE {np.abs(nat[j] - cen[:, j]).mean():.4f})"
        f" | mean predicted {S_[:, j].mean():.3f} vs census {cen[:, j].mean():.3f}")
def ece(p, y):
    e = 0.0
    for b_ in range(10):
        m = (p > b_ / 10) & (p <= (b_ + 1) / 10) if b_ else (p <= 0.1)
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e
def within(p, y, com):
    num = den = 0.0; per = []
    for cm in np.unique(com):
        m = com == cm; pp, nn = p[m & (y == 1)], p[m & (y == 0)]
        if len(pp) and len(nn):
            num += ((pp[:, None] > nn[None]).sum() + 0.5 * (pp[:, None] == nn[None]).sum()); den += len(pp) * len(nn)
            if m.sum() >= 6: per.append(roc_auc_score(y[m], p[m]))
    return num / den if den else np.nan, int(den), (np.mean(per) if per else np.nan), len(per)
def label_report(name, p, LH, base):
    y = LH.y.values.astype(int); r = ~LH.urban.astype(bool).values; wp, npair, wm, nc = within(p, y, LH.iso.values)
    pc = np.clip(p, 1e-9, 1 - 1e-9)
    say(f"    {name:28} AUC all {roc_auc_score(y, p):.3f} | rural ({r.sum()}) {roc_auc_score(y[r], p[r]) if len(set(y[r])) == 2 else float('nan'):.3f} | within-commune pooled {wp:.3f}"
        f" ({npair} pairs){'' if nc == 0 else f', per-commune mean {wm:.3f} ({nc} communes)'} | log loss {log_loss(y, pc, labels=[0, 1]):.4f} (rate baseline {base:.4f}) | ECE {ece(p, y):.3f}"
        f" | mean P {p.mean():.3f} vs observed {y.mean():.3f}")
LH = Lb[hoL].reset_index(drop=True); yh = LH.y.values; rate = Lb.y[trL].mean(); base = log_loss(yh, np.full(len(yh), rate), labels=[0, 1])
with torch.no_grad(): pLP = torch.softmax(XLt[torch.from_numpy(np.where(hoL)[0])] @ We + be, 1)[:, 0].numpy()
say(f"(2)-(3) held-out labels {len(LH)} (PS {int(yh.sum())}) in {LH.iso.nunique()} communes; score = P(PS)")
label_report("label + census model (label proportions)", pLP, LH, base)
# v4.2 recipe on the same training-province wall labels
nc_ = len(cov_cols); XV = np.hstack([XcL.values, IMGL])
mk = lambda: Pipeline([("ct", ColumnTransformer([("cov", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), list(range(nc_))),
                                                 ("img", Pipeline([("sc", StandardScaler()), ("pca", PCA(128, random_state=20261025))]), list(range(nc_, nc_ + 1536)))])),
                      ("lr", LogisticRegression(max_iter=5000))])
yt_, gt_ = Lb.y.values[trL].astype(int), Lb.iso.values[trL]; Xt_ = XV[trL]; z = np.zeros(len(yt_))
for tr_, te_ in StratifiedGroupKFold(5, shuffle=True, random_state=20261025).split(Xt_, yt_, gt_): z[te_] = mk().fit(Xt_[tr_], yt_[tr_]).decision_function(Xt_[te_])
Tv = minimize_scalar(lambda t: log_loss(yt_, np.clip(expit(z / t), 1e-9, 1 - 1e-9), labels=[0, 1]), bounds=(0.05, 20), method="bounded").x
pV = expit(mk().fit(Xt_, yt_).decision_function(XV[hoL]) / Tv)
label_report(f"v4.2 recipe (labels only, T {Tv:.2f})", pV, LH, base)

# ---------------- refit on all non-touched provinces; predict the touched zone ----------------
WeF, beF, itF = fit(np.ones(len(A), bool), np.ones(len(Lb), bool), LAM, L2)
say(f"\nREFIT on all provinces (bags {int(resid.sum()):,}, labels {len(Lb)}; {itF} iterations); saved model model{SUF}.pkl")
pickle.dump({"W": WeF.numpy(), "b": beF.numpy(), "cov_cols": cov_cols, "median": med, "classes": C, "lambda": LAM, "L2": L2, "held_out": HO},
            open(Path(common.data_path("out")) / f"model{SUF}.pkl", "wb"))
del XB, XBt
EA = pd.read_parquet(Path(common.data_path("event_attributes"))); EA["id"] = EA.id.astype(str); EA = EA.drop_duplicates(["source", "id"]).reset_index(drop=True)
eps = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(Path(common.data_path("event_features_dir")) / "part_*.npz")))]
ek = np.concatenate([np.char.add(np.char.add(p["source"].astype(str), "|"), p["id"].astype(str)) for p in eps])
ei = pd.Series(np.arange(len(ek)), index=ek); ei = ei[~ei.index.duplicated()]; pe = ei.reindex(EA.source + "|" + EA.id).values
assert np.isfinite(pe).all(); pe = pe.astype(int); EF = stack(eps); del eps
XcE = rfeat(EA)[cov_cols].fillna(med).values; P = np.zeros((len(EA), 4))
for c0 in range(0, len(EA), 20000):
    x = torch.from_numpy(np.hstack([XcE[c0:c0 + 20000], EF[pe[c0:c0 + 20000]].astype(np.float64)]))
    with torch.no_grad(): P[c0:c0 + 20000] = torch.softmax(x @ WeF + beF, 1).numpy()
PvE = vis_probs(EA, lambda c0, c1: EF[pe[c0:c1]]); medE = in_medina(EA)
VW = pd.read_parquet(Path(common.data_path("event_taxonomy_wide")), columns=["source", "id", "in_medina"] + [f"p_vis_{c}" for c in CL21]); VW["id"] = VW.id.astype(str)
VW = EA[["source", "id"]].merge(VW.drop_duplicates(["source", "id"]), on=["source", "id"], how="left")
gdiff = np.abs(PvE - VW[[f"p_vis_{c}" for c in CL21]].values).max(); say(f"CHECK visible-class probabilities vs the event taxonomy table: max |diff| {gdiff:.2e}; medina equal {np.array_equal(medE, VW.in_medina.values.astype(bool))}")
assert gdiff < 1e-6
stE, p3E, flagE, wE = v32_storeys(EA, PvE, medE)
R = EA[["source", "id", "iso"]].assign(qPS=P[:, 0], qCH=P[:, 1], qAV=P[:, 2], qMK=P[:, 3], storeys_mean=stE, p_3plus=p3E, gba_fallback=flagE, w_urban_city=wE, obat_use=EA.obat_use.values)
R.to_parquet(Path(common.data_path("out")) / f"event_pred{SUF}.parquet", index=False)
S = {"S1/S2 (PS)": P[:, 0].sum(), "S4 (CH, 1-2 storeys)": (P[:, 1] * (1 - p3E)).sum(), "S5 (CH 3+ storeys, AV)": (P[:, 1] * p3E + P[:, 2]).sum(), "MK (no S class)": P[:, 3].sum()}
say(f"touched zone: {len(EA):,} buildings (OBAT non-residential {int((EA.obat_use == 2).sum())}, included here); GBA fallback {flagE.mean():.3f}; mean urban-city weight {wE.mean():.3f}; medina {medE.sum()}")
for k, v in S.items(): say(f"    {k:24} expected buildings {v:12,.0f} ({v / len(EA):.3f})")
V = pd.read_parquet(Path(common.data_path("event_taxonomy_pre2023"))); V["id"] = V.id.astype(str)
es = V.gem_class.str.match(r"MUR\+(ADO|ST)"); tot = V.prob.sum()
say(f"    taxonomy v3.2 pre-2023 (hand-set table): earthen / stone (MUR+ADO*, MUR+ST*) expected {V.prob[es].sum():,.0f} ({V.prob[es].sum() / tot:.3f} of all; "
    f"{V.prob[es].sum() / V.prob[V.gem_class != 'NONRES'].sum():.3f} of residential) | gem classes summed: {V.gem_class.str.split('/').str[0].value_counts().head(8).to_dict()}")
prov = R.assign(p=R.iso.str[:9]).groupby("p")[["qPS", "qCH", "qAV", "qMK"]].mean()
say("touched zone mean class probabilities per province (provinces with >= 5,000 buildings):\n" + prov[R.iso.str[:9].value_counts().reindex(prov.index) >= 5000].round(3).to_string())
(Path(common.data_path("out")) / f"train{SUF}.txt").write_text("\n".join(OUT), encoding="utf-8")
