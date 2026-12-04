# model_checks_tail.py - appended by model_checks.py; runs inside the two_stage.py namespace.
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
isR = (Lb.origin.values == "al_round1"); setR = Lb.get("set", pd.Series([None] * len(Lb))).values
isRR = isR & (setR == "al_round1_random_test"); assert (hoL[isRR]).all()
S0 = SEED
net1 = train_net(trB, L2S1, "stage 1 training fit"); tick("stage 1 done")
We, be, it_ = fit(trB, trL & ~isR, 0.3, 0.1); tick(f"stage 2 done ({it_} iterations)")
f2 = lambda x: x @ We + be
rR = np.where(resid)[0]; ciR = cidx_all[rR]
Z2 = logits_of(f2, rR, XBt); ZL = logits_of(f2, np.arange(len(Lb)), XLt); y = Lb.y.values.astype(int)
isoL = pd.Index(CI).get_indexer(Lb.iso.values)
mAll = hoL; yA = y[mAll]; comA = Lb.iso.values[mAll]
rH = np.where(hoB & resid)[0]; ciH = cidx_all[rH]; uH = np.unique(ciH)
def ev_target(net):
    pi, uA = cshares(logits_of(net, rR, XBt), rR, MULT[rR], ciR); t = np.zeros((len(CI), 4)); t[uA] = pi; return t, uA
def version_probs(tgt, uA):
    if tgt is None: return sm(ZL)[:, 0], None
    a, it, err = adjust(Z2, ciR, MULT[rR], tgt); hasA = (isoL >= 0) & np.isin(isoL, uA)
    off = np.where(hasA[:, None], a[np.clip(isoL, 0, None)], 0.0); return sm(ZL + off)[:, 0], a
tEV, uA = ev_target(net1)
say(f"held-out: {len(uH)} communes, {len(rH):,} bag buildings; test labels {mAll.sum()} (PS {yA.sum()}) in {len(set(comA))} communes")
# ---------------- GEM 1 km nearest cell ----------------
def ecef(lon, lat):
    lo, la = np.radians(lon), np.radians(lat); R = 6_371_000
    return np.c_[R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)]
G = pd.read_csv(common.data_path("gem_1km"), usecols=["LONGITUDE", "LATITUDE", "TAXONOMY", "BUILDINGS"])
mat = G.TAXONOMY.str.split("/").str[0]; G["ps"] = np.where(mat.isin(["MUR+ADO", "E+ETO"]) | mat.str.startswith("MUR+ST"), G.BUILDINGS, 0.0)
GP = G.groupby(["LONGITUDE", "LATITUDE"])[["BUILDINGS", "ps"]].sum().reset_index(); GP["share"] = GP.ps / GP.BUILDINGS
TP = cKDTree(ecef(GP.LONGITUDE.values, GP.LATITUDE.values))
def gem(lon, lat): d, i = TP.query(ecef(lon, lat)); return np.where(d <= 1500, GP.share.values[i], np.nan)
# ---------------- predictors on the 228 ----------------
PRED = {}
for name, (tgt, u_) in (("EVENT", (tEV, uA)), ("NATIONAL", (Tt.copy(), np.arange(len(CI)))), ("STAGE 2 ALONE", (None, None))):
    PRED[name] = version_probs(tgt, u_)[0][mAll]
rate = Lb.y[trL & ~isR].mean(); PRED["baseline: constant rate"] = np.full(mAll.sum(), rate)
cps = np.where(isoL >= 0, Tt[np.clip(isoL, 0, None), 0], np.nan)[mAll]; PRED["baseline: census commune PS"] = cps
gL = gem(Lb.lon.values[mAll], Lb.lat.values[mAll]); PRED["baseline: GEM 1 km cell"] = gL
say(f"missing: census share {np.isnan(cps).sum()} labels | GEM cell within 1,500 m missing {np.isnan(gL).sum()} labels")
okall = ~np.isnan(cps) & ~np.isnan(gL); say(f"common set with every predictor available: {okall.sum()} labels (PS {yA[okall].sum()})")
def metrics(p, yy):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return (roc_auc_score(yy, p) if 0 < yy.sum() < len(yy) and np.ptp(p) > 0 else np.nan, log_loss(yy, pc, labels=[0, 1]), np.mean((p - yy) ** 2), p.mean())
ucom = np.array(sorted(set(comA[okall]))); idx_by = {c: np.where(okall & (comA == c))[0] for c in ucom}
rng_b = np.random.default_rng(20261109); BOOT = [np.concatenate([idx_by[c] for c in rng_b.choice(ucom, len(ucom), replace=True)]) for _ in range(2000)]
nb_ok = sum(1 for b in BOOT if 0 < yA[b].sum() < len(b)); say(f"bootstrap: 2,000 commune resamples ({len(ucom)} communes); {nb_ok} with both classes (AUC uses those)")
def ci(vals):
    v = np.array(vals, float); v = v[~np.isnan(v)]
    return f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]" if len(v) else "[n/a]"
say("\n(2) predictors on the common set (95 % commune-cluster bootstrap):")
say("    predictor                      | AUC (CI)              | log loss (CI)          | Brier (CI)             | mean P (observed " + f"{yA[okall].mean():.3f})")
BM = {}
for k, p in PRED.items():
    pk = p[okall]; m0 = metrics(pk, yA[okall]); bs = [metrics(p[b], yA[b]) for b in BOOT]; BM[k] = bs
    say(f"    {k:30} | {m0[0]:.3f} {ci([b[0] for b in bs])} | {m0[1]:.4f} {ci([b[1] for b in bs])} | {m0[2]:.4f} {ci([b[2] for b in bs])} | {m0[3]:.3f}")
say("  paired differences vs census commune PS (model minus census; AUC > 0 = better ranking, log loss < 0 = better):")
for k in PRED:
    if k == "baseline: census commune PS": continue
    dA = [a[0] - c[0] for a, c in zip(BM[k], BM["baseline: census commune PS"])]; dL = [a[1] - c[1] for a, c in zip(BM[k], BM["baseline: census commune PS"])]
    m0 = metrics(PRED[k][okall], yA[okall]); mc = metrics(cps[okall], yA[okall])
    say(f"    {k:30} | dAUC {m0[0] - mc[0]:+.3f} {ci(dA)} | dlog loss {m0[1] - mc[1]:+.4f} {ci(dL)}")
# ---------------- (3) commune level ----------------
say("\n(3) commune level, held-out communes (bag buildings)")
ZH = logits_of(f2, rH, XBt); gH = gem(A.lon.values[rH], A.lat.values[rH]); cps_c = Tt[uH, 0]
gem_c = pd.Series(gH).groupby(ciH).mean().reindex(uH).values
say(f"    communes {len(uH)}; with any GEM cell {np.isfinite(gem_c).sum()}; bag buildings without a GEM cell {np.isnan(gH).mean():.3f}")
CS = {"census 2024 (dwellings)": cps_c, "GEM 1 km (buildings)": gem_c}
for name, (tgt, u_) in (("EVENT", (tEV, uA)), ("NATIONAL", (Tt.copy(), np.arange(len(CI)))), ("STAGE 2 ALONE", (None, None))):
    if tgt is None: zz = ZH
    else: a, _, _ = adjust(Z2, ciR, MULT[rR], tgt); zz = ZH + a[ciH]
    s, u = cshares(zz, np.arange(len(rH)), MULT[rH], ciH); assert (u == uH).all()
    CS[f"{name} (dwelling-weighted)"] = s[:, 0]; CS[f"{name} (buildings)"] = pd.Series(sm(zz)[:, 0]).groupby(ciH).mean().reindex(uH).values
keys = list(CS); say("    mean PS share: " + " | ".join(f"{k} {np.nanmean(CS[k]):.3f}" for k in keys))
for k1, k2 in [("census 2024 (dwellings)", f"{v} (dwelling-weighted)") for v in ("EVENT", "NATIONAL", "STAGE 2 ALONE")] + \
              [("GEM 1 km (buildings)", f"{v} (buildings)") for v in ("EVENT", "NATIONAL", "STAGE 2 ALONE")] + [("census 2024 (dwellings)", "GEM 1 km (buildings)")]:
    m = np.isfinite(CS[k1]) & np.isfinite(CS[k2])
    say(f"    {k1:26} vs {k2:30}: n {m.sum()} | Spearman {spearmanr(CS[k1][m], CS[k2][m])[0]:.3f} | mean |diff| {np.abs(CS[k1][m] - CS[k2][m]).mean():.3f}")
# ---------------- (4) stage-1 seed sensitivity ----------------
say("\n(4) stage-1 seed sensitivity (EVENT version; stage 2 unchanged)")
for k in range(5):
    if k == 0: netk = net1
    else: SEED = S0 + k; netk = train_net(trB, L2S1, f"stage 1 seed +{k}"); SEED = S0; tick(f"seed +{k} done")
    tk, uk = ev_target(netk); pk = version_probs(tk, uk)[0][mAll]; m0 = metrics(pk, yA)
    say(f"    seed {S0 + k}: commune KL vs census (held-out) {klv(tk[uH], Tt[uH]).mean():.4f} | AUC {m0[0]:.3f} | log loss {m0[1]:.4f} | mean P {m0[3]:.3f} (all 228)")
(Path(common.data_path("out")) / f"model_checks{SUF_}.txt").write_text(chr(10).join(OUT), encoding="utf-8"); tick("done")
