# zone_fit_earthen_region_tail.py - appended by zone_fit_earthen_region.py; runs inside the two_stage.py namespace.
from scipy.spatial import cKDTree
DRY = bool(os.environ.get("DRYRUN"))
if DRY: say("*** CODE TEST: FAKE earthen_region labels, few epochs / iterations — numbers meaningless ***")
org = Lb.origin.values; isR, is3, isQ, is4 = (org == "al_round1"), (org == "random_province"), (org == "round2"), (org == "earthen_region")
tsL = Lb.get("target_stratum", pd.Series([None] * len(Lb))).astype(object).values; isQT = isQ & (tsL == "TR_TOUCHED")
assert hoL[is3].all() and hoL[is4].all() and not hoL[isQ].any() and L2S1 == 1e-3
say(f"labels used: by origin {pd.Series(org).value_counts().to_dict()}; round2 PS {int(Lb.y[isQ].sum())} of {isQ.sum()} (touched {isQT.sum()}, PS {int(Lb.y[isQT].sum())}); "
    f"earthen_region usable {is4.sum()}")
V0 = trL & ~isR & ~isQ; VAR = {"V0": V0, "V1": V0 | (isQ & ~isQT), "V2": V0 | isQ}
for k, m in VAR.items():
    assert not (m & hoL).any(); say(f"  stage-2 label set {k}: {m.sum()} labels (PS {int(Lb.y[m].sum())})")
net1 = train_net(trB, L2S1, "stage 1 training fit"); tick("stage 1 done")
rR = np.where(resid)[0]; ciR = cidx_all[rR]; isoL = pd.Index(CI).get_indexer(Lb.iso.values)
pi, uA = cshares(logits_of(net1, rR, XBt), rR, MULT[rR], ciR); tEV = np.zeros((len(CI), 4)); tEV[uA] = pi
PV, MODELS = {}, {"stage1_state": {k: v.numpy() for k, v in net1.state_dict().items()}, "stage1_mu": net1.MU.numpy(), "stage1_sd": net1.SD.numpy(),
                  "cov_cols": cov_cols, "median": med, "classes": C, "held_out": HO}
for v, m in VAR.items():
    We, be, it_ = fit(trB, m, 0.3, 0.1); tick(f"stage 2 {v} done ({it_} iterations)"); MODELS[f"W2_{v}"], MODELS[f"b2_{v}"] = We.numpy(), be.numpy()
    f2 = lambda x: x @ We + be; Z2 = logits_of(f2, rR, XBt); ZL = logits_of(f2, np.arange(len(Lb)), XLt)
    for name, tgt, uu in (("EVENT", tEV, uA), ("NATIONAL", Tt.copy(), np.arange(len(CI)))):
        a, it, err = adjust(Z2, ciR, MULT[rR], tgt); hasA = (isoL >= 0) & np.isin(isoL, uu)
        PV[f"{v} {name}"] = sm(ZL + np.where(hasA[:, None], a[np.clip(isoL, 0, None)], 0.0))[:, 0]
        say(f"    {v} {name}: prior shift {it} iterations (max |diff| {err:.1e})")
    PV[f"{v} STAGE 2 ALONE"] = sm(ZL)[:, 0]
pickle.dump(MODELS, open(Path(common.data_path("out")) / f"zone_fit_models{SUF_}.pkl", "wb"))
# ---------------- helpers (as eval_final_tail.py) ----------------
def ecef(lon, lat):
    lo, la = np.radians(lon), np.radians(lat); R = 6_371_000
    return np.c_[R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)]
G = pd.read_csv(common.data_path("gem_1km"), usecols=["LONGITUDE", "LATITUDE", "TAXONOMY", "BUILDINGS"])
mat = G.TAXONOMY.str.split("/").str[0]; G["ps"] = np.where(mat.isin(["MUR+ADO", "E+ETO"]) | mat.str.startswith("MUR+ST"), G.BUILDINGS, 0.0)
GP = G.groupby(["LONGITUDE", "LATITUDE"])[["BUILDINGS", "ps"]].sum().reset_index(); GP["share"] = GP.ps / GP.BUILDINGS
TP = cKDTree(ecef(GP.LONGITUDE.values, GP.LATITUDE.values))
def gem(lon, lat):
    d, i = TP.query(ecef(lon, lat)); return np.where(d <= 1500, GP.share.values[i], np.nan)
def wauc(yy, p, w): return roc_auc_score(yy, p, sample_weight=w) if 0 < yy.sum() < len(yy) and np.ptp(p) > 0 else np.nan
def metrics(p, yy, w):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return (wauc(yy, p, w), log_loss(yy, pc, sample_weight=w, labels=[0, 1]), np.average((p - yy) ** 2, weights=w), np.average(p, weights=w), np.average(yy, weights=w))
def ci(vals):
    v = np.array(vals, float); v = v[~np.isnan(v)]
    return f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]" if len(v) else "[n/a]"
def bins(p, yy, w):
    out = []
    for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, 1.01)):
        m = (p >= lo) & (p < hi)
        out.append(f"      {lo:.2f}-{min(hi, 1):.2f}: n {m.sum():3d} | mean predicted {np.average(p[m], weights=w[m]) if m.any() else np.nan:.3f} | "
                   f"observed PS {np.average(yy[m], weights=w[m]) if m.any() else np.nan:.3f} ({int(yy[m].sum()) if m.any() else 0})")
    return chr(10).join(out)
PAIRS = [("V1 EVENT", "V0 EVENT"), ("V2 NATIONAL", "V1 NATIONAL")]
def report(title, PRED, yy, com, w, seed, calib=False, base_key="baseline: census commune PS"):
    ok = np.all([~np.isnan(p) for p in PRED.values()], 0); say(f"\n=== {title}: n {len(yy)} (PS {yy.sum()}); every predictor available {ok.sum()} (PS {yy[ok].sum()}) ===")
    if yy[ok].sum() < 5: say("  *** fewer than 5 earthen / stone labels: AUC UNSTABLE ***")
    uc = np.array(sorted(set(com[ok]))); ib = {c: np.where(ok & (com == c))[0] for c in uc}; rng_b = np.random.default_rng(seed)
    BOOT = [np.concatenate([ib[c] for c in rng_b.choice(uc, len(uc), replace=True)]) for _ in range(2000)]
    say(f"  bootstrap 2,000 commune resamples ({len(uc)} communes), seed {seed}; with both classes {sum(0 < yy[b].sum() < len(b) for b in BOOT)}")
    say(f"  predictor                      | AUC (CI)              | log loss (CI)          | Brier (CI)             | mean P vs observed")
    BM = {}; M0 = {}
    for k, p in PRED.items():
        M0[k] = metrics(p[ok], yy[ok], w[ok]); BM[k] = [metrics(p[b], yy[b], w[b]) for b in BOOT]
        say(f"  {k:30} | {M0[k][0]:.3f} {ci([b[0] for b in BM[k]])} | {M0[k][1]:.4f} {ci([b[1] for b in BM[k]])} | {M0[k][2]:.4f} {ci([b[2] for b in BM[k]])} | {M0[k][3]:.3f} vs {M0[k][4]:.3f}")
    for a_, b_ in [(k, base_key) for k in PRED if k != base_key] + PAIRS:
        say(f"  paired {a_:30} vs {b_:28} | dAUC {M0[a_][0] - M0[b_][0]:+.3f} {ci([x[0] - z[0] for x, z in zip(BM[a_], BM[b_])])} | "
            f"dlog loss {M0[a_][1] - M0[b_][1]:+.4f} {ci([x[1] - z[1] for x, z in zip(BM[a_], BM[b_])])}")
    if calib:
        for k in [k for k in PRED if not k.startswith("baseline")]: say(f"  calibration {k}:" + chr(10) + bins(PRED[k][ok], yy[ok], w[ok]))
# ---------------- EARTHEN-REGION TEST ----------------
X4 = Lb[is4]; L4all = pd.read_csv(Path(common.data_path("frozen_earthen_region")), dtype={"id": str})
say(f"\nEARTHEN-REGION TEST: labelled {len(L4all)} -> usable {is4.sum()} (sure wall answer, no BAD flag)" + ("" if DRY else
    f"; wall answers {L4all.wall.fillna('(none)').value_counts().to_dict()}; BAD flags {L4all['flags'].fillna('').str.contains(BAD, regex=True).sum()}"))
y = Lb.y.values.astype(int); rate = Lb.y[V0].mean(); zone = pd.Series(tsL[is4]).str.split("|").str[0].values
say("  usable by zone: " + str(pd.DataFrame({"z": zone, "y": y[is4]}).groupby("z").y.agg(["size", "sum"]).to_dict("index")))
def preds(mask):
    P_ = {k: v[mask] for k, v in PV.items()}; P_["baseline: constant rate"] = np.full(mask.sum(), rate)
    P_["baseline: census commune PS"] = np.where(isoL >= 0, Tt[np.clip(isoL, 0, None), 0], np.nan)[mask]
    P_["baseline: GEM 1 km cell"] = gem(Lb.lon.values[mask], Lb.lat.values[mask]); return P_
w4 = X4.weight.values.astype(float); c4 = X4.iso.values; y4 = y[is4]; P4 = preds(is4)
report("earthen_region POOLED, WEIGHTED (primary)", P4, y4, c4, w4, 20261116, calib=True)
for z in ("DESERT_T", "MOUNTAIN_T", "PLAIN_T"):
    m = zone == z; report(f"earthen_region {z}, WEIGHTED", {k: v[m] for k, v in P4.items()}, y4[m], c4[m], w4[m], 20261116)
report("earthen_region POOLED, UNWEIGHTED (secondary)", P4, y4, c4, np.ones(len(y4)), 20261116)
O = X4[["task_id", "source", "id", "iso", "target_stratum", "weight", "y"]].copy()
for k, v in P4.items(): O[k] = v
O.to_csv(Path(common.data_path("out")) / f"zone_fit_earthen_region_predictions{SUF_}.csv", index=False)
(Path(common.data_path("out")) / f"zone_fit_earthen_region{SUF_}.txt").write_text(chr(10).join(OUT), encoding="utf-8"); tick("done")
