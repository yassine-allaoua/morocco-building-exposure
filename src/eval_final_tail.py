# eval_final_tail.py - appended by eval_final.py; runs inside the two_stage.py namespace.
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
isR = (Lb.origin.values == "al_round1"); is3 = (Lb.origin.values == "random_province"); setR = Lb.get("set", pd.Series([None] * len(Lb))).values
isRR = isR & (setR == "al_round1_random_test"); assert hoL[isRR].all() and hoL[is3].all()
net1 = train_net(trB, L2S1, "stage 1 training fit"); tick("stage 1 done")
We, be, it_ = fit(trB, trL & ~isR, 0.3, 0.1); tick(f"stage 2 done ({it_} iterations)")   # trL excludes every held-out label (random_province included)
f2 = lambda x: x @ We + be
rR = np.where(resid)[0]; ciR = cidx_all[rR]
Z2 = logits_of(f2, rR, XBt); ZL = logits_of(f2, np.arange(len(Lb)), XLt); y = Lb.y.values.astype(int)
isoL = pd.Index(CI).get_indexer(Lb.iso.values)
pi, uA = cshares(logits_of(net1, rR, XBt), rR, MULT[rR], ciR); tEV = np.zeros((len(CI), 4)); tEV[uA] = pi
def version_probs(tgt, uu):
    if tgt is None: return sm(ZL)[:, 0]
    a, it, err = adjust(Z2, ciR, MULT[rR], tgt); hasA = (isoL >= 0) & np.isin(isoL, uu)
    return sm(ZL + np.where(hasA[:, None], a[np.clip(isoL, 0, None)], 0.0))[:, 0]
PV = {"EVENT": version_probs(tEV, uA), "NATIONAL": version_probs(Tt.copy(), np.arange(len(CI))), "STAGE 2 ALONE": version_probs(None, None)}
# ---------------- GATE K: the development-split numbers on the 228 ----------------
m228 = hoL & ~is3
from sklearn.metrics import roc_auc_score as _auc
g = {k: (round(_auc(y[m228], p[m228]), 3), round(log_loss(y[m228], np.clip(p[m228], 1e-9, 1 - 1e-9), labels=[0, 1]), 4)) for k, p in PV.items()}
say(f"GATE K on the 228 (n {m228.sum()}, PS {y[m228].sum()}): {g}")
assert g == {"EVENT": (0.799, 0.5522), "NATIONAL": (0.778, 0.5741), "STAGE 2 ALONE": (0.856, 0.4195)}, g
# ---------------- shared helpers ----------------
def ecef(lon, lat):
    lo, la = np.radians(lon), np.radians(lat); R = 6_371_000
    return np.c_[R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)]
G = pd.read_csv(common.data_path("gem_1km"), usecols=["LONGITUDE", "LATITUDE", "TAXONOMY", "BUILDINGS"])
mat = G.TAXONOMY.str.split("/").str[0]; G["ps"] = np.where(mat.isin(["MUR+ADO", "E+ETO"]) | mat.str.startswith("MUR+ST"), G.BUILDINGS, 0.0)
GP = G.groupby(["LONGITUDE", "LATITUDE"])[["BUILDINGS", "ps"]].sum().reset_index(); GP["share"] = GP.ps / GP.BUILDINGS
TP = cKDTree(ecef(GP.LONGITUDE.values, GP.LATITUDE.values))
def gem(lon, lat): d, i = TP.query(ecef(lon, lat)); return np.where(d <= 1500, GP.share.values[i], np.nan)
def wauc(yy, p, w):
    return roc_auc_score(yy, p, sample_weight=w) if 0 < yy.sum() < len(yy) and np.ptp(p) > 0 else np.nan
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
def report(title, PRED, yy, com, w, seed, base_key="baseline: census commune PS"):
    ok = np.all([~np.isnan(p) for p in PRED.values()], 0); say(f"\n=== {title}: n {len(yy)} (PS {yy.sum()}); every predictor available {ok.sum()} (PS {yy[ok].sum()}) ===")
    uc = np.array(sorted(set(com[ok]))); ib = {c: np.where(ok & (com == c))[0] for c in uc}; rng_b = np.random.default_rng(seed)
    BOOT = [np.concatenate([ib[c] for c in rng_b.choice(uc, len(uc), replace=True)]) for _ in range(2000)]
    say(f"  bootstrap 2,000 commune resamples ({len(uc)} communes), seed {seed}; with both classes {sum(0 < yy[b].sum() < len(b) for b in BOOT)}")
    say(f"  predictor                      | AUC (CI)              | log loss (CI)          | Brier (CI)             | mean P vs observed")
    BM = {}; M0 = {}
    for k, p in PRED.items():
        M0[k] = metrics(p[ok], yy[ok], w[ok]); BM[k] = [metrics(p[b], yy[b], w[b]) for b in BOOT]
        say(f"  {k:30} | {M0[k][0]:.3f} {ci([b[0] for b in BM[k]])} | {M0[k][1]:.4f} {ci([b[1] for b in BM[k]])} | {M0[k][2]:.4f} {ci([b[2] for b in BM[k]])} | {M0[k][3]:.3f} vs {M0[k][4]:.3f}")
    say(f"  paired vs {base_key} (AUC > 0 better ranking; log loss < 0 better):")
    for k in PRED:
        if k == base_key: continue
        say(f"  {k:30} | dAUC {M0[k][0] - M0[base_key][0]:+.3f} {ci([a[0] - c[0] for a, c in zip(BM[k], BM[base_key])])} | "
            f"dlog loss {M0[k][1] - M0[base_key][1]:+.4f} {ci([a[1] - c[1] for a, c in zip(BM[k], BM[base_key])])}")
    for k in [k for k in PRED if not k.startswith("baseline")]: say(f"  calibration {k}:" + chr(10) + bins(PRED[k][ok], yy[ok], w[ok]))
# ---------------- (A) random_province ----------------
X3 = Lb[is3]; L3all = pd.read_csv(os.environ.get("RANDOM_PROVINCE_SNAPSHOT", str(Path(common.data_path("frozen_random_province")))), dtype={"id": str})
say(f"\n(A) RANDOM-PROVINCE TEST: labelled {len(L3all)} -> usable {is3.sum()} (flags NOT_A_BUILDING / FOOTPRINT_WRONG {L3all['flags'].fillna('').str.contains(BAD, regex=True).sum()}; "
    f"wall answers {L3all.wall.fillna('(none)').value_counts().to_dict()})")
say("  usable by design stratum: " + str(X3.groupby("target_stratum").y.agg(["size", "sum"]).to_dict("index")))
rate = Lb.y[trL & ~isR].mean(); y3 = y[is3]; w3 = X3.weight.values.astype(float); c3 = X3.iso.values
def preds(mask):
    P_ = {k: v[mask] for k, v in PV.items()}; P_["baseline: constant rate"] = np.full(mask.sum(), rate)
    P_["baseline: census commune PS"] = np.where(isoL >= 0, Tt[np.clip(isoL, 0, None), 0], np.nan)[mask]
    P_["baseline: GEM 1 km cell"] = gem(Lb.lon.values[mask], Lb.lat.values[mask]); return P_
report("random_province WEIGHTED (primary)", preds(is3), y3, c3, w3, 20261112)
report("random_province UNWEIGHTED", preds(is3), y3, c3, np.ones(len(y3)), 20261112)
mP = hoL; report("random_province + the 228, pooled UNWEIGHTED", preds(mP), y[mP], Lb.iso.values[mP], np.ones(mP.sum()), 20261112)
for s_ in ("LOW", "MID", "HIGH"):
    ms = is3 & (Lb.get("target_stratum", pd.Series([None] * len(Lb))).values == s_)
    if ms.sum() and 0 < y[ms].sum() < ms.sum(): say(f"  stratum {s_}: n {ms.sum()} PS {y[ms].sum()} | " + " | ".join(f"{k} AUC {roc_auc_score(y[ms], v[ms]):.3f}" for k, v in PV.items()))
    elif ms.sum(): say(f"  stratum {s_}: n {ms.sum()} PS {y[ms].sum()} (AUC undefined) | mean P " + " | ".join(f"{k} {v[ms].mean():.3f}" for k, v in PV.items()))
del XBt, XLt
# ---------------- (B) batch 4, disclosed second use ----------------
say("\n(B) BATCH 4, DISCLOSED SECOND USE (first use on the earlier roof model); ROOF label EARTH_ROOF = 1 / CONCRETE_ROOF = 0")
EA = pd.read_parquet(Path(common.data_path("event_attributes"))); EA["id"] = EA.id.astype(str); EA = EA.drop_duplicates(["source", "id"]).reset_index(drop=True)
S4 = pd.read_csv(Path(common.data_path("batch4_points")))[["id", "lat", "lon", "commune_iso"]]
kc = np.cos(np.radians(31)); d, j = cKDTree(np.c_[EA.lon * kc, EA.lat]).query(np.c_[S4.lon * kc, S4.lat]); S4["d_m"] = d * 111_000; S4["ea"] = j
S4["matched"] = S4.d_m <= 20; say(f"  batch-4 points {len(S4)}; matched to an event footprint within 20 m {S4.matched.sum()} (median distance {S4.d_m.median():.2f} m)")
eps = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(Path(common.data_path("event_features_dir")) / "part_*.npz")))]
ek = np.concatenate([np.char.add(np.char.add(p["source"].astype(str), "|"), p["id"].astype(str)) for p in eps])
ei = pd.Series(np.arange(len(ek)), index=ek); ei = ei[~ei.index.duplicated()]; pe = ei.reindex(EA.source + "|" + EA.id).values
assert np.isfinite(pe).all(); pe = pe.astype(int); EF = stack(eps); del eps
PvE = vis_probs(EA, lambda c0, c1: EF[pe[c0:c1]]); medE = in_medina(EA); stE, p3E, flagE, wE = v32_storeys(EA, PvE, medE)
MULTE = np.ones((len(EA), 4)); MULTE[:, 2] = np.maximum(1.0, stE * EA.area_m2.values / 80.0); resE = EA.obat_use.values != 2
ciE = pd.Categorical(EA.iso).codes; CIE = pd.Categorical(EA.iso).categories; rE = np.where(resE)[0]
MA = pickle.load(open(Path(common.data_path("two_stage_model")), "rb")); st = MA["stage1_state"]; assert MA["cov_cols"] == cov_cols
def zone_logits(which):
    med_ = MA["median"] if which == "ADOPTED" else med; XcE = rfeat(EA)[cov_cols].fillna(med_).values; Z1, Z2_ = np.zeros((len(EA), 4)), np.zeros((len(EA), 4))
    for c0 in range(0, len(EA), 20000):
        x = np.hstack([XcE[c0:c0 + 20000], EF[pe[c0:c0 + 20000]].astype(np.float64)])
        if which == "ADOPTED":
            h = np.maximum(((x - MA["stage1_mu"]) / MA["stage1_sd"]) @ st["l1.weight"].T + st["l1.bias"], 0); Z1[c0:c0 + 20000] = h @ st["l2.weight"].T + st["l2.bias"]
            Z2_[c0:c0 + 20000] = x @ MA["W2"] + MA["b2"]
        else:
            with torch.no_grad(): xt = torch.from_numpy(x); Z1[c0:c0 + 20000] = net1(xt).numpy(); Z2_[c0:c0 + 20000] = (xt @ We + be).numpy()
    return Z1, Z2_
if os.environ.get("DRYRUN"): L4 = S4[["id"]].assign(roof_class=np.random.default_rng(1).choice(["EARTH_ROOF", "CONCRETE_ROOF", "MIXED_ROOF"], len(S4)))   # code test only, FAKE labels
else: L4 = pd.read_csv(Path(common.data_path("labels_batch4")))[["id", "roof_class"]]
S4 = S4.merge(L4, on="id", how="left")
say(f"  labels: {S4.roof_class.value_counts(dropna=False).to_dict()}")
B4 = S4[S4.matched & S4.roof_class.isin(["EARTH_ROOF", "CONCRETE_ROOF"])].copy(); B4["y"] = (B4.roof_class == "EARTH_ROOF").astype(int); jj = B4.ea.values
TE = T.reindex(CIE)[C].values; assert np.isfinite(TE).all()
cens4 = TE[ciE[jj], 0]; gem4 = gem(EA.lon.values[jj], EA.lat.values[jj])
for which in ("ADOPTED", "FRESH-SPLIT"):
    Z1E, Z2E = zone_logits(which); piE, uE = cshares(Z1E[rE], rE, MULTE[rE], ciE[rE]); tE = np.zeros((len(CIE), 4)); tE[uE] = piE
    PB = {}
    for name, tg in (("EVENT", tE), ("NATIONAL", TE), ("STAGE 2 ALONE", None)):
        if tg is None: PB[name] = sm(Z2E[jj])[:, 0]; continue
        aE, itE, errE = adjust(Z2E[rE], ciE[rE], MULTE[rE], tg); PB[name] = sm(Z2E[jj] + aE[ciE[jj]])[:, 0]
    if which == "ADOPTED":
        R0 = pd.read_parquet(Path(common.data_path("event_pred_two_stage"))); R0["id"] = R0.id.astype(str)
        q0 = EA.iloc[jj][["source", "id"]].merge(R0[["source", "id", "qPS"]].drop_duplicates(["source", "id"]), on=["source", "id"], how="left").qPS.values
        gd = np.nanmax(np.abs(q0 - PB["EVENT"])); say(f"  CHECK adopted EVENT vs the two-stage event predictions: max |diff| {gd:.2e}"); assert gd < 1e-6
    PB["baseline: constant rate"] = np.full(len(B4), rate); PB["baseline: census commune PS"] = cens4; PB["baseline: GEM 1 km cell"] = gem4
    report(f"batch 4 with the {which} model (unweighted; simple random sample of the zone)", PB, B4.y.values, B4.commune_iso.values, np.ones(len(B4)), 20261112)
(Path(common.data_path("out")) / f"eval_final{SUF_}.txt").write_text(chr(10).join(OUT), encoding="utf-8"); tick("done")
