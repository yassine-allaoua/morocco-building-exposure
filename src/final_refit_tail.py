# final_refit_tail.py - appended by final_refit.py; runs inside the two_stage.py namespace.
B0 = pd.read_parquet(Path(common.data_path("strata")), columns=["source", "id", "iso"]); B0["id"] = B0.id.astype(str)
E0 = pd.read_parquet(Path(common.data_path("event_keys")), columns=["source", "id"]); E0["id"] = E0.id.astype(str)
touched = set(B0.merge(E0, on=["source", "id"]).iso); del B0, E0
assert not hoB.any() and not hoL.any() and L2S1 == 1e-3
inT = Lb.iso.isin(touched).values; LEV, LNA = ~inT, np.ones(len(Lb), bool)
say(f"labels by origin {Lb.origin.value_counts().to_dict()}")
say(f"EVENT-version labels {LEV.sum()} (PS {int(Lb.y[LEV].sum())}); dropped in touched communes {inT.sum()} (PS {int(Lb.y[inT].sum())}) by origin {Lb.origin[inT].value_counts().to_dict()}")
say(f"NATIONAL-version labels {LNA.sum()} (PS {int(Lb.y[LNA].sum())})")
assert not Lb.iso[LEV].isin(touched).any()
net1F = train_net(trB, L2S1, "stage 1 final"); tick("stage 1 done")
WeE, beE, itE2 = fit(trB, LEV, 0.3, 0.1); tick(f"stage 2 EVENT done ({itE2} iterations)")
WeN, beN, itN2 = fit(trB, LNA, 0.3, 0.1); tick(f"stage 2 NATIONAL done ({itN2} iterations)")
pickle.dump({"stage1_state": {k: v.numpy() for k, v in net1F.state_dict().items()}, "stage1_mu": net1F.MU.numpy(), "stage1_sd": net1F.SD.numpy(), "stage1_L2": L2S1,
             "W2_event": WeE.numpy(), "b2_event": beE.numpy(), "W2_national": WeN.numpy(), "b2_national": beN.numpy(),
             "cov_cols": cov_cols, "median": med, "classes": C, "held_out": HO, "n_labels_event": int(LEV.sum()), "n_labels_national": int(LNA.sum())},
            open(Path(common.data_path("out")) / f"final_model{SUF_}.pkl", "wb"))
# ---------------- NATIONAL version on the national sample ----------------
rR = np.where(resid)[0]; ciR = cidx_all[rR]
fN = lambda x: x @ WeN + beN; ZN = logits_of(fN, np.arange(len(A)), XBt)
aN, itA, errA = adjust(ZN[rR], ciR, MULT[rR], Tt.copy()); assert errA < 1e-9, errA
PN = sm(ZN + aN[cidx_all]); say(f"\nNATIONAL version on the national sample: {len(A):,} buildings, prior shift {itA} iterations (max |diff| {errA:.1e})")
sN, uN = cshares(ZN[rR] + aN[ciR], rR, MULT[rR], ciR)
say("  mean commune share (dwelling-weighted) vs census: " + " | ".join(f"{c} {sN[:, j].mean():.3f} vs {Tt[uN][:, j].mean():.3f}" for j, c in enumerate(C)))
say("  mean building probability (residential): " + " | ".join(f"{c} {PN[rR, j].mean():.3f}" for j, c in enumerate(C)))
A[["source", "id", "iso"]].assign(qPS=PN[:, 0], qCH=PN[:, 1], qAV=PN[:, 2], qMK=PN[:, 3], storeys_mean=stB, p_3plus=p3B, obat_use=A.obat_use.values).to_parquet(
    Path(common.data_path("out")) / f"national_pred_final{SUF_}.parquet", index=False)
del XB, XBt
# ---------------- EVENT version on the touched zone (pre-event imagery) ----------------
LOCK = Path(common.data_path("out")) / "event_step.lock"
while True:
    try: fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd); break
    except FileExistsError: time.sleep(30)
EA = pd.read_parquet(Path(common.data_path("event_attributes"))); EA["id"] = EA.id.astype(str); EA = EA.drop_duplicates(["source", "id"]).reset_index(drop=True)
eps = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(Path(common.data_path("event_features_dir")) / "part_*.npz")))]
ek = np.concatenate([np.char.add(np.char.add(p["source"].astype(str), "|"), p["id"].astype(str)) for p in eps])
ei = pd.Series(np.arange(len(ek)), index=ek); ei = ei[~ei.index.duplicated()]; pe = ei.reindex(EA.source + "|" + EA.id).values
assert np.isfinite(pe).all(); pe = pe.astype(int); EF = stack(eps); del eps
XcE = rfeat(EA)[cov_cols].fillna(med).values; Z1E = np.zeros((len(EA), 4)); Z2E = np.zeros((len(EA), 4))
for c0 in range(0, len(EA), 20000):
    x = torch.from_numpy(np.hstack([XcE[c0:c0 + 20000], EF[pe[c0:c0 + 20000]].astype(np.float64)]))
    with torch.no_grad(): Z1E[c0:c0 + 20000] = net1F(x).numpy(); Z2E[c0:c0 + 20000] = (x @ WeE + beE).numpy()
PvE = vis_probs(EA, lambda c0, c1: EF[pe[c0:c1]]); medE = in_medina(EA); del EF, XcE; os.remove(LOCK)
stE, p3E, flagE, wE = v32_storeys(EA, PvE, medE)
MULTE = np.ones((len(EA), 4)); MULTE[:, 2] = np.maximum(1.0, stE * EA.area_m2.values / 80.0); resE = EA.obat_use.values != 2
ciE = pd.Categorical(EA.iso).codes; rE = np.where(resE)[0]
piE, uE = cshares(Z1E[rE], rE, MULTE[rE], ciE[rE]); tE = np.zeros((ciE.max() + 1, 4)); tE[uE] = piE
aE, itE, errE = adjust(Z2E[rE], ciE[rE], MULTE[rE], tE); assert errE < 1e-9, errE; P = sm(Z2E + aE[ciE])
say(f"\nEVENT version, touched zone: {len(EA):,} buildings in {len(uE)} communes; prior shift {itE} iterations (max |diff| {errE:.1e}); GBA fallback {flagE.mean():.3f}")
R = EA[["source", "id", "iso"]].assign(qPS=P[:, 0], qCH=P[:, 1], qAV=P[:, 2], qMK=P[:, 3], storeys_mean=stE, p_3plus=p3E, obat_use=EA.obat_use.values)
R.to_parquet(Path(common.data_path("out")) / f"event_pred_final{SUF_}.parquet", index=False)
R1 = EA[["source", "id"]].merge(pd.read_parquet(Path(common.data_path("event_pred_two_stage"))).drop_duplicates(["source", "id"]), on=["source", "id"], how="left"); assert R1.qPS.notna().all()
scls = lambda q: {"S1/S2 (PS)": q[:, 0].sum(), "S4 (CH, 1-2 storeys)": (q[:, 1] * (1 - p3E)).sum(), "S5 (CH 3+ storeys, AV)": (q[:, 1] * p3E + q[:, 2]).sum(), "MK (no S class)": q[:, 3].sum()}
SF, S1v = scls(P), scls(R1[["qPS", "qCH", "qAV", "qMK"]].values)
for k in SF: say(f"    {k:24} expected buildings FINAL event {SF[k]:12,.0f} ({SF[k] / len(EA):.3f}) | two-stage model {S1v[k]:12,.0f} ({S1v[k] / len(EA):.3f})")
say(f"    building-level qPS final vs two-stage model: r {np.corrcoef(P[:, 0], R1.qPS.values)[0, 1]:.3f}, mean |diff| {np.abs(P[:, 0] - R1.qPS.values).mean():.3f}")
prov = R.assign(p=R.iso.str[:9]).groupby("p")[["qPS", "qCH", "qAV", "qMK"]].mean().join(R1.assign(p=EA.iso.str[:9]).groupby("p")[["qPS"]].mean().rename(columns={"qPS": "two_stage_qPS"}))
say("touched zone mean class probabilities per province (>= 5,000 buildings), FINAL event (+ two-stage model qPS):" + chr(10) + prov[R.iso.str[:9].value_counts().reindex(prov.index) >= 5000].round(3).to_string())
(Path(common.data_path("out")) / f"final_refit{SUF_}.txt").write_text(chr(10).join(OUT), encoding="utf-8"); tick("done")
