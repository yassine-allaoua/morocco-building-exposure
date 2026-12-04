"""two_stage.py - two-stage building-type model. Stage 1 = network (covariates + 1,536 image features -> 64 -> 4) trained
on the census loss only -> commune dwelling shares, L2 by 5-fold inner cross-validation on commune KL. Stage 2 = the linear label +
census model of model_train.py (lambda 0.3, L2 0.1) -> building probabilities. Combination = per-commune class logit offsets (prior
shift) so that the dwelling-weighted stage-2 share equals the stage-1 share. Setup = model_train.py with the held-out province split of
seed 20261105. Usage: python -I -X utf8 two_stage.py [suffix]   (data json named by EXPOSURE_DATA; outputs in its 'out')"""
import os, sys, time
from pathlib import Path
os.chdir(Path(__file__).parent); SUF_ = sys.argv[1] if len(sys.argv) > 1 else ""; sys.argv = ["model_train.py", "_twostage"]
src = open("model_train.py", encoding="utf-8").read()
exec(src[:src.index("# ---------------- held-out provinces")])                      # v1 header, bags, labels
OUT.clear(); T0 = time.perf_counter()
def tick(s): print(f"[{(time.perf_counter() - T0) / 3600:5.2f} h] {s}", flush=True)
SEED = 20261105; L2N = [1e-4, 1e-3, 1e-2]; EPOCHS = int(os.environ.get("MLP_EPOCHS", "200")); H, BATCH, LR = 64, 64, 1e-3
# ---------------- held-out provinces: the v2 split ----------------
B0 = pd.read_parquet(Path(common.data_path("strata")), columns=["source", "id", "iso"]); B0["id"] = B0.id.astype(str)
E0 = pd.read_parquet(Path(common.data_path("event_keys")), columns=["source", "id"]); E0["id"] = E0.id.astype(str)
tz_prov = set(B0.merge(E0, on=["source", "id"]).iso.str[:9]); del B0
elig = sorted(set(A.prov) - tz_prov); rng = np.random.default_rng(SEED); HO = []
for r in sorted({p[:5] for p in elig}):
    ps = [p for p in elig if p[:5] == r]; k = max(1, int(np.floor(0.2 * len(ps) + 0.5))); HO += sorted(rng.choice(ps, k, replace=False).tolist())
assert HO == pickle.load(open(Path(common.data_path("heldout_split_model")), "rb"))["held_out"]
hoB, hoL = A.prov.isin(HO).values, Lb.prov.isin(HO).values
say(f"two-stage model; v1 rules; held-out = v2 split (seed {SEED}) {len(HO)} provinces: {hoB.sum():,} bag buildings in {A.iso[hoB].nunique()} communes; labels {hoL.sum()} (PS {int(Lb.y[hoL].sum())})")
exec(src[src.index("# ---------------- design matrices"):src.index("# ---------------- inner CV")])   # v1 design matrices and functions
trB, trL = ~hoB, ~hoL
grp = np.concatenate([A.prov.values[trB], Lb.prov.values[trL]]); upr = sorted(set(grp)); perm = dict(zip(upr, rng.permutation(len(upr))))
fold = np.empty(len(grp), int)
for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(grp)), groups=[perm[g] for g in grp])): fold[te] = k
fB = np.full(len(A), -1); fB[trB] = fold[:trB.sum()]; fL = np.full(len(Lb), -1); fL[trL] = fold[trB.sum():]
NOL = np.zeros(len(Lb), bool); MULTt = torch.from_numpy(MULT)
# ---------------- helpers ----------------
def sm(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def logits_of(fn, rows, X):
    out = np.empty((len(rows), 4))
    with torch.no_grad():
        for c0 in range(0, len(rows), 20000): out[c0:c0 + 20000] = fn(X[torch.from_numpy(rows[c0:c0 + 20000])]).numpy()
    return out
def cshares(Z, rows, mult, ci):   # dwelling-weighted commune shares from logits of rows; ci = commune codes of rows
    q = sm(Z) * mult; u = np.unique(ci); num = np.stack([np.bincount(ci, weights=q[:, j], minlength=ci.max() + 1) for j in range(4)], 1)[u]
    return num / num.sum(1, keepdims=True), u
def klv(s, t): return (t * (np.log(np.clip(t, 1e-300, None)) - np.log(np.clip(s, 1e-12, None)))).sum(1)
class Net(torch.nn.Module):
    def __init__(s_, mu, sd):
        super().__init__(); s_.l1 = torch.nn.Linear(NF, H, dtype=torch.float64); s_.l2 = torch.nn.Linear(H, 4, dtype=torch.float64)
        s_.MU, s_.SD = torch.from_numpy(mu), torch.from_numpy(sd)
    def forward(s_, x): return s_.l2(torch.relu(s_.l1((x - s_.MU) / s_.SD)))
def train_net(mb, l2, tag):
    mb = mb & resid; mu, sd = stats(mb, NOL); torch.manual_seed(SEED); net = Net(mu, sd); rng_ = np.random.default_rng(SEED)
    rows_f = np.where(mb)[0]; cf = cidx_all[rows_f]; o = np.argsort(cf, kind="stable"); rows_f, cf = rows_f[o], cf[o]
    gu, st = np.unique(cf, return_index=True); G = [rows_f[a:b] for a, b in zip(st, list(st[1:]) + [len(rows_f)])]
    opt = torch.optim.Adam(net.parameters(), lr=LR); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * int(np.ceil(len(G) / BATCH)))
    for ep in range(EPOCHS):
        order = rng_.permutation(len(G))
        for s0 in range(0, len(G), BATCH):
            idx = order[s0:s0 + BATCH]; rows = np.concatenate([G[i] for i in idx]); loc = torch.from_numpy(np.repeat(np.arange(len(idx)), [len(G[i]) for i in idx]))
            r_ = torch.from_numpy(rows); q = torch.softmax(net(XBt[r_]), 1) * MULTt[r_]
            num = torch.zeros(len(idx), 4, dtype=torch.float64).index_add_(0, loc, q); s = num / num.sum(1, keepdim=True); t = torch.from_numpy(Tt[gu[idx]])
            loss = (t * (torch.log(t.clamp_min(1e-300)) - torch.log(s.clamp_min(1e-12)))).sum(1).mean() + l2 * ((net.l1.weight ** 2).sum() + (net.l2.weight ** 2).sum())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if (ep + 1) % 50 == 0: tick(f"{tag} epoch {ep + 1}")
    net.eval(); return net
def adjust(Z2, ci, mult, target):   # prior shift: per-commune class offsets a so that dwelling-weighted shares of softmax(Z2 + a) equal target
    a = np.zeros((len(target), 4)); u = np.unique(ci)
    for it in range(1, 1001):
        s, _ = cshares(Z2 + a[ci], np.arange(len(ci)), mult, ci); err = np.abs(s - target[u]).max()
        if err < 1e-10: break
        a[u] += np.log(np.clip(target[u], 1e-300, None) / np.clip(s, 1e-300, None)); a[u] -= a[u, :1]
    return a, it, err
def ece(p, y):
    e = 0.0
    for b_ in range(10):
        m = (p > b_ / 10) & (p <= (b_ + 1) / 10) if b_ else (p <= 0.1)
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e
def within(p, y, com):
    num = den = 0.0
    for cm in np.unique(com):
        m = com == cm; pp, nn = p[m & (y == 1)], p[m & (y == 0)]
        if len(pp) and len(nn): num += ((pp[:, None] > nn[None]).sum() + 0.5 * (pp[:, None] == nn[None]).sum()); den += len(pp) * len(nn)
    return num / den if den else np.nan, int(den)
def label_report(name, p, LH, base):
    y = LH.y.values.astype(int); r = ~LH.urban.astype(bool).values; wp, npair = within(p, y, LH.iso.values); pc = np.clip(p, 1e-9, 1 - 1e-9)
    say(f"    {name:34} AUC all {roc_auc_score(y, p):.3f} | rural ({r.sum()}) {roc_auc_score(y[r], p[r]):.3f} | within-commune {wp:.3f} ({npair} pairs)"
        f" | log loss {log_loss(y, pc, labels=[0, 1]):.4f} (rate baseline {base:.4f}) | ECE {ece(p, y):.3f} | mean P {p.mean():.3f} vs observed {y.mean():.3f}")
slope = lambda c, p: np.polyfit(c, p, 1)[0]
# ---------------- stage 1: inner CV over L2 ----------------
say("\nSTAGE 1 inner grouped CV (5 folds by province, training provinces); criterion = pooled out-of-fold commune KL")
GRID = {}
def up3(v): return round(v * (3 if round(v / 10 ** np.floor(np.log10(v)), 6) == 1 else 10 / 3), 12)
def down3(v): return round(v / (10 / 3 if round(v / 10 ** np.floor(np.log10(v)), 6) == 1 else 3), 12)
for ext in range(5):
    for l2 in L2N:
        if l2 in GRID: continue
        K_ = []; S_ = []; C_ = []
        for k in range(5):
            net = train_net(trB & (fB != k), l2, f"stage 1 L2 {l2:g} fold {k}"); rows = np.where((fB == k) & resid)[0]
            s, u = cshares(logits_of(net, rows, XBt), rows, MULT[rows], cidx_all[rows]); K_.append(klv(s, Tt[u])); S_.append(s); C_.append(Tt[u])
        K_, S_, C_ = np.concatenate(K_), np.vstack(S_), np.vstack(C_); GRID[l2] = K_.mean()
        say(f"  L2 {l2:<7g} out-of-fold commune KL {K_.mean():.4f} ({len(K_)} communes) | PS slope {slope(C_[:, 0], S_[:, 0]):.3f} r {np.corrcoef(C_[:, 0], S_[:, 0])[0, 1]:.3f}"
            f" | CH slope {slope(C_[:, 1], S_[:, 1]):.3f} | AV slope {slope(C_[:, 2], S_[:, 2]):.3f}")
    L2S1 = min(GRID, key=lambda v: (round(GRID[v], 10), -v))
    if L2S1 == max(L2N) and ext < 4: L2N.append(up3(max(L2N))); say(f"  best L2 at the upper edge -> grid extended to {L2N[-1]:g}")
    elif L2S1 == min(L2N) and ext < 4: L2N.insert(0, down3(min(L2N))); say(f"  best L2 at the lower edge -> grid extended to {L2N[0]:g}")
    else: break
say(f"STAGE 1 CHOSEN L2 {L2S1:g}")
# ---------------- held-out tests ----------------
net1 = train_net(trB, L2S1, "stage 1 training fit"); We2, be2, it2 = fit(trB, trL, 0.3, 0.1); tick("stage 2 training fit done")
f2 = lambda x: x @ We2 + be2
rH = np.where(hoB & resid)[0]; ciH = cidx_all[rH]; Z1H, Z2H = logits_of(net1, rH, XBt), logits_of(f2, rH, XBt)
pi, uH = cshares(Z1H, rH, MULT[rH], ciH); s2, _ = cshares(Z2H, rH, MULT[rH], ciH); tgt = np.zeros((len(CI), 4)); tgt[uH] = pi
aH, itA, errA = adjust(Z2H, ciH, MULT[rH], tgt); sTS, _ = cshares(Z2H + aH[ciH], rH, MULT[rH], ciH); cen = Tt[uH]
say(f"\nHELD-OUT PROVINCES ({len(uH)} communes); prior-shift adjustment converged in {itA} iterations (max |share - stage-1 share| {errA:.1e})")
say(f"(1) commune shares vs 2024 census, mean KL: two-stage {klv(sTS, cen).mean():.4f} | stage 1 {klv(pi, cen).mean():.4f} | stage 2 alone (= v1 configuration) {klv(s2, cen).mean():.4f}"
    f"   [same split: v2 0.0806, v2b 0.0916]")
for j, c in enumerate(C):
    say(f"    {c}: two-stage r {np.corrcoef(sTS[:, j], cen[:, j])[0, 1]:.3f} MAE {np.abs(sTS[:, j] - cen[:, j]).mean():.4f} slope {slope(cen[:, j], sTS[:, j]):.3f} mean {sTS[:, j].mean():.3f}"
        f" | stage 2 alone r {np.corrcoef(s2[:, j], cen[:, j])[0, 1]:.3f} MAE {np.abs(s2[:, j] - cen[:, j]).mean():.4f} slope {slope(cen[:, j], s2[:, j]):.3f} | census mean {cen[:, j].mean():.3f}")
say("    PS by census-PS bin:   bin | n | census | two-stage | stage 2 alone")
for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
    m_ = (cen[:, 0] >= lo) & (cen[:, 0] < hi); say(f"    {lo:.1f}-{min(hi, 1):.1f} | {m_.sum():4d} | {cen[m_, 0].mean():.3f} | {sTS[m_, 0].mean():.3f} | {s2[m_, 0].mean():.3f}")
city = cen[:, 2] > 0.3; say(f"    apartment-heavy communes (census AV > 0.3): {city.sum()} | census {cen[city, 2].mean():.3f} | two-stage {sTS[city, 2].mean():.3f} | stage 2 alone {s2[city, 2].mean():.3f}")
LH = Lb[hoL].reset_index(drop=True); rL = np.where(hoL)[0]; yh = LH.y.values; base = log_loss(yh, np.full(len(yh), Lb.y[trL].mean()), labels=[0, 1])
cL = cidx_all.max() + 1; isoL = pd.Index(CI).get_indexer(LH.iso.values); hasA = (isoL >= 0) & np.isin(isoL, uH)
Z2L = logits_of(f2, rL, XLt); offL = np.where(hasA[:, None], aH[np.clip(isoL, 0, None)], 0.0)
pTS, pS2, pS1 = sm(Z2L + offL)[:, 0], sm(Z2L)[:, 0], sm(logits_of(net1, rL, XLt))[:, 0]
say(f"(2) held-out labels {len(LH)} (PS {int(yh.sum())}); labels in a commune with sample buildings (adjusted) {int(hasA.sum())}, others keep the stage-2 probability {int((~hasA).sum())}")
label_report("two-stage", pTS, LH, base); label_report("stage 2 alone (= v1 configuration)", pS2, LH, base); label_report("stage 1 alone (network)", pS1, LH, base)
HOC = pd.DataFrame({"iso": CI[uH]}); HOC[[f"census_{c}" for c in C]] = cen; HOC[[f"twostage_{c}" for c in C]] = sTS; HOC[[f"stage2_{c}" for c in C]] = s2
HOC.to_csv(Path(common.data_path("out")) / f"two_stage_heldout_communes{SUF_}.csv", index=False)
rT = np.where(trB & resid)[0]; sT, uT = cshares(logits_of(net1, rT, XBt), rT, MULT[rT], cidx_all[rT])
say(f"(3) stage 1 in-sample on training communes: PS slope {slope(Tt[uT][:, 0], sT[:, 0]):.3f} r {np.corrcoef(Tt[uT][:, 0], sT[:, 0])[0, 1]:.3f} | KL {klv(sT, Tt[uT]).mean():.4f}")
# ---------------- refit on all non-touched provinces; touched zone ----------------
ALLB, ALLL = np.ones(len(A), bool), np.ones(len(Lb), bool)
net1F = train_net(ALLB, L2S1, "stage 1 refit"); WeF, beF, itF = fit(ALLB, ALLL, 0.3, 0.1); tick("stage 2 refit done")
say(f"\nREFIT on all provinces: stage 1 network L2 {L2S1:g}; stage 2 ({itF} iterations); saved two_stage_model{SUF_}.pkl")
pickle.dump({"stage1_state": {k: v.numpy() for k, v in net1F.state_dict().items()}, "stage1_mu": net1F.MU.numpy(), "stage1_sd": net1F.SD.numpy(), "stage1_L2": L2S1,
             "stage1_grid": GRID, "W2": WeF.numpy(), "b2": beF.numpy(), "cov_cols": cov_cols, "median": med, "classes": C, "held_out": HO},
            open(Path(common.data_path("out")) / f"two_stage_model{SUF_}.pkl", "wb"))
del XB, XBt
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
    with torch.no_grad(): Z1E[c0:c0 + 20000] = net1F(x).numpy(); Z2E[c0:c0 + 20000] = (x @ WeF + beF).numpy()
PvE = vis_probs(EA, lambda c0, c1: EF[pe[c0:c1]]); medE = in_medina(EA); del EF, XcE; os.remove(LOCK)
stE, p3E, flagE, wE = v32_storeys(EA, PvE, medE)
MULTE = np.ones((len(EA), 4)); MULTE[:, 2] = np.maximum(1.0, stE * EA.area_m2.values / 80.0); resE = EA.obat_use.values != 2
ciE = pd.Categorical(EA.iso).codes; rE = np.where(resE)[0]
piE, uE = cshares(Z1E[rE], rE, MULTE[rE], ciE[rE]); tE = np.zeros((ciE.max() + 1, 4)); tE[uE] = piE
aE, itE, errE = adjust(Z2E[rE], ciE[rE], MULTE[rE], tE); P = sm(Z2E + aE[ciE]); P2 = sm(Z2E)
say(f"touched zone: {len(EA):,} buildings in {len(uE)} communes; prior shift converged in {itE} iterations (max |diff| {errE:.1e}); GBA fallback {flagE.mean():.3f}")
R = EA[["source", "id", "iso"]].assign(qPS=P[:, 0], qCH=P[:, 1], qAV=P[:, 2], qMK=P[:, 3], storeys_mean=stE, p_3plus=p3E, obat_use=EA.obat_use.values)
R.to_parquet(Path(common.data_path("out")) / f"event_pred_twostage{SUF_}.parquet", index=False)
R1 = EA[["source", "id"]].merge(pd.read_parquet(Path(common.data_path("out")) / "event_pred.parquet").drop_duplicates(["source", "id"]), on=["source", "id"], how="left"); assert R1.qPS.notna().all()
scls = lambda q: {"S1/S2 (PS)": q[:, 0].sum(), "S4 (CH, 1-2 storeys)": (q[:, 1] * (1 - p3E)).sum(), "S5 (CH 3+ storeys, AV)": (q[:, 1] * p3E + q[:, 2]).sum(), "MK (no S class)": q[:, 3].sum()}
SA_, S2_, S1v = scls(P), scls(P2), scls(R1[["qPS", "qCH", "qAV", "qMK"]].values)
for k in SA_: say(f"    {k:24} expected buildings two-stage {SA_[k]:12,.0f} ({SA_[k] / len(EA):.3f}) | stage 2 alone {S2_[k]:12,.0f} | v1 {S1v[k]:12,.0f} ({S1v[k] / len(EA):.3f})")
V = pd.read_parquet(Path(common.data_path("event_taxonomy_pre2023"))); es = V.gem_class.str.match(r"MUR\+(ADO|ST)")
say(f"    taxonomy v3.2 pre-2023: earthen / stone expected {V.prob[es].sum():,.0f} ({V.prob[es].sum() / V.prob.sum():.3f})")
prov = R.assign(p=R.iso.str[:9]).groupby("p")[["qPS", "qCH", "qAV", "qMK"]].mean().join(R1.assign(p=EA.iso.str[:9]).groupby("p")[["qPS"]].mean().rename(columns={"qPS": "v1_qPS"}))
say("touched zone mean class probabilities per province (>= 5,000 buildings), two-stage (+ v1 qPS):\n" + prov[R.iso.str[:9].value_counts().reindex(prov.index) >= 5000].round(3).to_string())
(Path(common.data_path("out")) / f"two_stage{SUF_}.txt").write_text("\n".join(OUT), encoding="utf-8"); tick("done")
