"""villa_fit_v4.py - per-commune villa parameters of the dwelling rule (dwelling_rule_v4.py).
In urban cells (GHS-SMOD >= 21) an apartment-or-villa (AV) building is a villa with probability pi_i, built from its height: base pi0 = 1 - P3
(1-2 storeys = villa). The census sets the villa share of AV dwellings exactly (height decides which buildings, lowest first):
  height finds too many villas (v_h >= v): pi = f pi0,           f = v K / (N0 + v M0)
  height finds too few (v_h < v):          pi = pi0 + g P3,      g = (v (K - M0) - N0) / (P + v Q)
with w = q_AV, k = max(1, E[storeys] x area / 80) (apartment dwellings if not a villa), N0 = sum w pi0, K = sum w k, M0 = sum w pi0 (k - 1),
P = sum w P3, Q = sum w P3 (k - 1), v_h = N0 / (K - M0); f, g clipped to [0, 1]. Sums over the commune's residential urban-cell buildings.
Target v: census urban villa / (villa + apartment) dwellings (urban table cols 7 / 8) where the commune has an urban census, else its rural
douar share (cols 10 / 11); none -> height only (pi0). Census parsing = the villa_share.py head (executed; CHECK V).
Predictions (q_AV, P3, storeys) of a given run tag (model_refit.py outputs in 'out'): national sample, else event zone.
Usage: python -I -X utf8 villa_fit_v4.py <pred tag> <out tag>   -> villa_fit_<out tag>.csv / .txt in 'out' (data json named by EXPOSURE_DATA)"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False); sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common; common.set_data(os.environ["EXPOSURE_DATA"])
PT, OT = sys.argv[1], sys.argv[2]; OUT = open(Path(common.data_path("out")) / f"villa_fit_{OT}.txt", "w", encoding="utf-8")
def say(s=""): print(s, flush=True); OUT.write(str(s) + "\n"); OUT.flush()
src = open(HERE / "villa_share.py", encoding="utf-8").read(); cut = 'G["v"] = np.where('; assert src.count(cut) == 1; head = src.split(cut)[0]
a = 'OUT = open(os.devnull, "w", encoding="utf-8")'; assert head.count(a) == 1
head = head.replace(a, 'OUT = open(os.devnull, "w", encoding="utf-8")')
ns = {"__name__": "villa_census", "os": os}; sys.argv = ["villa_share.py", "unused"]; exec(compile(head, "villa_share.py (head)", "exec"), ns)
RG, UG = ns["RG"], ns["UG"]; say(f"census parsed (villa_share.py head, CHECK V passed): rural {len(RG)} communes, urban {len(UG)}")
vu = (UG.V / (UG.V + UG.A)).where(UG.V + UG.A > 0); vr = (RG.V / (RG.V + RG.A)).where(RG.V + RG.A > 0)
def frame(pred, attr):
    P = pd.read_parquet(pred, columns=["source", "id", "iso", "qAV", "storeys_mean", "p_3plus", "obat_use"]); P["id"] = P.id.astype(str)
    A_ = pd.read_parquet(attr, columns=["source", "id", "area_m2", "smod"]); A_["id"] = A_.id.astype(str); A_ = A_.drop_duplicates(["source", "id"])
    P = P.drop_duplicates(["source", "id"]).merge(A_, on=["source", "id"], how="left", validate="1:1"); assert P.area_m2.notna().all()
    P = P[(P.obat_use != 2) & (np.nan_to_num(P.smod.values.astype(float), nan=-1) >= 21)].copy()
    w, p3 = P.qAV.values, P.p_3plus.values; k = np.maximum(1.0, P.storeys_mean.values * P.area_m2.values / 80.0); pi0 = 1.0 - p3
    P = P.assign(w=w, N0=w * pi0, K=w * k, M0=w * pi0 * (k - 1), Pp=w * p3, Q=w * p3 * (k - 1))
    return P.groupby("iso")[["w", "N0", "K", "M0", "Pp", "Q"]].sum()
FN = frame(Path(common.data_path("out")) / f"national_pred_final_{PT}.parquet", Path(common.data_path("national_attributes_all_tiles"))); FN["src"] = "national"
FE = frame(Path(common.data_path("out")) / f"event_pred_final_{PT}.parquet", Path(common.data_path("event_attributes"))); FE = FE[~FE.index.isin(FN.index)]; FE["src"] = "event"
F = pd.concat([FN, FE]); say(f"predictions {PT}: urban-cell residential buildings in {len(FN)} national-sample communes + {len(FE)} event-zone communes")
F["v_target"] = vu.reindex(F.index); F["v_src"] = np.where(F.v_target.notna(), "urban", "")
m = F.v_target.isna() & vr.reindex(F.index).notna(); F.loc[m, "v_target"] = vr.reindex(F.index[m]).values; F.loc[m, "v_src"] = "rural"
F["v_height"] = F.N0 / (F.K - F.M0).where(F.K - F.M0 > 0)
v = F.v_target.values; hi = F.v_height.values >= v
F["regime"] = np.where(F.v_target.isna() | (F.w <= 0), "h", np.where(hi, "f", "g"))
F["f"] = np.where(F.regime == "f", np.clip(v * F.K / (F.N0 + v * F.M0).where(F.N0 + v * F.M0 > 0, np.nan), 0, 1), 1.0)
F["g"] = np.where(F.regime == "g", np.clip((v * (F.K - F.M0) - F.N0) / (F.Pp + v * F.Q).where(F.Pp + v * F.Q > 0, np.nan), 0, 1), 0.0)
F["f"], F["g"] = F.f.fillna(1.0), F.g.fillna(0.0)
# check: share after the fit = target (where not clipped)
pi_N = np.where(F.regime == "f", F.f * F.N0, np.where(F.regime == "g", F.N0 + F.g * F.Pp, F.N0))
pi_M = np.where(F.regime == "f", F.f * F.M0, np.where(F.regime == "g", F.M0 + F.g * F.Q, F.M0))
F["v_fit"] = pi_N / (F.K - pi_M)
ok = ((F.regime == "f") & (F.f > 0) & (F.f < 1)) | ((F.regime == "g") & (F.g >= 0) & (F.g < 1))
say(f"CHECK FIT: fitted share = target where not clipped: max |diff| {np.abs(F.v_fit - F.v_target)[ok].max():.1e} ({int(ok.sum())} communes)")
say(f"communes {len(F)}: target from urban census {int((F.v_src == 'urban').sum())}, rural census {int((F.v_src == 'rural').sum())}, none (height only) "
    f"{int((F.regime == 'h').sum())}; height finds too many villas (f) {int((F.regime == 'f').sum())}, too few (g) {int((F.regime == 'g').sum())}")
q = lambda s: " / ".join(f"{x:.3f}" for x in s.quantile([0.1, 0.5, 0.9]))
say(f"  f P10 / P50 / P90 {q(F.f[F.regime == 'f'])}; g {q(F.g[F.regime == 'g'])}; clipped f = 0: {int(((F.regime == 'f') & (F.f == 0)).sum())}, g = 1: "
    f"{int(((F.regime == 'g') & (F.g == 1)).sum())}")
wt = F.K - F.M0
say(f"  pooled villa share of AV dwellings (urban cells): height only {F.N0.sum() / wt.sum():.4f}; census target {(F.v_target * wt).sum() / wt[F.v_target.notna()].sum():.4f}")
F.reset_index().to_csv(Path(common.data_path("out")) / f"villa_fit_{OT}.csv", index=False, lineterminator="\n"); say(f"wrote villa_fit_{OT}.csv ({len(F)} rows)"); OUT.close()
