"""score_occupancy_test.py - scores of the occupancy test (set O, fresh outlines), written before any label existed.
Reads a sealed read-only copy of the Label Studio database (project "Fresh outlines O - use and building count (198)"; made from the
local Label Studio database into 'out'/label_studio_backup unless a sealed copy is given) and the sealed key occupancy_sample (frozen home
score, residential-buildings lookup, design weights). CANT_TELL out; y = [DWELLING], r = n_buildings x [DWELLING]. Per group: weighted
AUC, weighted mean score vs share, Brier, per band; weighted total ratio of residential buildings; stratified bootstrap 2,000 draws,
seed 20261115. Context (in-sample): the same on the labels the home score was fitted on (F + S rural and mixed, K + K2 urban) with the
frame design weights (occupancy_scores).
Usage: python -I -X utf8 score_occupancy_test.py <tag> [sealed.sqlite3]  -> occupancy_test_scores_<tag>.txt, labels_snapshot_fresh_O.csv in 'out'"""
import json, os, sqlite3, stat, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent)); import common; common.set_data(os.environ["EXPOSURE_DATA"])
TAG = sys.argv[1]; TITLE = "Fresh outlines O - use and building count (198)"
OUT = open(Path(common.data_path("out")) / f"occupancy_test_scores_{TAG}.txt", "w", encoding="utf-8")
def say(s=""): print(s, flush=True); OUT.write(str(s) + "\n")
seal = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(common.data_path("out")) / "label_studio_backup" / f"label_studio_{datetime.now():%Y%m%d_%H%M}_O198_READONLY.sqlite3"
if not seal.exists():
    live = sqlite3.connect("file:" + os.path.join(os.environ["LOCALAPPDATA"], "label-studio", "label-studio", "label_studio.sqlite3") + "?mode=ro", uri=True)
    b = sqlite3.connect(seal); live.backup(b); b.close(); os.chmod(seal, stat.S_IREAD)
say(f"sealed: {seal.name}")
db = sqlite3.connect("file:" + str(seal) + "?mode=ro", uri=True)
pid = [r[0] for r in db.execute("select id from project where title = ?", (TITLE,))]; assert len(pid) == 1, pid; pid = pid[0]
q = pd.read_sql(f"select c.result, c.was_cancelled, c.lead_time, t.data from task_completion c join task t on t.id = c.task_id where t.project_id = {pid}", db)
def pick(res, name, key):
    for r in json.loads(res):
        if r.get("from_name") == name: return r["value"].get(key)
    return None
L = pd.DataFrame({"task_id": [json.loads(d)["task_id"] for d in q.data], "cancelled": q.was_cancelled.astype(bool), "lead_s": q.lead_time,
                  "n_buildings": [pick(r, "n_buildings", "number") for r in q.result],
                  "object": [(pick(r, "object", "choices") or [None])[0] for r in q.result], "comment": [pick(r, "comment", "text") for r in q.result]})
L = L[~L.cancelled]; assert L.task_id.is_unique, "a task has two annotations"
S = pd.read_csv(Path(common.data_path("occupancy_sample")), dtype={"id": str}); assert len(S) == 198
X = S.merge(L, on="task_id", how="left", validate="1:1")
say(f"project {pid}: labelled {X.cancelled.notna().sum()} of 198; median {X.lead_s.clip(upper=600).median():.0f} s per outline")
assert X.cancelled.notna().all() and X.object.notna().all() and X.n_buildings.notna().all(), "set O not complete"
X.to_csv(Path(common.data_path("out")) / "labels_snapshot_fresh_O.csv", index=False)
say("answers: " + ", ".join(f"{k} {v}" for k, v in X.object.value_counts().items()))
D = X[X.object != "CANT_TELL"].copy(); D["y"] = (D.object == "DWELLING").astype(float); D["r"] = D.n_buildings * D.y
D["weight"] = D.N_stratum / D.groupby("stratum").stratum.transform("size")   # CANT_TELL treated as missing at random within its stratum
def wauc(s, y, w):
    s, y, w = np.asarray(s), np.asarray(y) > 0.5, np.asarray(w)
    if y.all() or (~y).all(): return np.nan
    sp, wp, sn, wn = s[y], w[y], s[~y], w[~y]; o = np.argsort(sn); sn, wn = sn[o], wn[o]; cw = np.concatenate([[0], np.cumsum(wn)])
    lo = np.searchsorted(sn, sp, "left"); hi = np.searchsorted(sn, sp, "right")
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (wp.sum() * wn.sum()))
def stats(G):
    w = G.weight.values; return {"auc": wauc(G.score, G.y, w), "mean_score": np.average(G.score, weights=w), "share": np.average(G.y, weights=w),
                                 "brier": np.average((G.score - G.y) ** 2, weights=w), "ratio": (w * G.n_res_bld).sum() / (w * G.r).sum()}
rng = np.random.default_rng(20261115)
def boot(G, B=2000):
    parts = [g for _, g in G.groupby("stratum")]; out = []
    for _ in range(B):
        out.append(stats(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in parts], ignore_index=True)))
    return pd.DataFrame(out)
ORDER = ["<20", "20-40", "40-80", "80-150", "150-500", ">=500", "500-2000", ">=2000"]
for grp in ("CASA_rural_mixed", "CASA_urban", "RIF_urban"):
    G = D[D.group == grp]; st = stats(G); bt = boot(G); ci = lambda k: np.nanpercentile(bt[k], [2.5, 97.5])
    say(f"\n{grp}: labelled {int((X.group == grp).sum())}, used {len(G)} (CANT_TELL out {int(((X.group == grp) & (X.object == 'CANT_TELL')).sum())})")
    say(f"  home score: weighted AUC {st['auc']:.3f} [{ci('auc')[0]:.3f}, {ci('auc')[1]:.3f}] | weighted mean score {st['mean_score']:.3f} "
        f"[{ci('mean_score')[0]:.3f}, {ci('mean_score')[1]:.3f}] vs labelled DWELLING share {st['share']:.3f} [{ci('share')[0]:.3f}, "
        f"{ci('share')[1]:.3f}] | Brier {st['brier']:.3f}")
    say(f"  residential buildings: weighted total ratio lookup / labels {st['ratio']:.3f} [{ci('ratio')[0]:.3f}, {ci('ratio')[1]:.3f}]")
    for b in [b for b in ORDER if b in set(G.band)]:
        g = G[G.band == b]
        say(f"    {b:>9}: n {len(g):2d} | mean score {g.score.mean():.2f} vs share {g.y.mean():.2f} | lookup {g.n_res_bld.mean():.2f} vs labelled "
            f"{g.r.mean():.2f} residential buildings per outline")
# ---- context: in-sample, design sets with the frame weights (score and frame from occupancy_scores)
Z = pd.read_parquet(common.data_path("occupancy_scores"), columns=["source", "id", "ctype", "band6", "band7", "dispersed", "score"])
Z["id"] = Z.id.astype(str); Zi = Z.set_index(["source", "id"])
F = pd.read_csv(Path(common.data_path("labels_occupancy_f")), dtype={"id": str})[["source", "id", "object"]]
Sm = pd.read_csv(Path(common.data_path("labels_occupancy_s")), dtype={"id": str}); W = pd.read_csv(Path(common.data_path("labels_occupancy_w")))
Sm.loc[Sm.task_id.isin(set(W[W.case == "WRONG_OUTLINE"].s_task)), "object"] = "NOT_A_BUILDING"
LR = pd.concat([F, Sm[["source", "id", "object"]]], ignore_index=True); LR = LR[LR.object != "CANT_TELL"].copy()
KU = pd.concat([pd.read_csv(common.data_path("labels_occupancy_urban", k=k), dtype={"id": str}) for k in ("K", "K2")], ignore_index=True)
KU = KU[~KU.skipped & (KU.object != "CANT_TELL")][["source", "id", "object"]].copy()
for T_, cells, frame in ((LR, ["band6", "dispersed"], Z[Z.ctype != "urban"]), (KU, ["band7"], Z[Z.ctype == "urban"])):
    for c in ["score", "ctype"] + cells: T_[c] = Zi.loc[list(zip(T_.source, T_.id)), c].values
    N = frame.groupby(cells).size(); n = T_.groupby(cells).size(); T_["weight"] = [N[k] / n[k] for k in (T_[cells].itertuples(index=False, name=None) if len(cells) > 1 else T_[cells[0]])]
    T_["y"] = (T_.object == "DWELLING").astype(float)
say("\ncontext, IN-SAMPLE (the score was fitted on these labels):")
for nm, T_ in (("F + S rural + mixed", LR), ("K + K2 urban", KU)):
    w = T_.weight.values
    say(f"  {nm}: n {len(T_)} | weighted AUC {wauc(T_.score, T_.y, w):.3f} | weighted mean score {np.average(T_.score, weights=w):.3f} vs share "
        f"{np.average(T_.y, weights=w):.3f} | Brier {np.average((T_.score - T_.y) ** 2, weights=w):.3f}")
OUT.close()
