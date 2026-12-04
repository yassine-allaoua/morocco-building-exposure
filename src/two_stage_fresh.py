"""two_stage_fresh.py - two_stage.py on the development split: a fresh held-out draw (seed 20261106) from provinces never held
out before (the provinces held out by first_split_model and heldout_split_model excluded); stops before the refit / earthquake-zone
step. Run through heldout_rerun.py (storey and dwelling rules of the final configuration). Usage: python two_stage_fresh.py [suffix]"""
import os, sys
from pathlib import Path
os.chdir(Path(__file__).parent)
code = open("two_stage.py", encoding="utf-8").read()
old = '''elig = sorted(set(A.prov) - tz_prov); rng = np.random.default_rng(SEED); HO = []
for r in sorted({p[:5] for p in elig}):
    ps = [p for p in elig if p[:5] == r]; k = max(1, int(np.floor(0.2 * len(ps) + 0.5))); HO += sorted(rng.choice(ps, k, replace=False).tolist())
assert HO == pickle.load(open(Path(common.data_path("heldout_split_model")), "rb"))["held_out"]'''
new = '''elig = sorted(set(A.prov) - tz_prov); rng = np.random.default_rng(SEED); HO = []
SEEN = set(pickle.load(open(Path(common.data_path("first_split_model")), "rb"))["held_out"]) | set(pickle.load(open(Path(common.data_path("heldout_split_model")), "rb"))["held_out"])
for r in sorted({p[:5] for p in elig}):
    ps = [p for p in elig if p[:5] == r]; k = max(1, int(np.floor(0.2 * len(ps) + 0.5))); pool = [p for p in ps if p not in SEEN]
    if pool: HO += sorted(rng.choice(pool, min(k, len(pool)), replace=False).tolist())
assert not set(HO) & SEEN
say(f"FRESH held-out draw (seed {SEED}) from never-held-out provinces ({len(SEEN)} earlier held-out provinces excluded): {HO}")'''
for a, b in ((old, new), ("SEED = 20261105;", "SEED = 20261106;"), ("held-out = v2 split (seed {SEED})", "held-out = FRESH draw (seed {SEED})"),
             ('f"two_stage_heldout_communes{SUF_}.csv"', 'f"two_stage_fresh_heldout_communes{SUF_}.csv"')):
    assert code.count(a) == 1, a[:60]; code = code.replace(a, b)
code = code[:code.index("# ---------------- refit on all")] + '(Path(common.data_path("out")) / f"two_stage_fresh{SUF_}.txt").write_text(chr(10).join(OUT), encoding="utf-8"); tick("done")' + chr(10)
code = code.replace("   [same split: v2 0.0806, v2b 0.0916]", "")
exec(compile(code, "two_stage_fresh(two_stage.py)", "exec"))
