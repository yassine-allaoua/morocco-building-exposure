"""model_checks.py - checks of the model on the development split (the fresh held-out draw of two_stage_fresh.py): baselines
(census share, GEM 1 km cell, constant rate), commune-cluster bootstrap CIs, commune-level comparison, stage-1 seed sensitivity.
model_train.py with the first round of model-chosen labels added (labels block) and the covariate median computed without them.
Run through heldout_rerun.py (storey and dwelling rules of the final configuration). Usage: python model_checks.py [suffix]"""
import os, sys
from pathlib import Path
os.chdir(Path(__file__).parent)
# ---- model_train.py with the round-1 labels added (labels block) and the covariate median computed without them ----
SRC = open("model_train.py", encoding="utf-8").read()
for a, b in (('L3.assign(origin="adobe_areas")], ignore_index=True)',
              'L3.assign(origin="adobe_areas"), pd.read_csv(Path(common.data_path("labels_al_round1")), dtype={"id": str}).assign(origin="al_round1")], ignore_index=True)'),
             ('"H": np.load(Path(common.data_path("image_features_adobe_areas")), allow_pickle=True)}',
              '"H": np.load(Path(common.data_path("image_features_adobe_areas")), allow_pickle=True), "R": np.load(Path(common.data_path("image_features_al_round1")), allow_pickle=True)}'),
             ("med = pd.concat([XcB[~hoB], XcL[~hoL]]).median()", "med = pd.concat([XcB[~hoB], XcL[~hoL & (Lb.origin.values != 'al_round1')]]).median()")):
    assert SRC.count(a) == 1, a[:60]; SRC = SRC.replace(a, b)
# ---- two_stage.py with the development split (same replacements as two_stage_fresh.py) ----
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
say(f"FRESH held-out draw (seed {SEED}): {HO}")'''
for a, b in ((old, new), ("SEED = 20261105;", "SEED = 20261106;"), ("held-out = v2 split (seed {SEED})", "held-out = FRESH draw (seed {SEED})"),
             ('src = open("model_train.py", encoding="utf-8").read()', "src = SRC")):
    assert code.count(a) == 1, a[:60]; code = code.replace(a, b)
i0, i1 = code.index("# ---------------- stage 1: inner CV over L2"), code.index("# ---------------- held-out tests")
code = code[:i0] + 'GRID = {}; L2S1 = 1e-3; say("STAGE 1 L2 1e-3 = the development-split choice (stage 1 uses no labels; inner CV not repeated)")' + chr(10)
code += open("model_checks_tail.py", encoding="utf-8").read()
exec(compile(code, "national_version_test(two_stage.py)", "exec"))
