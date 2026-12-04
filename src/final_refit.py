"""final_refit.py - final refit of the two-stage model (two_stage.py) on all provinces and all labels (training, targeted,
earthen-wall areas, first and second rounds of model-chosen labels, random-province and earthen-region test sets; sure walls).
Pre-event (EVENT) version = stage 2 without any label in the earthquake-zone communes, prior shift to the stage-1 shares, predicts
the earthquake zone; current-stock (NATIONAL) version = all labels, prior shift to the census 2024 shares, predicts the national
sample. Stage-1 L2 1e-3. Run through model_refit.py (storey and dwelling rules). Usage: python final_refit.py [suffix]"""
import os, sys
from pathlib import Path
os.chdir(Path(__file__).parent)
SRC = open("model_train.py", encoding="utf-8").read()
REP = [('L3.assign(origin="adobe_areas")], ignore_index=True)',
        'L3.assign(origin="adobe_areas"), pd.read_csv(Path(common.data_path("labels_al_round1")), dtype={"id": str}).assign(origin="al_round1"), '
        'pd.read_csv(Path(common.data_path("frozen_random_province")), dtype={"id": str}).assign(origin="random_province"), '
        'pd.read_csv(Path(common.data_path("labels_round2_train")), dtype={"id": str}).assign(origin="round2"), '
        'pd.read_csv(Path(common.data_path("frozen_earthen_region")), dtype={"id": str}).assign(origin="earthen_region")], ignore_index=True)'),
       ('"H": np.load(Path(common.data_path("image_features_adobe_areas")), allow_pickle=True)}',
        '"H": np.load(Path(common.data_path("image_features_adobe_areas")), allow_pickle=True), "R": np.load(Path(common.data_path("image_features_al_round1")), allow_pickle=True), '
        '"Z": np.load(Path(common.data_path("image_features_random_province")), allow_pickle=True), "Q": np.load(Path(common.data_path("image_features_round2_zone")), allow_pickle=True)}')]
for a, b in REP:
    assert SRC.count(a) == 1, a[:60]; SRC = SRC.replace(a, b)
code = open("two_stage.py", encoding="utf-8").read()
old = '''elig = sorted(set(A.prov) - tz_prov); rng = np.random.default_rng(SEED); HO = []
for r in sorted({p[:5] for p in elig}):
    ps = [p for p in elig if p[:5] == r]; k = max(1, int(np.floor(0.2 * len(ps) + 0.5))); HO += sorted(rng.choice(ps, k, replace=False).tolist())
assert HO == pickle.load(open(Path(common.data_path("heldout_split_model")), "rb"))["held_out"]'''
new = '''rng = np.random.default_rng(SEED); HO = []; say("FINAL REFIT: no held-out province")'''
for a, b in ((old, new), ("SEED = 20261105;", "SEED = 20261106;"), ("held-out = v2 split (seed {SEED})", "FINAL, nothing held out (seed {SEED})"),
             ('src = open("model_train.py", encoding="utf-8").read()', "src = SRC")):
    assert code.count(a) == 1, a[:60]; code = code.replace(a, b)
i0 = code.index("# ---------------- stage 1: inner CV over L2")
code = code[:i0] + 'GRID = {}; L2S1 = 1e-3; say("STAGE 1 L2 1e-3 = the development-split choice (inner CV not repeated)")' + chr(10)
code += open("final_refit_tail.py", encoding="utf-8").read()
exec(compile(code, "final_refit(two_stage.py)", "exec"))
