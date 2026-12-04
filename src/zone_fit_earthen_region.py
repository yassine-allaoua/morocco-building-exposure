"""zone_fit_earthen_region.py - zone refit (the 12 development-split provinces and the 7 zone-test provinces held out = 18)
with three stage-2 label variants (V0 earlier labels; V1 + second-round labels outside the earthquake zone; V2 + all second-round
labels), scored once on the earthen-region test (frozen_earthen_region; sure walls, weighted, per zone). Stage-1 L2 1e-3.
Code test: DRYRUN=1 MLP_EPOCHS=1 (fake labels). Run through heldout_rerun.py (storey and dwelling rules of the final configuration). Usage: python zone_fit_earthen_region.py [suffix]"""
import os, sys
from pathlib import Path
os.chdir(Path(__file__).parent)
DRY = bool(os.environ.get("DRYRUN"))
SRC = open("model_train.py", encoding="utf-8").read()
T4 = ('pd.read_csv(Path(common.data_path("frozen_earthen_region")), dtype={"id": str}).assign(origin="earthen_region")' if not DRY else
      'pd.read_csv(Path(common.data_path("frozen_earthen_region")), dtype={"id": str}).assign(origin="earthen_region", '
      'wall=lambda d: np.random.default_rng(1).choice(["ADOBE_PISE", "RUBBLE_STONE", "CONCRETE_BLOCK_OR_RC", "CONCRETE_BLOCK_OR_RC"], len(d)), flags="")')
REP = [('L3.assign(origin="adobe_areas")], ignore_index=True)',
        'L3.assign(origin="adobe_areas"), pd.read_csv(Path(common.data_path("labels_al_round1")), dtype={"id": str}).assign(origin="al_round1"), '
        'pd.read_csv(Path(common.data_path("frozen_random_province")), dtype={"id": str}).assign(origin="random_province"), '
        'pd.read_csv(Path(common.data_path("labels_round2_train")), dtype={"id": str}).assign(origin="round2"), ' + T4 + '], ignore_index=True)'),
       ('"H": np.load(Path(common.data_path("image_features_adobe_areas")), allow_pickle=True)}',
        '"H": np.load(Path(common.data_path("image_features_adobe_areas")), allow_pickle=True), "R": np.load(Path(common.data_path("image_features_al_round1")), allow_pickle=True), '
        '"Z": np.load(Path(common.data_path("image_features_random_province")), allow_pickle=True), "Q": np.load(Path(common.data_path("image_features_round2_zone")), allow_pickle=True)}'),
       ("med = pd.concat([XcB[~hoB], XcL[~hoL]]).median()",
        "med = pd.concat([XcB[~hoB], XcL[~hoL & ~np.isin(Lb.origin.values, ['al_round1', 'random_province', 'round2', 'earthen_region'])]]).median()")]
for a, b in REP:
    assert SRC.count(a) == 1, a[:60]; SRC = SRC.replace(a, b)
if DRY: SRC = SRC.replace("max_iter=500", "max_iter=5")   # code test only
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
say(f"FRESH held-out draw (seed {SEED}): {HO}")
ZONEP = {"DESERT_T": ["MA-08-587", "MA-08-577", "MA-08-201"], "MOUNTAIN_T": ["MA-05-081", "MA-08-363"], "PLAIN_T": ["MA-07-191", "MA-07-427"]}
HO = sorted(set(HO) | {p for v in ZONEP.values() for p in v}); say(f"ZONE REFIT held out = fresh 12 + zone-test provinces: {len(HO)} provinces {HO}")'''
for a, b in ((old, new), ("SEED = 20261105;", "SEED = 20261106;"), ("held-out = v2 split (seed {SEED})", "held-out = FRESH + ZONE (seed {SEED})"),
             ('src = open("model_train.py", encoding="utf-8").read()', "src = SRC")):
    assert code.count(a) == 1, a[:60]; code = code.replace(a, b)
i0 = code.index("# ---------------- stage 1: inner CV over L2")
code = code[:i0] + 'GRID = {}; L2S1 = 1e-3; say("STAGE 1 L2 1e-3 = the development-split choice (inner CV not repeated)")' + chr(10)
code += open("zone_fit_earthen_region_tail.py", encoding="utf-8").read()
exec(compile(code, "zone_fit_earthen_region(two_stage.py)", "exec"))
