"""heldout_rerun.py - the held-out test designs run with the final configuration. Every driver and tail is used as it is; this
wrapper applies in-memory patches only:
  - attributes: national_attributes read as national_attributes_all_tiles (GATE W1, as model_refit.py);
  - storey rule: storey_rule_v2_patch.patch_model_train (parameters storey_params);
  - dwelling rule: dwelling_rule_v4.patch_train (training MULT line, CHECK D) and, where the tail has the event MULTE line, patch_tail
    (CHECK D event), villa parameters villa_fit_model (fixed input from the final model; not re-fitted per test);
  - random_province job only: the batch-4 "ADOPTED" model = the final model final_model_<final tag>.pkl of model_refit.py ('out'),
    pre-event version (W2_event / b2_event), checked against event_pred_final_<final tag>.parquet; the development-split check GATE K
    (numbers of the earlier configuration) is reported, not asserted (heldout_rerun_tail3.py).
Jobs (driver -> outputs with suffix <suffix> in 'out'):
  fresh            two_stage_fresh.py           (development split: commune KL, labels; stage-1 inner CV)
  checks           model_checks.py              (baselines, bootstrap CIs, commune comparison, stage-1 seed sensitivity)
  random_province  eval_final.py                (random-province test; batch-4 second use)
  earthen_region   zone_fit_earthen_region.py   (zone refit, V0 / V1 / V2; earthen-region test)
Usage: python -I -X utf8 heldout_rerun.py <job> <final tag> <suffix>   (data json named by EXPOSURE_DATA)"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import common; common.set_data(os.environ["EXPOSURE_DATA"])
JOB, VF, FT, SUF = sys.argv[1], common.data_path("villa_fit_model"), sys.argv[2], sys.argv[3]
DRV = {"fresh": "two_stage_fresh.py", "checks": "model_checks.py", "random_province": "eval_final.py", "earthen_region": "zone_fit_earthen_region.py"}[JOB]
R = json.load(open(common.data_path("storey_params"), encoding="utf-8"))
SD = Path(common.data_path("out")) / "heldout_side"; SD.mkdir(exist_ok=True); SB, SE = str(SD / f"side_bags_{JOB}{SUF}.parquet"), str(SD / f"side_event_{JOB}{SUF}.parquet")
ORIG, PATCH = Path(common.data_path("national_attributes")), Path(common.data_path("national_attributes_all_tiles"))
LOG = open(Path(common.data_path("out")) / f"heldout_rerun_{JOB}{SUF}.log", "w", encoding="utf-8")
def say(s): print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
_rp = pd.read_parquet
def rp(path, *a, **k):
    if Path(str(path)).resolve() == ORIG.resolve():
        d0, d1 = _rp(ORIG, *a, **k), _rp(PATCH, *a, **k)
        h0, h1 = d0.gba_height_m.values.astype(float), d1.gba_height_m.values.astype(float); m0 = np.isfinite(h0)
        ok = d0.drop(columns="gba_height_m").equals(d1.drop(columns="gba_height_m")) and np.array_equal(h0[m0], h1[m0])
        say(f"GATE W1 {ORIG.name} -> {PATCH.name}: other columns and existing heights equal {ok}"); assert ok; return d1
    return _rp(path, *a, **k)
pd.read_parquet = rp
def rep(s, a, b, what):
    assert s.count(a) == 1, f"{what}: patch target found {s.count(a)} times: {a[:70]}"; return s.replace(a, b)
code = open(HERE / DRV, encoding="utf-8").read()
PATCH_SRC = (f"SRC = __import__('storey_rule_v2_patch').patch_model_train(SRC, {R!r}); "
             f"SRC = __import__('dwelling_rule_v4').patch_train(SRC, {VF!r}, {SB!r})\n")
LTS = 'code = open("two_stage.py", encoding="utf-8").read()\n'
if JOB == "fresh":   # the driver lets two_stage.py read model_train.py itself: give it the patched source instead
    code = rep(code, LTS, 'SRC = open("model_train.py", encoding="utf-8").read()\n' + PATCH_SRC + LTS, DRV)
    a = 'code = code.replace("   [same split: v2 0.0806, v2b 0.0916]", "")\n'
    code = rep(code, a, a + "assert code.count('src = open(\"model_train.py\", encoding=\"utf-8\").read()') == 1; "
                           "code = code.replace('src = open(\"model_train.py\", encoding=\"utf-8\").read()', 'src = SRC')\n", DRV)
else:                # drivers that already pass SRC to two_stage.py (src = SRC): patch SRC after their own replacements
    code = rep(code, LTS, PATCH_SRC + LTS, DRV)
if JOB == "random_province":
    a = 'code += open("eval_final_tail.py", encoding="utf-8").read()'
    code = rep(code, a, "code += __import__('heldout_rerun_tail3').tail(" + repr(VF) + ", " + repr(SE) + ", " + repr(FT) + ")", DRV)
say(f"heldout_rerun {JOB}: driver {DRV}; storey rule {R}; dwelling rule, villa fit {Path(VF).name}; final tag {FT}; suffix {SUF}")
sys.argv = [DRV, SUF]
exec(compile(code, f"{DRV} (heldout_rerun)", "exec"), {"__name__": "__main__", "__file__": str(HERE / DRV)})
say("done"); LOG.close()
