"""model_refit.py - the final fit of the building-type model: final_refit.py (the two-stage model refitted on all provinces and all
labels; current-stock and pre-event versions) with two in-memory patches of model_train.py: the storey rule (storey_rule_v2_patch,
parameters storey_params) and the dwelling rule (dwelling_rule_v4, villa parameters villa_fit_model) in the commune matching of the
training (MULT line) and of the event step (MULTE line, final_refit_tail.py). GATE W1: model_train.py's national_attributes are read
as national_attributes_all_tiles (the same table with the GBA heights of the added tiles; other columns and existing heights checked equal). Outputs in 'out' with suffix _<run tag>: final_model, national_pred_final, event_pred_final, final_refit text,
model_refit log, dwelling-rule side files. Usage: python -I -X utf8 model_refit.py <run tag>   (data json named by EXPOSURE_DATA)"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import common; common.set_data(os.environ["EXPOSURE_DATA"])
VF, TAG = common.data_path("villa_fit_model"), sys.argv[1]; R = json.load(open(common.data_path("storey_params"), encoding="utf-8")); SUF = f"_{TAG}"
SB, SE = str(Path(common.data_path("out")) / f"dwelling_side_bags_{TAG}.parquet"), str(Path(common.data_path("out")) / f"dwelling_side_event_{TAG}.parquet")
ORIG, PATCH = Path(common.data_path("national_attributes")), Path(common.data_path("national_attributes_all_tiles"))
LOG = open(Path(common.data_path("out")) / f"model_refit{SUF}.log", "w", encoding="utf-8")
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
code = open(HERE / "final_refit.py", encoding="utf-8").read()
a = 'SRC = open("model_train.py", encoding="utf-8").read()'; assert code.count(a) == 1
code = code.replace(a, a + f"; SRC = __import__('storey_rule_v2_patch').patch_model_train(SRC, {R!r}); SRC = __import__('dwelling_rule_v4').patch_train(SRC, {VF!r}, {SB!r})")
a = 'code += open("final_refit_tail.py", encoding="utf-8").read()'; assert code.count(a) == 1
code = code.replace(a, f'code += __import__("dwelling_rule_v4").patch_tail(open("final_refit_tail.py", encoding="utf-8").read(), {VF!r}, {SE!r})')
a = "os.chdir(Path(__file__).parent)"; assert code.count(a) == 1; code = code.replace(a, f"os.chdir({str(HERE)!r})")
say(f"model refit: storey rule {R}; dwelling rule, villa fit {VF}; run {TAG}; suffix {SUF}")
sys.argv = ["final_refit.py", SUF]
exec(compile(code, "final_refit.py (model refit)", "exec"), {"__name__": "__main__", "__file__": str(HERE / "final_refit.py")})
say("done"); LOG.close()
