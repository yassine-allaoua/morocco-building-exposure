"""score_mountain_run.py - the mountain test scored with the final configuration: score_mountain.py (used as it is) with, in
memory, the predictor columns p_nat / p_s2 of the drawn sample replaced by the mountain read-out of the final-configuration zone fit
(mountain_scores<dump suffix>.parquet in 'out', same rows by source + id) and the constant rate read from that run's
zone_fit_earthen_region<dump suffix>.txt; outputs score_mountain_run_<tag>.txt / score_mountain_predictions_run_<tag>.csv in 'out'.
Design and weights unchanged (the strata stay those of the draw).
Usage: python -I -X utf8 score_mountain_run.py <tag> <dump suffix>   (data json named by EXPOSURE_DATA)"""
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
TAG, DSUF = sys.argv[1], sys.argv[2]


def rep(t, a, b):
    assert t.count(a) == 1, a[:70]
    return t.replace(a, b)


s = (HERE / "score_mountain.py").read_text(encoding="utf-8")
s = rep(s, 'os.path.join(NS, "score_mountain.txt")', f'os.path.join(NS, "score_mountain_run_{TAG}.txt")')
s = rep(s, 'os.path.join(NS, "score_mountain_predictions.csv")', f'os.path.join(NS, "score_mountain_predictions_run_{TAG}.csv")')
s = rep(s, '"zone_fit_earthen_region_reference.txt"', f'"zone_fit_earthen_region{DSUF}.txt"')
s = rep(s, "(reference earthen_region print)", "(earthen_region print of the dump run)")
a = 'S = pd.read_csv(common.data_path("mountain_sample"), dtype={"id": str})'
s = rep(s, a, a + f'''
_D = pd.read_parquet(os.path.join(NS, "mountain_scores{DSUF}.parquet"), columns=["source", "id", "p_nat", "p_s2"]); _D["id"] = _D.id.astype(str)
_D = _D.drop_duplicates(["source", "id"]); _n0 = len(S)
S = S.drop(columns=["p_nat", "p_s2"]).merge(_D, on=["source", "id"], how="left", validate="1:1"); assert len(S) == _n0 and S.p_nat.notna().all(), "test M rows missing in the dump"
say(f"SW: predictors p_nat / p_s2 from mountain_scores{DSUF} (final-configuration zone fit) for all {{len(S)}} drawn buildings")''')
sys.argv = ["score_mountain.py"]
exec(compile(s, "score_mountain.py (final configuration)", "exec"), {"__name__": "__main__", "__file__": str(HERE / "score_mountain.py")})
