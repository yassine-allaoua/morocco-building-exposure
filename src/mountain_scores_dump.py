"""mountain_scores_dump.py - the mountain read-out (mountain_dump_tail.py) with the final configuration: heldout_rerun.py (used as
it is) for the earthen_region job, with the earthen-region tail replaced in memory by mountain_dump_tail.tail(). Writes
mountain_scores<suffix>.parquet and the usual heldout_rerun outputs under <suffix> in 'out'. Check (run_mountain.sh): the label tables
of zone_fit_earthen_region<suffix>.txt equal those of the earthen_region run of heldout_rerun.py.
Usage: python -I -X utf8 mountain_scores_dump.py <suffix>   (data json named by EXPOSURE_DATA)"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
src = open(HERE / "heldout_rerun.py", encoding="utf-8").read()
anchor = 'say(f"heldout_rerun {JOB}: driver'
assert src.count(anchor) == 1
patch = ('if JOB == "earthen_region":\n'
         '    code = rep(code, \'code += open("zone_fit_earthen_region_tail.py", encoding="utf-8").read()\', '
         '"code += __import__(\'mountain_dump_tail\').tail()", DRV)\n')
src = src.replace(anchor, patch + anchor)
sys.argv = ["heldout_rerun.py", "earthen_region", "unused", sys.argv[1]]
exec(compile(src, "heldout_rerun.py (mountain_scores_dump)", "exec"), {"__name__": "__main__", "__file__": str(HERE / "heldout_rerun.py")})
