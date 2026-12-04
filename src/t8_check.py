"""t8_check.py - checks of one Table 8 case placed by t8_place.py, every commune:
  R1 urban communes: no outline with a residential type (age file type not NR / NR_removed) has a frame area under 20 m2;
  R2 no apartment block with homes is under 50 m2 of floor per flat (floor = area x (whole storeys - shop floor); 3-flat blocks under
     150 m2 of floor counted apart);
  R3 census balance printed: census homes - homes placed against shanty homes not placed + homes without a place (+ pieces).
Writes <out>/t8_check_<case>.txt. Exit 1 if R1 or R2 fails.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 t8_check.py <case>"""
import os
import sys
import json
import time
from pathlib import Path
os.environ["NUMEXPR_MAX_THREADS"] = "1"
import numpy as np                  # noqa: E402
import pandas as pd                 # noqa: E402
pd.set_option("compute.use_numexpr", False)
pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t8_common_rules import *      # noqa: E402,F401,F403
from t8_common_rules import common, ISOS, NEWKEY, frame_case, frame_dir, place_dir, urban_isos   # noqa: E402
OUTD = Path(common.data_path("out"))
OUTD.mkdir(parents=True, exist_ok=True)

case = sys.argv[1]
fc = frame_case(case)
URB = urban_isos()
L = []
bad = 0


def say(s=""):
    print(s, flush=True)
    L.append(str(s))


say(f"t8_check.py case {case} ({time.strftime('%Y-%m-%d %H:%M:%S')})")
tot = dict(applied=0, excess=0, to_houses=0, not_placed=0)
for iso in ISOS:
    pf = place_dir(case) / iso
    assert (pf / "done.json").exists(), (case, iso)
    A = pd.read_parquet(pf / "age" / f"age_{iso}.parquet", columns=["source", "id", "type", "homes"])
    A["id"] = A.id.astype(str)
    P = pd.read_parquet(pf / "placement" / f"placement_{iso}.parquet", columns=["source", "id", "type", "homes", "storeys", "shop_floor"])
    P["id"] = P.id.astype(str)
    SM = json.loads((pf / "placement" / f"placement_{iso}_summary.json").read_text(encoding="utf-8"))
    F = pd.read_parquet(frame_dir(case, iso) / "exposure_final.parquet", columns=["source", "id", "area_m2"])
    F["id"] = F.id.astype(str)
    A = A.merge(F, on=["source", "id"], how="left", validate="1:1")
    assert A.area_m2.notna().all()
    small = int(((A.area_m2.values.astype(float) < 20.0) & ~A.type.isin(["NR", "NR_removed"]).values).sum())
    a = P[(P.type == "apt") & (P.homes > 0)].merge(F, on=["source", "id"], validate="1:1")
    fl = a.area_m2 * (np.round(a.storeys.astype(float)) - a.shop_floor.fillna(0).astype(float))
    m = fl / a.homes
    s3 = (fl < 150 - 1e-9) & (a.homes == 3)
    u = int(((m < 50 - 1e-9) & ~s3).sum())
    hm = SM.get(NEWKEY) or {}
    sh = SM.get("zone_shanty_rule") or {}
    left = (SM.get("census_homes") or 0) - int(A.homes.sum())
    acc = int(sh.get("shanty_homes_not_placed") or 0) + int(SM.get("homes_without_place") or 0) + int(SM.get("homes_without_place_pieces") or 0)
    r1 = (small == 0) if iso in URB else True
    r2 = u == 0
    bad += (not r1) + (not r2)
    if hm.get("applied"):
        tot["applied"] += 1
        for k in ("excess", "to_houses", "not_placed"):
            tot[k] += int(hm.get(k) or 0)
    say(f"  {iso} {'urban' if iso in URB else '     '}: R1 typed outlines under 20 m2 {small} {'ok' if r1 else 'FAIL' if iso in URB else '(not urban: no cut)'} | "
        f"R2 blocks {len(a)}, flats {int(a.homes.sum())}, under 50 m2 per flat {u} {'ok' if r2 else 'FAIL'}, smallest {float(m[~s3].min()) if (~s3).any() else float('nan'):.1f} m2, "
        f"3-flat blocks under 150 m2 {int(s3.sum())} | 50 m2 rule applied {hm.get('applied')}, excess {hm.get('excess')}, to houses {hm.get('to_houses')}, not placed {hm.get('not_placed')} | "
        f"R3 census - placed {left}, accounted {acc}{'' if left == acc else ' (differs)'}")
say(f"case {case}: 50 m2 rule applied in {tot['applied']} communes, excess {tot['excess']} = to houses {tot['to_houses']} + not placed {tot['not_placed']}")
say(f"t8_check {case}: {'PASSED' if bad == 0 else f'NOT passed ({bad})'}")
(OUTD / f"t8_check_{case}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
sys.exit(1 if bad else 0)
