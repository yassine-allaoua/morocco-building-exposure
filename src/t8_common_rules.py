"""t8_common_rules.py - data paths and placement switches of the Table 8 runs (t8_place.py, t8_check.py, t8_table.py).
Data keys (EXPOSURE_DATA json): table8_frame (folder of a case's frame of one commune, {case} and {iso}: exposure_final.parquet,
occupancy_sys.parquet), table8_heights (folder of a case's heights, {case}: heights_<iso>.parquet, storey_params.json), table8_place
(output folder of a case's placement, {case}: <iso>/placement, <iso>/age, done.json).
Switches of every commune of every case: ZONE_MIN50_HARD=1; ZONE_MIN_AREA=20 in the urban communes (census type of the base frame).
For the 14 demonstration communes these are the switches of zone_settings.py."""
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common                       # noqa: E402
from t8_common import *            # noqa: E402,F401,F403
from t8_common import ZS, DEMO14, ISOS, frame_case   # noqa: E402

common.set_data(os.environ["EXPOSURE_DATA"])
POP = ("ZONE_OSM_STOREYS", "ZONE_TALL_OVERRIDE", "ZONE_ANNEX_HOST", "ZONE_MIN_AREA", "ZONE_MIN_AREA_KEYS", "ZONE_VILLA_HPV", "ZONE_MIN50_HARD")


def frame_dir(case, iso):
    """frame folder of one commune for a case (the base frame for sfr)"""
    return Path(common.data_path("table8_frame", case=frame_case(case), iso=iso))


def heights_dir(case):
    return Path(common.data_path("table8_heights", case=frame_case(case)))


def place_dir(case):
    return Path(common.data_path("table8_place", case=case))


def urban_isos():
    """census type urban among the 15 (frame column census_type of the base case); for the demonstration communes the list equals
    the ZONE_MIN_AREA=20 communes of zone_settings.py"""
    U = [i for i in ISOS if str(pd.read_parquet(frame_dir("base", i) / "exposure_final.parquet", columns=["census_type"]).census_type.iloc[0]) == "urban"]
    assert set(U) & set(DEMO14) == set(DEMO14) & ZS.MIN_AREA_20 and len(U) == 5, U
    return U


def switches(iso, urb):
    """environment switches of one commune in every Table 8 case"""
    sw = {"ZONE_MIN50_HARD": "1"}
    if iso in urb:
        sw["ZONE_MIN_AREA"] = "20"
    if iso in ZS.DEMONSTRATION:
        assert sw == ZS.switches(iso), (iso, sw)
    return sw
