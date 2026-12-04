"""national_census_units.py - census units of every commune with a census row (census_targets), counted two ways: as the placement
counts them (zone_lib.census_units: all rural households of the douars table + urban dwellings for rural and mixed communes, urban
dwellings for urban communes) and as the census targets file (n_rural + n_urban); in_zone = one of the 961 communes of the study zone
(zone_settings.py). Read by zone_numbers_table7.py (key national_census_units) for the zone's homes as a share of Morocco's census units.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 national_census_units.py  ->  <out>/national_census_units.csv"""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
from pathlib import Path
import pandas as pd
import zone_lib as ZL
import zone_settings as ZS

T = ZL.census_T()
ZONE = set(ZS.ZONE_COMMUNES) | set(ZS.DEMONSTRATION)
N = pd.DataFrame({"units_placement": [ZL.census_units(T, i) for i in T.index], "units_targets": T.U.astype(float).values,
                  "in_zone": [i in ZONE for i in T.index]}, index=T.index.rename(None))
assert int(N.in_zone.sum()) == len(ZONE) == 961, int(N.in_zone.sum())
out = Path(common.data_path("out")) / "national_census_units.csv"
N.to_csv(out)
print(f"{len(N)} communes with a census row; units (placement) {N.units_placement.sum():,.0f}; zone {int(N.in_zone.sum())} -> {out}")
