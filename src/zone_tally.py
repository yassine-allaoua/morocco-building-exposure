"""zone_tally.py - one pass over the age files of the 961 communes of the study zone (final placement: the 947 zone communes, key
zone_place_out, <iso>/age; the 14 demonstration communes, base case of the Table 8 runs, key table8_place), for the Online Resources:
homes and buildings with homes by type, age group, code level and storeys (the parts of the code-level shares; the counts of the code
rule; the classes by wall group, code level and storeys; storeys by type in the demonstration communes). Read only on its inputs.
Base = homes (and the outlines that hold them).
Checks: per commune, the homes of the age file equal homes_placed and, by type, homes_PS / homes_CH / homes_villa / homes_apt /
homes_MK / homes_AV0, and the homes by code level equal code_main_homes_CDN / CDL / CDM of the per-commune file of
zone_numbers_every_building.py (key zone_numbers_communes); zone homes 7,114,032.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 zone_tally.py <tag>  ->  <out>/zone_tally_<tag>.csv (+ _demo14_<tag>.csv, the 14 communes alone)"""
import os, sys
os.environ["NUMEXPR_MAX_THREADS"] = "1"
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common  # noqa: E402
import zone_settings as ZS  # noqa: E402
common.set_data(os.environ["EXPOSURE_DATA"]); OUTD = Path(common.data_path("out")); OUTD.mkdir(parents=True, exist_ok=True)
tag = sys.argv[1]
ZP, T8 = Path(common.data_path("zone_place_out")), Path(common.data_path("table8_place", case="base"))
M = pd.DataFrame([dict(iso=i, current_folder=str(ZP / i), demo=False) for i in sorted(ZS.ZONE_COMMUNES)] + [dict(iso=i, current_folder=str(T8 / i), demo=True) for i in sorted(ZS.DEMONSTRATION)])
assert len(M) == 961 and M.iso.is_unique, len(M)
C = pd.read_csv(common.data_path("zone_numbers_communes")).set_index("iso")
assert len(C) == 961 and set(C.index) == set(M.iso)
KEYS = ["type", "age_group", "code_level", "storeys", "small_project", "medina"]
parts = []; bad = []
for r in M.itertuples():
    A = pd.read_parquet(os.path.join(r.current_folder, "age", f"age_{r.iso}.parquet"), columns=["type", "homes", "storeys", "code_level", "age_group", "small_project", "medina"])
    A["homes"] = A.homes.fillna(0).astype(int); H = A[A.homes > 0].copy()
    c = C.loc[r.iso]
    chk = [("homes_placed", int(H.homes.sum()))] + [(f"homes_{t}", int(H.homes[H.type == t].sum())) for t in ("PS", "CH", "villa", "apt", "MK", "AV0")] + \
          [(f"code_main_homes_{k}", int(H.homes[(H.code_level == k) & H.type.isin(["CH", "villa", "apt"])].sum())) for k in ("CDN", "CDL", "CDM")]   # concrete buildings only
    for col, v in chk:
        if int(round(float(c[col]))) != v: bad.append((r.iso, col, float(c[col]), v))
    H["storeys"] = H.storeys.fillna(-1).astype(int); H["age_group"] = H.age_group.fillna("").astype(str); H["code_level"] = H.code_level.fillna("").astype(str)
    g = H.groupby(KEYS, dropna=False).agg(outlines_with_homes=("homes", "size"), homes=("homes", "sum")).reset_index()
    g["demo"] = r.demo; g["census_type"] = c["census_type"] if "census_type" in C.columns else ""
    parts.append(g)
assert not bad, bad[:10]
T = pd.concat(parts, ignore_index=True)
assert int(T.homes.sum()) == 7114032, int(T.homes.sum())
out = T.groupby(["census_type"] + KEYS, dropna=False)[["outlines_with_homes", "homes"]].sum().reset_index().sort_values(["census_type"] + KEYS).reset_index(drop=True)
out.to_csv(OUTD / f"zone_tally_{tag}.csv", index=False, lineterminator="\n")
d = T[T.demo].groupby(KEYS, dropna=False)[["outlines_with_homes", "homes"]].sum().reset_index().sort_values(KEYS).reset_index(drop=True)
d.to_csv(OUTD / f"zone_tally_demo14_{tag}.csv", index=False, lineterminator="\n")
cc = T[T.type.isin(["CH", "villa", "apt"])]; s = cc.groupby("code_level").homes.sum(); tot = int(s.sum())
print(tag, "communes 961; checks passed (homes by commune, by type, by code level); zone homes", f"{int(T.homes.sum()):,}",
      "| homes in concrete buildings", f"{tot:,}", {k: f"{100 * int(v) / tot:.1f} %" for k, v in s.items()}, "| demo14 homes", f"{int(d.homes.sum()):,}")
