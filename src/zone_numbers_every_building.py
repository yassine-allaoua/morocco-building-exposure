"""zone_numbers_every_building.py - READ-ONLY on every input. The numbers of Table 7 and the GEM comparison counted on every placed
building of the 961 communes of the study zone: the 947 zone communes (zone placement output folder, key zone_place_out: <iso>/age,
<iso>/placement; zone frame, key zone_frame) + the 14 demonstration communes (base case of the Table 8 runs: keys table8_place and
table8_frame, case base).
Per commune (one row of the csv), read commune by commune:
  buildings on two bases: T = every outline with a residential type (PS, CH, villa, apt, MK, AV0; NR and NR_removed out), H = those
  with at least one home;
  census classes ES (PS) / concrete house (CH) / apartment or villa (villa, apt, AV0) / makeshift and other (MK); wall groups
  ES / concrete and block (CH, villa, apt, AV0) / other (MK); whole storeys 1 / 2 / 3 / 4-7 / > 7 (all, ES, concrete);
  W = the outlines of basis T, each counted with its residential weight n_res_bld (the weighted count of buildings);
  code level CDN / CDL / CDM of the concrete buildings with homes (a building without homes has no code level in the outputs),
  main rule and the column code_level_sensitivity; homes by type; census units (frame: commune_census_units = all rural households
  + urban dwellings; census targets file, key census_targets: n_rural + n_urban), homes placed, homes without a place, shanty homes
  not placed;
  frame quantities for reference (before placement): sum of n_res_bld and of n_res_bld x class probability (all outlines; outlines
  not removed by the placement), and dwellings before the count = sum of n_res_bld x dw_070 (occupancy_sys), with the unweighted sum
  beside it.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 zone_numbers_every_building.py test=MA-..,MA-..   (check lines + test csv)
       EXPOSURE_DATA=<json> python -I -X utf8 zone_numbers_every_building.py                    (all 961: <out>/zone_numbers_every_building_<stamp>_communes.csv)"""
import os, sys, json, time
os.environ["NUMEXPR_MAX_THREADS"] = "1"
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False); pd.set_option("display.width", 250)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common  # noqa: E402
import zone_settings as ZS  # noqa: E402
from t8_common import DEMO14, SIDI  # noqa: E402
common.set_data(os.environ["EXPOSURE_DATA"]); OUTD = Path(common.data_path("out")); OUTD.mkdir(parents=True, exist_ok=True)
KW = dict(a.split("=", 1) for a in sys.argv[1:]); assert set(KW) <= {"test"}; TS = time.strftime("%Y%m%d_%H%M%S")
ZONE = sorted(ZS.ZONE_COMMUNES); assert len(ZONE) == 947 and SIDI in ZONE and not set(DEMO14) & set(ZONE)
TG = pd.read_csv(common.data_path("census_targets")).set_index("iso"); UT = TG.n_rural.fillna(0) + TG.n_urban.fillna(0)
TYPES = ["PS", "CH", "villa", "apt", "MK", "AV0"]; GRP = {"PS": "ES", "CH": "CC", "villa": "CC", "apt": "CC", "AV0": "CC", "MK": "OT"}
CEN = {"PS": "PS", "CH": "CH", "villa": "AV", "apt": "AV", "AV0": "AV", "MK": "MK"}; BINS = ["1", "2", "3", "4-7", ">7"]; Q = ["qPS", "qCH", "qAV", "qMK"]
ISOS = ZONE + sorted(DEMO14); assert len(ISOS) == 961


def where(iso):
    """placement folder, frame folder and source of one commune"""
    if iso in DEMO14:
        return Path(common.data_path("table8_place", case="base")) / iso, Path(common.data_path("table8_frame", case="base", iso=iso)), "demonstration"
    return Path(common.data_path("zone_place_out")) / iso, Path(common.data_path("zone_frame", iso=iso)), "zone"


def commune(iso, check=False):
    pf, ff, ver = where(iso)
    A = pd.read_parquet(pf / "age" / f"age_{iso}.parquet", columns=["source", "id", "type", "homes", "storeys", "code_level", "code_level_sensitivity"])
    A["id"] = A.id.astype(str); assert not A.duplicated(["source", "id"]).any() and set(A.type.unique()) <= set(TYPES) | {"NR", "NR_removed"}, (iso, set(A.type.unique()))
    SM = json.loads((pf / "placement" / f"placement_{iso}_summary.json").read_text(encoding="utf-8"))
    F = pd.read_parquet(ff / "exposure_final.parquet", columns=["source", "id", "census_type", "n_res_bld", *Q, "units", "commune_census_units"]); F["id"] = F.id.astype(str)
    O = pd.read_parquet(ff / "occupancy_sys.parquet", columns=["source", "id", "dw_070", "n_res_bld"]); O["id"] = O.id.astype(str)
    assert len(A) == len(F) == len(O), (iso, len(A), len(F), len(O))
    J = F.merge(A[["source", "id", "type"]], on=["source", "id"], how="left", validate="1:1").merge(
        O.rename(columns={"n_res_bld": "n_res_o"}), on=["source", "id"], how="left", validate="1:1")
    assert J.type.notna().all() and J.dw_070.notna().all() and np.allclose(J.n_res_bld, J.n_res_o), iso
    kept = (J.type != "NR_removed").values; w = J.n_res_bld.values.astype(float)
    sh = SM.get("zone_shanty_rule") or {}
    r = dict(iso=iso, region=iso[:5], ctype=str(F.census_type.iloc[0]), version=ver, outlines=len(A),
             census_units_frame=int(F.commune_census_units.iloc[0]), census_units_targets=float(UT[iso]), census_homes=SM.get("census_homes"),
             homes_placed=int(A.homes.sum()), homes_without_place=SM.get("homes_without_place"), homes_without_place_pieces=SM.get("homes_without_place_pieces", 0),
             shanty_homes_not_placed=sh.get("shanty_homes_not_placed", 0),
             n_NR=int((A.type == "NR").sum()), n_NR_removed=int((A.type == "NR_removed").sum()),
             nres_all=float(w.sum()), nres_kept=float(w[kept].sum()), units_frame=int(F.units.sum()),
             dwb_w=float((w * J.dw_070.values).sum()), dwb=float(J.dw_070.sum()))
    for j, q in enumerate(Q): r[f"nres_{q}_all"] = float((w * J[q].values).sum()); r[f"nres_{q}_kept"] = float((w * J[q].values)[kept].sum())
    B = A[A.type.isin(TYPES)].copy(); assert B.storeys.notna().all() and (A.homes[~A.type.isin(TYPES)] == 0).all(), iso
    s = np.round(B.storeys.values).astype(int); assert (s >= 1).all(), iso
    B["sb"] = np.select([s == 1, s == 2, s == 3, s <= 7], ["1", "2", "3", "4-7"], ">7"); B["g"] = B.type.map(GRP)
    B = B.merge(J[["source", "id", "n_res_bld"]], on=["source", "id"], how="left", validate="1:1"); assert B.n_res_bld.notna().all(), iso
    # houses: placement.py lets an outline of 150 m2 or more stand for several houses (column houses_per_outline of the placement file)
    PH = pd.read_parquet(pf / "placement" / f"placement_{iso}.parquet", columns=["source", "id", "houses_per_outline"]); PH["id"] = PH.id.astype(str)
    B = B.merge(PH, on=["source", "id"], how="left", validate="1:1"); assert B.houses_per_outline.notna().all() and (B.houses_per_outline >= 1).all(), iso
    r["houses_T"] = int(B.houses_per_outline.sum()); r["houses_H"] = int(B.houses_per_outline[B.homes > 0].sum())
    for t in TYPES: r[f"houses_T_{t}"] = int(B.houses_per_outline[B.type == t].sum()); r[f"houses_H_{t}"] = int(B.houses_per_outline[(B.type == t) & (B.homes > 0)].sum())
    for b, D in (("T", B), ("H", B[B.homes > 0])):
        r[f"n_{b}"] = len(D)
        for t in TYPES: r[f"n_{b}_{t}"] = int((D.type == t).sum())
        for g in ("ALL", "ES", "CC", "OT"):
            d = D if g == "ALL" else D[D.g == g]
            for k in BINS: r[f"st_{b}_{g}_{k}"] = int((d.sb == k).sum())
    # basis W: the outlines of basis T, each counted with its residential weight n_res_bld
    r["n_W"] = float(B.n_res_bld.sum())
    for t in TYPES: r[f"n_W_{t}"] = float(B.n_res_bld[B.type == t].sum())
    for g in ("ALL", "ES", "CC", "OT"):
        d = B if g == "ALL" else B[B.g == g]
        for k in BINS: r[f"st_W_{g}_{k}"] = float(d.n_res_bld[d.sb == k].sum())
    for t in TYPES: r[f"homes_{t}"] = int(B.homes[B.type == t].sum())
    # homes by the whole storeys of their building (all, ES, concrete and block, other)
    for g in ("ALL", "ES", "CC", "OT"):
        d = B if g == "ALL" else B[B.g == g]
        for k in BINS: r[f"homes_st_{g}_{k}"] = int(d.homes[d.sb == k].sum())
    C = B[(B.g == "CC") & (B.homes > 0)]; r["n_T_CC_nohomes"] = int(((B.g == "CC") & (B.homes == 0)).sum())
    for col, tag in (("code_level", "main"), ("code_level_sensitivity", "sens")):
        assert set(C[col].unique()) <= {"CDN", "CDL", "CDM"}, (iso, set(C[col].unique()))
        for k in ("CDN", "CDL", "CDM"): r[f"code_{tag}_bld_{k}"] = int((C[col] == k).sum()); r[f"code_{tag}_homes_{k}"] = int(C.homes[C[col] == k].sum())
    if check:
        P = pd.read_parquet(pf / "placement" / f"placement_{iso}.parquet", columns=["source", "id", "type", "homes", "storeys"]); P["id"] = P.id.astype(str)
        m = A.merge(P, on=["source", "id"], how="left", suffixes=("", "_p"), indicator=True); bo = (m._merge == "both").values
        c = dict(iso=iso, version=ver, age_rows=len(A), placement_rows=len(P), age_only_types=m.type[~bo].value_counts().to_dict(),
                 type_diff=int((m.type != m.type_p)[bo].sum()), homes_diff=int((m.homes != m.homes_p)[bo].sum()), storeys_diff=int((m.storeys != m.storeys_p)[bo].sum()),
                 homes_placed_summary=SM.get("homes_placed"), homes_placed_counted=r["homes_placed"], census_homes=SM.get("census_homes"),
                 census_villa_homes=SM.get("census_villa_homes"), homes_on_villas=r["homes_villa"], census_apartment_homes=SM.get("census_apartment_homes"),
                 homes_on_apartments=r["homes_apt"], census_units_frame=r["census_units_frame"], units_frame=r["units_frame"],
                 census_minus_placed=(SM.get("census_homes") or 0) - r["homes_placed"],
                 shanty_not_placed_plus_without_place=(r["shanty_homes_not_placed"] or 0) + (SM.get("homes_without_place") or 0))
        c["ok"] = bool(c["type_diff"] == 0 and c["homes_diff"] == 0 and c["storeys_diff"] == 0 and c["homes_placed_summary"] == c["homes_placed_counted"]
                       and set(c["age_only_types"]) <= {"NR_removed"} and c["census_units_frame"] == c["units_frame"])
        return r, c
    return r


if "test" in KW:
    rows, L = [], []
    for iso in KW["test"].split(","):
        r, c = commune(iso, check=True); rows.append(r); L.append(json.dumps(c, default=str)); print(L[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUTD / f"zone_numbers_test_{TS}.csv", index=False)
    (OUTD / f"zone_numbers_test_{TS}.txt").write_text("\n".join(L) + "\n", encoding="utf-8"); sys.exit(0)

t0 = time.time(); rows = []
for n, iso in enumerate(ISOS):
    rows.append(commune(iso))
    if n % 100 == 0: print(n, iso, f"{time.time() - t0:.0f}s", flush=True)
D = pd.DataFrame(rows); fc = OUTD / f"zone_numbers_every_building_{TS}_communes.csv"; D.to_csv(fc, index=False); print("written", fc, f"{time.time() - t0:.0f}s", flush=True)
