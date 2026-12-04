"""mountain_dump_tail.py - the earthen-region tail (zone_fit_earthen_region_tail.py, used as it is) with one read-out added in
memory: the V2 current-stock P(ES) (stage 2 + NATIONAL prior shift, as 'V2 NATIONAL' for the labels) and the V2 building-ranking-model-
alone P(ES) of every residential bag row of the held-out zone-test fit, written to mountain_scores<suffix>.parquet in 'out'. Used to
stratify the draw of the mountain test and to score it (score_mountain.py)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
DUMP = '''_cols = [c for c in ("source", "id", "iso", "prov", "kind", "lon", "lat") if c in A.columns]
_O = A.iloc[_MD["row"]][_cols].reset_index(drop=True)
_O["commune"] = [str(CI[i]) for i in _MD["ci"]]; _O["p_nat"] = _MD["p_nat"]; _O["p_s2"] = _MD["p_s2"]
_O.to_parquet(Path(common.data_path("out")) / f"mountain_scores{SUF_}.parquet", index=False)
say(f"MOUNTAIN DUMP: {len(_O):,} residential bag rows; columns {list(_O.columns)}; held-out provinces {sorted(HO)}")
'''
def tail():
    t = open(HERE / "zone_fit_earthen_region_tail.py", encoding="utf-8").read()
    a = '    PV[f"{v} STAGE 2 ALONE"] = sm(ZL)[:, 0]\n'
    assert t.count(a) == 1, "anchor 1"
    t = t.replace(a, a + '    if v == "V2": _MD = {"row": rR.copy(), "ci": ciR.copy(), "p_nat": sm(Z2 + a[ciR])[:, 0], "p_s2": sm(Z2)[:, 0]}\n')
    b = 'pickle.dump(MODELS, open(Path(common.data_path("out")) / f"zone_fit_models{SUF_}.pkl", "wb"))\n'
    assert t.count(b) == 1, "anchor 2"
    return t.replace(b, b + DUMP)
