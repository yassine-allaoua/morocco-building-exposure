"""full_wrap.py - building attributes of the zone frame outlines: event_attributes.py with in-memory patches for the
combined outline layer (Google first, GBA elsewhere): point, strata and host GBA polygon from the keys table for Google rows (source
'gob'), n_bldg_100m without '-1' for Google rows (not a GBA point), and the GBA LoD1 height of the containing GBA polygon (host_key)
for Google rows. Usage: python -I -X utf8 full_wrap.py <keys.parquet> <out.parquet>   (data json named by EXPOSURE_DATA)"""
import sys
from pathlib import Path
NS = Path(__file__).resolve().parent; sys.path.insert(0, str(NS))
src = open(NS / "event_attributes.py", encoding="utf-8").read()
for a, b in [
    ('ST = pd.read_parquet(common.data_path("strata")); ST["id"] = ST.id.astype(str)',
     'ST = pd.read_parquet(sys.argv[1]).drop(columns="geometry"); ST["id"] = ST.id.astype(str)'),
    ('ST[["source", "id", "lon", "lat", "iso", "region", "urban", "mountain", "smod", "kapos"]]',
     'ST[["source", "id", "lon", "lat", "iso", "region", "urban", "mountain", "smod", "kapos", "host_key"]]'),
    ('F = pd.concat(rows, ignore_index=True).rename(columns={"region": "gba_region"})',
     'GOBF = pd.read_parquet(sys.argv[1], columns=["source", "id", "geometry"]).query("source == \'gob\'").assign(region="gob"); '
     'GOBF["id"] = GOBF.id.astype(str); F = pd.concat(rows + [GOBF[["source", "id", "region", "geometry"]]], ignore_index=True).rename(columns={"region": "gba_region"})'),
    ('need = set(G.source + G.id + G.gba_region.astype(str))',
     'G["_hk"] = np.where(G.source.values == "gob", G.host_key.fillna("").astype(str).values, (G.source + G.id + G.gba_region.astype(str)).values); need = set(G._hk)'),
    ('G["gba_height_m"] = (G.source + G.id + G.gba_region.astype(str)).map(H)', 'G["gba_height_m"] = G._hk.map(H)'),
    ('return_length=True) - 1', 'return_length=True) - (G.source.values != "gob")'),
    ('G.drop(columns=["geometry", "gba_region"]).to_parquet', 'G.drop(columns=["geometry", "gba_region", "_hk"]).to_parquet')]:
    assert src.count(a) == 1, a[:70]; src = src.replace(a, b)
sys.argv = ["event_attributes.py"] + sys.argv[1:3]
exec(compile(src, "event_attributes.py (full_wrap)", "exec"), {"__name__": "__main__"})
