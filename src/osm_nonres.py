"""osm_nonres.py - OpenStreetMap polygons with a non-residential tag: multipolygons of the OSM extract for Morocco
(osm_pbf) whose tag is in the fixed list TAGS (first matching key: building, amenity, landuse, aeroway, leisure); table O (osm_tag,
geometry, EPSG:4326). Executed by zone_mask.py to build the non-residential mask. Data (c) OpenStreetMap contributors, ODbL."""
import os, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, pyogrio
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
PBF = common.data_path("osm_pbf"); OUT = []
def say(s=""): print(s, flush=True); OUT.append(str(s))
TAGS = {
    "building": ["industrial", "warehouse", "commercial", "retail", "office", "supermarket", "kiosk", "hotel", "school", "university", "college",
                 "kindergarten", "hospital", "public", "civic", "government", "mosque", "church", "chapel", "cathedral", "religious", "synagogue",
                 "train_station", "transportation", "hangar", "greenhouse", "farm_auxiliary", "barn", "stable", "cowshed", "shed", "garage", "garages",
                 "parking", "service", "sports_hall", "stadium", "grandstand", "fire_station", "military", "factory", "manufacture", "storage_tank",
                 "silo", "toilets", "ruins"],
    "amenity": ["school", "university", "college", "kindergarten", "hospital", "clinic", "place_of_worship", "townhall", "police", "fire_station",
                "courthouse", "prison", "post_office", "bank", "marketplace", "bus_station", "fuel", "parking", "community_centre", "library", "theatre",
                "cinema"],
    "landuse": ["industrial", "commercial", "retail", "military", "railway", "greenhouse_horticulture", "landfill", "quarry", "cemetery", "religious",
                "garages"],
    "leisure": ["stadium", "sports_centre", "pitch"]}
q = lambda v: ", ".join("'" + x + "'" for x in v)
where = " OR ".join([f"{k} IN ({q(v)})" for k, v in TAGS.items()] + ["aeroway IS NOT NULL"])
O = pyogrio.read_dataframe(PBF, layer="multipolygons", columns=["osm_id", "osm_way_id", "building", "amenity", "landuse", "aeroway", "leisure"], where=where)
O = O[O.geometry.notna()].copy(); O["geometry"] = O.geometry.make_valid()
def tag(r):   # first matching key in this order: building, amenity, landuse, aeroway, leisure
    for k in ("building", "amenity", "landuse"):
        if isinstance(r[k], str) and r[k] in TAGS[k]: return f"{k}={r[k]}"
    if isinstance(r["aeroway"], str): return f"aeroway={r['aeroway']}"
    if isinstance(r["leisure"], str) and r["leisure"] in TAGS["leisure"]: return f"leisure={r['leisure']}"
    return None
O["osm_tag"] = O.apply(tag, axis=1); O = O[O.osm_tag.notna()].reset_index(drop=True)
say(f"OSM multipolygons with a listed non-residential tag: {len(O):,}; by key {O.osm_tag.str.split('=').str[0].value_counts().to_dict()}")
