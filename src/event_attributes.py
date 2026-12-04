"""event_attributes.py - per building (keys table: source, id): strata (GHS-SMOD, terrain class), area, GBA LoD1
height, GHS-OBAT use and epoch (nearest feature within 10 m), WSF evolution first year, buildings within 100 m, road distance (OSM),
distance to the nearest GHS-SMOD urban-centre cell, elevation (GLO-90), slope and relief (30 arc-second terrain grids) and the
RGPH 2014 rural-dwelling share of the commune. Run through full_wrap.py for the zone frame.
Usage: python -I -X utf8 event_attributes.py <keys.parquet> <out.parquet>   (data json named by EXPOSURE_DATA)"""
import glob, re, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, pyarrow.parquet as pq, shapely, rasterio, pyogrio
from rasterio.merge import merge
from pyproj import Transformer
from scipy.spatial import cKDTree
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
K = pd.read_parquet(sys.argv[1], columns=["source", "id"]); K["id"] = K.id.astype(str)
ST = pd.read_parquet(common.data_path("strata")); ST["id"] = ST.id.astype(str)
G = K.merge(ST[["source", "id", "lon", "lat", "iso", "region", "urban", "mountain", "smod", "kapos"]], on=["source", "id"], how="left"); del ST
assert G.lon.notna().all(); key = set(zip(G.source, G.id))
def ecef(lon, lat):
    lo, la = np.radians(lon), np.radians(lat); R = 6_371_000
    return np.c_[R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)]
rows = []
for b in pq.ParquetFile(common.data_path("gba_outlines")).iter_batches(batch_size=500_000, columns=["source", "id", "region", "geometry"]):
    d = b.to_pandas(); d["id"] = d.id.astype(str); m = [(s, i) in key for s, i in zip(d.source, d.id)]
    if any(m): rows.append(d[m])
F = pd.concat(rows, ignore_index=True).rename(columns={"region": "gba_region"}); F["geometry"] = shapely.from_wkb(F.geometry.values)
G = G.merge(F, on=["source", "id"], how="left"); assert G.geometry.notna().all(); G = gpd.GeoDataFrame(G, geometry="geometry", crs=4326)
for epsg, m in ((32629, G.lon < -6), (32630, G.lon >= -6)):
    if m.any(): G.loc[m, "area_m2"] = G[m].to_crs(epsg).geometry.area.values
print("footprints", len(G), flush=True)
need = set(G.source + G.id + G.gba_region.astype(str)); H = {}
pat = re.compile(r'"([^"]+)": \{"height": (-?[\d.eE+-]+), "var": (-?[\d.eE+-]+)\}')
for f in sorted(Path(common.data_path("gba_lod1_dir")).glob("*.json")):
    for mm in pat.finditer(f.read_text(encoding="utf-8")):
        if mm.group(1) in need: H[mm.group(1)] = float(mm.group(2))
G["gba_height_m"] = (G.source + G.id + G.gba_region.astype(str)).map(H); G.loc[G.gba_height_m < 0, "gba_height_m"] = np.nan
print("gba heights", int(G.gba_height_m.notna().sum()), flush=True)
# GHS-OBAT: same rule as build_attributes (candidates in a +-0.0003 deg box, nearest by degree distance x 111 km, <= 10 m;
# ties -> first in file order), vectorised with an STRtree over the zone's OBAT features
d = 0.0003; x0, y0, x1, y1 = G.lon.min() - d, G.lat.min() - d, G.lon.max() + d, G.lat.max() + d
O = pyogrio.read_dataframe(common.data_path("ghs_obat"), bbox=(x0, y0, x1, y1), columns=["height", "use", "epoch", "shapefactor"])
pts = shapely.points(G.lon.values, G.lat.values); tree = shapely.STRtree(O.geometry.values)
pi, oi = tree.query_nearest(pts, max_distance=10 / 111_000, all_matches=True)
dist = shapely.distance(pts[pi], O.geometry.values[oi]) * 111_000; ok = dist <= 10
best = pd.DataFrame({"p": pi[ok], "o": oi[ok], "d": dist[ok]}).sort_values(["p", "d", "o"]).drop_duplicates("p")
for c in ("use", "epoch"):
    v = np.full(len(G), np.nan); v[best.p.values] = O[c].values[best.o.values]; G[f"obat_{c}"] = v
print("obat matched", len(best), flush=True)
# WSF evolution: same tile rule, sampled per tile
G["wsf_first_year"] = np.nan
tk = (np.floor(G.lon / 2) * 2).astype(int).astype(str) + "_" + (np.floor(G.lat / 2) * 2).astype(int).astype(str)
for t, ix in G.groupby(tk).groups.items():
    p = Path(common.data_path("wsf_dir")) / f"WSFevolution_v1_{t}.tif"
    if not p.exists(): continue
    with rasterio.open(p) as r: v = np.array([s[0] for s in r.sample(list(zip(G.lon[ix], G.lat[ix])))], float)
    G.loc[ix, "wsf_first_year"] = np.where(v > 0, v, np.nan)
A = pd.read_parquet(common.data_path("strata"), columns=["lon", "lat"])
P = ecef(G.lon.values, G.lat.values); G["n_bldg_100m"] = cKDTree(ecef(A.lon.values, A.lat.values)).query_ball_point(P, 100, return_length=True) - 1; del A
R = pyogrio.read_dataframe(common.data_path("osm_roads"), columns=["highway"]).to_crs(3857)
pm = gpd.GeoSeries(gpd.points_from_xy(G.lon, G.lat), crs=4326).to_crs(3857); idx = shapely.STRtree(R.geometry.values).nearest(pm.values)
G["road_dist_m"] = shapely.distance(pm.values, R.geometry.values[idx]) * np.cos(np.radians(G.lat.values)); del R
tifs = glob.glob(str(Path(common.data_path("smod_dir")) / "*.tif")); sm, tr = merge([rasterio.open(t) for t in tifs]); rr, cc = np.where(sm[0] == 30)
x, y = rasterio.transform.xy(tr, rr, cc); lon30, lat30 = Transformer.from_crs(rasterio.open(tifs[0]).crs, 4326, always_xy=True).transform(np.asarray(x), np.asarray(y))
G["dist_urban_centre_m"] = cKDTree(ecef(np.asarray(lon30), np.asarray(lat30))).query(P)[0]
# elevation: first GLO-90 tile (sorted) containing the point, as sample_tiles()
G["elev_m"] = np.nan; left = np.ones(len(G), bool)
for t in sorted(glob.glob(str(Path(common.data_path("glo90_dir")) / "*.tif"))):
    with rasterio.open(t) as s:
        b = s.bounds; m = left & (G.lon.values >= b.left) & (G.lon.values < b.right) & (G.lat.values >= b.bottom) & (G.lat.values < b.top)
        if m.any(): G.loc[m, "elev_m"] = [float(v[0]) for v in s.sample(list(zip(G.lon.values[m], G.lat.values[m])))]; left &= ~m
T = np.load(common.data_path("terrain")); tr = rasterio.Affine(*T["transform"]); r_, c_ = rasterio.transform.rowcol(tr, G.lon.values, G.lat.values)
G["slope_deg_1km"] = T["slope"][np.asarray(r_), np.asarray(c_)].astype(float); G["relief_7km_m"] = T["relief"][np.asarray(r_), np.asarray(c_)].astype(float)
com = gpd.read_file(common.data_path("communes"))[["ISO", "nom_fr"]]; G = G.merge(com.rename(columns={"ISO": "iso", "nom_fr": "commune_name"}), on="iso", how="left")
rg = pd.read_csv(common.data_path("rgph2014_communes")); cn = com.nom_fr.value_counts(); rn = rg.commune_fr.value_counts(); uniq = set(cn[cn == 1].index) & set(rn[rn == 1].index)
G = G.join(rg[rg.commune_fr.isin(uniq)].set_index("commune_fr")[["rural_dwelling_norm"]].add_prefix("census_"), on="commune_name")
G.drop(columns=["geometry", "gba_region"]).to_parquet(sys.argv[2], index=False)
print("saved", sys.argv[2], len(G), "\ncoverage:\n" + G.drop(columns="geometry").notna().mean().round(3).to_string())
