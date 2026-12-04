"""zone_mask.py - non-residential mask input of zone_place.py (placement.load -> placement_inputs.nonres_mask): per commune
the outlines of the every-building product that nonres_mask reads = kinds 0 (GBA outline, not split), 1 (Google-only outline), 3 (piece
= Google footprint of a split GBA outline) with rs = rint(1000 x residential weight) = 0. Rules:
  frame    GBA frame polygons = strata area_m2 >= 10, region set (outline from gba_outlines, first copy); k = Google conf >= 0.70,
           area >= 10 m2 (sorted lon, lat, area, plus code; first of each lon, lat, area) centroids within the polygon (EPSG:32629);
           k >= 2 -> pieces (one Google footprint each, ranked by area); k <= 1 -> kind 0. Google-only = centroid in a commune
           (communes buffer(0), within, first match) and within no national frame polygon.
  swap     Google-only G vs the pool of frame polygons (both EPSG:32629, buffer(0)): fG = area(G inside the union of the polygons it
           overlaps) / area(G), clipped to [0, 1]; P = largest overlap; fG > 0.10 and k(P) = 0 -> P removed (kind 5, not in the mask).
  weights  kind 0: weight 0 when GHS-OBAT use = 2 (nearest feature <= 10 m of the strata point), OSM non-residential (strata point
           within a tagged multipolygon, osm_nonres.py), or SMOD < 21 and attribute area > 1,000 m2 (outline area in EPSG:32629 west
           of 6 W, 32630 east). Kinds 1 and 3: (OBAT use != 2) x f x s, OBAT at the Google point (kind 1) or at the parent's strata
           point (kind 3); f = 0 when the Google point is within a tagged OSM multipolygon; s = home score (the frozen fits; isolated10
           against every Google >= 0.70 polygon (copies kept) + the frame polygons holding no Google >= 0.70 centroid; dispersed =
           SMOD 10-12 at the Google point (kind 1) or the parent's strata SMOD (kind 3); urban = census type of the commune).
           s is computed only where it can round to 0: s falls with dispersed and with isolated10 (negative coefficients, asserted),
           so a row whose s with both flags on rounds to >= 1/1000 never has rs = 0.
  geometry make_valid when invalid, polygons only.
Tiles of 0.25 degree; a row belongs to the tile of its own point (pieces: the parent's strata point). Per tile: frame polygons with
their strata point within BUF of the core (0.02 deg = 1,800 m east-west at 36 N) + the polygons wider than BIG_CUT = 800 m that touch
that box (kept apart, read by every tile they touch); Google records (points and outlines) within 2 x BUF, widened to hold every frame
polygon read. CHECK EXT: Google outlines < EXT_MAX = 850 m across (bounding-box diagonal; the widest zone outline is 809 m).
CHECK REACH: every scored outline lies NBX = 0.01 deg (> 810 m) inside the BUF box, so every frame polygon within 10 m of it is read.
Modes:
  cache   one pass over the inputs into tile buckets under <out>/product/cache/: Google Open Buildings conf >= 0.70, area >= 10 m2
          (google_buildings_csv; duckdb, partitioned by tile: point, area, plus code, WKT); national frame polygons (strata point,
          iso, SMOD, outline WKB; file order kept); OSM tagged polygons (osm_nonres.py).
  zone    every zone commune outside the 14 labelled communes (zone_settings.py; Tanger-Assilah is not in the zone, the guard
          stays). Pass B per tile (resumable: a tile with its json is done; a failed tile is recorded and skipped), pass C per commune
          once every tile it needs (its own + the 8 around them: swaps reach across a tile edge) is done -> product_<iso>.parquet
          (GeoParquet EPSG:4326: ci, k, rs, source, id, rank, pc, why, geometry; only rs = 0 rows of kinds 0 / 1 / 3) +
          product_communes.json {iso: {"ci": n}}. Pool and swap triggers = every zone commune, commune borders included. Workers:
          part=i nparts=N run pass B on the tiles[i::N] only (own log), then the plain run makes pass C. Google-only rows (kind 1)
          carry the frame's ids: a repeated plus code gets zone_lib.unique_google_ids's id~2, read from the zone key files
          (<out>/product/google_repeated_ids.csv); the product's readers use ci, k, rs, geometry only.
Needs: frozen (home-score fits), mode=cache done. Data json named by EXPOSURE_DATA.
Usage: python -I -X utf8 zone_mask.py mode=cache
       python -I -X utf8 zone_mask.py mode=zone [regions=MA-04,...] [isos=MA-..,MA-..] [limit=<tiles>] [part=i nparts=N]"""
import sys, json, time, glob, math, os, shutil, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, shapely, pyarrow.parquet as pq
from pyproj import Transformer
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore")
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import zone_lib as ZL
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
import zone_settings as ZS
ZR = Path(common.data_path("out")); KEYS = Path(common.data_path("zone_keys_dir")); PR = ZR / "product"; CA = PR / "cache"; TD = PR / "tiles"
PR.mkdir(parents=True, exist_ok=True)
GOB = Path(common.data_path("google_buildings_csv")).as_posix()
OBAT_GPKG = common.data_path("ghs_obat")
FROZEN = Path(common.data_path("frozen"))
COLS = """columns={'latitude':'DOUBLE','longitude':'DOUBLE','area_in_meters':'DOUBLE','confidence':'DOUBLE','geometry':'VARCHAR',
    'full_plus_code':'VARCHAR','last_detection_date':'VARCHAR'}"""
TS, BUF, EXT_MAX, NBX = 0.25, 0.02, 850.0, 0.01
BIG_CUT = 800.0     # frame polygons wider than this also go to cache/gba_big (any cut <= EXT_MAX is safe)
assert BIG_CUT <= EXT_MAX
_M36 = 111_320 * math.cos(math.radians(36.0))     # metres per degree of longitude at 36 N (the north edge of the zone: the narrowest)
assert 2 * EXT_MAX + 10 < BUF * _M36 and BUF * _M36 + EXT_MAX < 2 * BUF * _M36, "border too narrow for EXT_MAX"
assert EXT_MAX + 10 < NBX * _M36 and EXT_MAX / _M36 + NBX <= BUF, "NBX must hold a 10 m neighbour's strata point and fit in the border"
KW = dict(a.split("=", 1) for a in sys.argv[1:])
assert set(KW) <= {"mode", "regions", "isos", "limit", "part", "nparts"} and KW.get("mode") in ("cache", "zone"), KW
MODE = KW["mode"]; key = ["source", "id"]
WORKER = "part" in KW; assert WORKER == ("nparts" in KW) and (not WORKER or MODE == "zone"), KW
PART, NPARTS = (int(KW["part"]), int(KW["nparts"])) if WORKER else (0, 1); assert 0 <= PART < NPARTS
LOGN = f"zone_mask_{MODE}" + (f"_part{PART}" if WORKER else "")
L = []; t0 = time.time()
def say(s=""):
    print(s, flush=True); L.append(str(s)); (PR / f"{LOGN}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
def mins(): return f"({(time.time() - t0) / 60:.1f} min)"
T29 = Transformer.from_crs(4326, 32629, always_xy=True); T30 = Transformer.from_crs(4326, 32630, always_xy=True)
def proj(g, T):
    g = np.asarray(g, dtype=object)
    return g if len(g) == 0 else shapely.transform(g, lambda xy: np.c_[T.transform(xy[:, 0], xy[:, 1])])
def clean(gg):
    """valid polygon / multipolygon only"""
    gg = shapely.make_valid(gg) if not gg.is_valid else gg
    if gg.geom_type == "Polygon":
        return gg
    ps = [p for p in getattr(gg, "geoms", []) if p.geom_type == "Polygon"]
    return shapely.MultiPolygon(ps) if len(ps) != 1 else ps[0]
def tidx(lon, lat):
    return np.floor(np.asarray(lon, float) / TS).astype(np.int64), np.floor(np.asarray(lat, float) / TS).astype(np.int64)
def tanger(iso): return "-511-" in str(iso)
def inset(a, s):
    """membership by hashing (np.isin sorts object arrays and fails on a mix of str and NaN: points outside every commune)"""
    return pd.Series(np.asarray(a, dtype=object)).isin(s).values if len(a) else np.zeros(0, bool)
def why(n, *pairs):
    out = np.full(n, "", dtype=object)
    for name, m in pairs:
        out = np.where(m, np.where(out == "", name, out + "+" + name), out)
    return out
ZONE = set(ZS.ZONE_COMMUNES) | set(ZS.DEMONSTRATION); assert len(ZONE) == 961
C15 = sorted(ZS.DEMONSTRATION); assert len(C15) == 14   # the labelled communes of the zone (the 15th is outside it)
say(f"zone_mask.py mode={MODE} {time.strftime('%Y-%m-%d %H:%M:%S')}; zone communes {len(ZONE)}, the 14 labelled {C15}")

# =====================================================================================================================================
if MODE == "cache":
    import duckdb
    assert not (CA / "cache_done.json").exists(), f"{CA / 'cache_done.json'} exists: the cache is built (a new cache goes to a new folder)"
    CA.mkdir(parents=True, exist_ok=True); info = {}
    # ---- (1) Google HDX conf >= 0.70, area >= 10 m2, partitioned by tile
    gdir = CA / "google"
    if (CA / "google_done.json").exists():
        info["google"] = json.loads((CA / "google_done.json").read_text())["rows"]
    else:
        assert not gdir.exists(), f"{gdir} exists without google_done.json: look at it and remove it by hand (no overwrite here)"
        con = duckdb.connect(); con.sql("SET threads=4"); con.sql("SET memory_limit='3GB'")
        con.sql(f"SET temp_directory='{(ZR / 'duckdb_tmp').as_posix()}'")
        n = con.execute(f"""COPY (select longitude as lon, latitude as lat, area_in_meters as area, full_plus_code as pc, geometry as wkt,
            cast(floor(longitude / {TS}) as bigint) as tx, cast(floor(latitude / {TS}) as bigint) as ty
            from read_csv('{GOB}', header=true, delim=',', quote='"', {COLS}) where area_in_meters >= 10 and confidence >= 0.70)
            TO '{gdir.as_posix()}' (FORMAT parquet, PARTITION_BY (tx, ty))""").fetchone()[0]
        nb = con.execute(f"select count(*) from read_parquet('{gdir.as_posix()}/*/*/*.parquet')").fetchone()[0]; con.close()
        assert n == nb, ("Google rows written vs read back", n, nb)
        (CA / "google_done.json").write_text(json.dumps(dict(rows=int(n), made=time.strftime("%Y-%m-%d %H:%M:%S"))))
        info["google"] = int(n)
    say(f"Google conf >= 0.70, area >= 10 m2: {info['google']:,} rows in tile partitions (zone keys: 9,833,275) {mins()}")
    # ---- (2) national frame polygons with their strata point, by tile; wider than BIG_CUT also in gba_big
    bdir, bgdir = CA / "gba", CA / "gba_big"
    if (CA / "gba_done.json").exists():
        info.update(json.loads((CA / "gba_done.json").read_text()))
    else:
        assert not bdir.exists() and not bgdir.exists(), f"{bdir} / {bgdir} exist without gba_done.json: look and remove by hand"
        bdir.mkdir(); bgdir.mkdir()
        S = pd.read_parquet(common.data_path("strata"), columns=["source", "id", "lon", "lat", "area_m2", "iso", "region", "smod"])
        S["id"] = S.id.astype(str); S = S[(S.area_m2 >= 10) & S.region.notna()].drop_duplicates(key)[["source", "id", "lon", "lat", "iso", "smod"]]
        S = S.reset_index(drop=True); S["si"] = np.arange(len(S)); found = np.zeros(len(S), bool); ord0, nrow, nbig = 0, 0, 0
        cols = ["source", "id", "lon", "lat", "iso", "smod", "ord", "diag", "wkb"]
        for bi, b in enumerate(pq.ParquetFile(common.data_path("gba_outlines")).iter_batches(batch_size=500_000, columns=["source", "id", "geometry"])):
            d = b.to_pandas(); d["id"] = d.id.astype(str); d["ord"] = np.arange(ord0, ord0 + len(d), dtype=np.int64); ord0 += len(d)
            d = d.merge(S, on=key, how="inner")
            if not len(d):
                continue
            found[d.si.values] = True; nrow += len(d)
            g4 = shapely.from_wkb(d.geometry.values); bb = shapely.bounds(proj(g4, T29))
            d["diag"] = np.hypot(bb[:, 2] - bb[:, 0], bb[:, 3] - bb[:, 1]); d = d.rename(columns={"geometry": "wkb"})
            d["tx"], d["ty"] = tidx(d.lon.values, d.lat.values)
            for (a, c), q in d.groupby(["tx", "ty"], sort=True):
                p = bdir / f"t_{a}_{c}"; p.mkdir(exist_ok=True); q[cols].to_parquet(p / f"b{bi:03d}.parquet", index=False)
            big = d[d.diag.values > BIG_CUT]
            if len(big):
                b4 = shapely.bounds(shapely.from_wkb(big.wkb.values))
                big = big.assign(bx0=b4[:, 0], by0=b4[:, 1], bx1=b4[:, 2], by1=b4[:, 3]); nbig += len(big)
                big[cols + ["bx0", "by0", "bx1", "by1"]].to_parquet(bgdir / f"b{bi:03d}.parquet", index=False)
            say(f"  GBA outline batch {bi}: frame polygons {len(d):,} (wider than {BIG_CUT:.0f} m: {len(big)}) {mins()}")
        assert found.all(), f"{int((~found).sum()):,} frame polygons without an outline in the GBA outlines"
        info.update(gba_rows=int(nrow), gba_frame=int(len(S)), gba_big=int(nbig))
        (CA / "gba_done.json").write_text(json.dumps(dict(gba_rows=int(nrow), gba_frame=int(len(S)), gba_big=int(nbig))))
    say(f"frame polygons {info['gba_frame']:,} ({info['gba_rows']:,} outline rows; wider than {BIG_CUT:.0f} m: {info['gba_big']:,}) {mins()}")
    # ---- (3) OSM tagged polygons (osm_nonres.py)
    of = CA / "osm_nonres_polys.parquet"
    if not of.exists():
        src = (HERE / "osm_nonres.py").read_text(encoding="utf-8")
        ns = {"__name__": "osm_nonres", "__file__": str(HERE / "osm_nonres.py")}
        exec(compile(src, "osm_nonres.py", "exec"), ns)
        O = ns["O"][["osm_tag", "geometry"]]; assert O.crs is not None and O.crs.to_epsg() == 4326; O.to_parquet(of)
    info["osm_polygons"] = int(len(gpd.read_parquet(of)))
    say(f"OSM tagged non-residential polygons {info['osm_polygons']:,} {mins()}")
    (CA / "cache_done.json").write_text(json.dumps(dict(info, made=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    say(f"cache done {mins()}"); sys.exit(0)

# =====================================================================================================================================
# zone: inputs
import pyogrio, rasterio
from rasterio.merge import merge
assert (CA / "cache_done.json").exists(), "run mode=cache first"
assert FROZEN.exists(), f"{FROZEN} missing (data key frozen: the frozen home-score fits)"
FZ = json.loads(FROZEN.read_text())["home_score"]; assert FZ["names_rural"] == ZL.NAMES_R and FZ["names_urban"] == ZL.NAMES_U
BR, BU = np.asarray(FZ["rural"], float), np.asarray(FZ["urban"], float)
assert BR[3] < 0 and BR[4] < 0 and BU[3] < 0, "the score shortcut needs negative dispersed / isolated10 coefficients"
say(f"home-score fits (frozen): rural + mixed {BR.round(3).tolist()} | urban {BU.round(3).tolist()}")
def hscore(area, disp, iso, urban):
    """home score: rural + mixed fit where the commune is not urban, urban fit where it is"""
    area, disp, iso, u = np.asarray(area, float), np.asarray(disp, bool), np.asarray(iso, bool), np.asarray(urban, bool); s = np.full(len(area), np.nan)
    if (~u).any(): s[~u] = ZL.home_score(area[~u], disp[~u], iso[~u], True, BR)
    if u.any(): s[u] = ZL.home_score(area[u], disp[u], iso[u], False, BU)
    return s
CM = gpd.read_file(common.data_path("communes"))[["ISO", "geometry"]].to_crs(4326); CM["geometry"] = CM.buffer(0)
TG = pd.read_csv(common.data_path("census_targets")).set_index("iso")
CT = pd.Series(np.where(TG.n_rural.fillna(0) == 0, "urban", np.where(TG.n_urban.fillna(0) == 0, "rural", "mixed")), index=TG.index)
OSMT = shapely.STRtree(gpd.read_parquet(CA / "osm_nonres_polys.parquet").geometry.values)
def osm_in(lon, lat):
    """OSM rule: the point lies within a tagged multipolygon (EPSG:4326)"""
    f = np.zeros(len(lon), bool)
    if len(lon):
        i, _ = OSMT.query(shapely.points(np.asarray(lon, float), np.asarray(lat, float)), predicate="within"); f[i] = True
    return f
_tifs = sorted(glob.glob(str(Path(common.data_path("smod_dir")) / "*.tif"))); _srcs = [rasterio.open(t) for t in _tifs]; SM, SMT = merge(_srcs); SM = SM[0]
TSM = Transformer.from_crs(4326, _srcs[0].crs, always_xy=True)
def smod_at(lon, lat):
    """SMOD sample of the strata rule (as zone_frame_prep.py, its GATE S against the strata table)"""
    if len(lon) == 0: return np.zeros(0)
    x, y = TSM.transform(np.asarray(lon, float), np.asarray(lat, float)); r, c = rasterio.transform.rowcol(SMT, x, y); r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < SM.shape[0]) & (c >= 0) & (c < SM.shape[1])
    return np.where(ok, SM[np.clip(r, 0, SM.shape[0] - 1), np.clip(c, 0, SM.shape[1] - 1)], -1).astype(float)
def obat_use(lon, lat):
    """GHS-OBAT rule (event_attributes.py): candidates in a +-0.0003 deg box, nearest by degree distance x 111 km, <= 10 m, ties -> file order"""
    v = np.full(len(lon), np.nan)
    if len(lon) == 0: return v
    lon, lat = np.asarray(lon, float), np.asarray(lat, float); d = 0.0003
    O = pyogrio.read_dataframe(OBAT_GPKG, bbox=(lon.min() - d, lat.min() - d, lon.max() + d, lat.max() + d), columns=["use"])
    if len(O) == 0: return v
    pts = shapely.points(lon, lat); tree = shapely.STRtree(O.geometry.values)
    pi, oi = tree.query_nearest(pts, max_distance=10 / 111_000, all_matches=True)
    dist = shapely.distance(pts[pi], O.geometry.values[oi]) * 111_000; ok = dist <= 10
    best = pd.DataFrame({"p": pi[ok], "o": oi[ok], "d": dist[ok]}).sort_values(["p", "d", "o"]).drop_duplicates("p")
    v[best.p.values] = O["use"].values[best.o.values]; return v
GCOLS = ["lon", "lat", "area", "pc", "wkt"]; BCOLS = ["source", "id", "lon", "lat", "iso", "smod", "ord", "diag", "wkb"]
_bigs = sorted((CA / "gba_big").glob("b*.parquet"))
BIG = pd.concat([pd.read_parquet(f) for f in _bigs], ignore_index=True) if _bigs else pd.DataFrame(columns=BCOLS + ["bx0", "by0", "bx1", "by1"])
say(f"inputs: OSM polygons, SMOD ({len(_tifs)} tiles), frame polygons wider than {BIG_CUT:.0f} m {len(BIG):,} {mins()}")

RPF = PR / "google_repeated_ids.csv"
if not RPF.exists():
    _k = pd.concat([pd.read_parquet(f, columns=["id", "lon", "lat"]) for f in sorted(KEYS.glob("keys_google_MA-*.parquet"))], ignore_index=True)
    _k["id"] = _k.id.astype(str); _k["pc"] = _k.id; _k, _n = ZL.unique_google_ids(_k); _r = _k[_k.pc.duplicated(keep=False)]
    assert _n == 22 and len(_r) == 44, (_n, len(_r))
    _t = RPF.with_suffix(f".tmp{PART}"); _r[["pc", "lon", "lat", "id"]].to_csv(_t, index=False, float_format="%.17g"); os.replace(_t, RPF); del _k
RP = pd.read_csv(RPF, dtype={"pc": str, "id": str}, float_precision="round_trip"); REN = {(a, float(x), float(y)): i for a, x, y, i in zip(RP.pc, RP.lon, RP.lat, RP.id)}
assert len(REN) == 44 and RP.pc.nunique() == 22
_kc = pd.concat([pd.read_parquet(f, columns=["id", "lon", "lat"], filters=[("id", "in", sorted(set(RP.pc)))])
                 for f in sorted(KEYS.glob("keys_google_MA-*.parquet"))], ignore_index=True)
assert len(_kc) == 44 and all((str(a), float(x), float(y)) in REN for a, x, y in zip(_kc.id, _kc.lon, _kc.lat)), "repeated ids: points not exact"
say(f"repeated Google plus codes: {RP.pc.nunique()} on {len(RP)} outlines -> ids of the zone key files (zone_lib.unique_google_ids)")

def read_google(wx0, wy0, wx1, wy1):
    """Google records with their point in the window (copies kept)"""
    ta, tc = tidx([wx0, wx1], [wy0, wy1])
    D = [pd.read_parquet(p, columns=GCOLS) for a in range(int(ta[0]), int(ta[1]) + 1) for c in range(int(tc[0]), int(tc[1]) + 1)
         for p in [CA / "google" / f"tx={a}" / f"ty={c}"] if p.exists()]
    G = pd.concat(D, ignore_index=True) if D else pd.DataFrame({c: pd.Series(dtype=float if c in ("lon", "lat", "area") else object) for c in GCOLS})
    return G[(G.lon >= wx0) & (G.lon < wx1) & (G.lat >= wy0) & (G.lat < wy1)]

def read_gba(tx, ty, box):
    D = [pd.read_parquet(f) for a in (tx - 1, tx, tx + 1) for c in (ty - 1, ty, ty + 1)
         for f in sorted((CA / "gba" / f"t_{a}_{c}").glob("b*.parquet"))]
    B = pd.concat(D, ignore_index=True) if D else pd.DataFrame(columns=BCOLS)
    x0, y0, x1, y1 = box
    B = B[(B.lon.astype(float) >= x0) & (B.lon.astype(float) < x1) & (B.lat.astype(float) >= y0) & (B.lat.astype(float) < y1)]
    if len(BIG):
        bg = BIG[(BIG.bx1.astype(float) >= x0) & (BIG.bx0.astype(float) <= x1) & (BIG.by1.astype(float) >= y0) & (BIG.by0.astype(float) <= y1)]
        B = pd.concat([B, bg[BCOLS]], ignore_index=True)
    return B.sort_values("ord", kind="mergesort").drop_duplicates(key).reset_index(drop=True)

def process_tile(tx, ty, ROWS, TRIG, POOL, full):
    """one tile: rows of the communes in ROWS (kinds 0 / 1 / 3 with rs = 0), polygons removed by the swap (triggers = Google-only of TRIG,
    pool = frame polygons of POOL). full: home score on every row (with per-row tables) instead of only where it can round to 0."""
    x0, y0 = tx * TS, ty * TS; x1, y1 = x0 + TS, y0 + TS; st = dict(tile=f"{tx}_{ty}"); lr, lt, lp = set(ROWS), set(TRIG), set(POOL)
    # ---- frame polygons (strata point within BUF of the core, + the wide ones that touch it)
    B = read_gba(tx, ty, (x0 - BUF, y0 - BUF, x1 + BUF, y1 + BUF))
    bsrc, bid, biso = B.source.values.astype(str), B.id.values.astype(str), B.iso.values.astype(object)
    blon, blat, bsmod = B.lon.values.astype(float), B.lat.values.astype(float), B.smod.values.astype(float)
    B4 = shapely.from_wkb(B.wkb.values); B29 = proj(B4, T29); btx, bty = tidx(blon, blat); coreB = (btx == tx) & (bty == ty)
    bROW = inset(biso, lr)
    # ---- Google records (copies kept; dd = first of each lon, lat, area after the frame sort): window = core +- 2 BUF, widened
    #      to hold every frame polygon read (k of a wide polygon needs all its centroids); every outline in the window is parsed
    wx0, wy0, wx1, wy1 = x0 - 2 * BUF, y0 - 2 * BUF, x1 + 2 * BUF, y1 + 2 * BUF
    if len(B):
        b4 = shapely.bounds(B4); wx0, wy0 = min(wx0, b4[:, 0].min() - 1e-6), min(wy0, b4[:, 1].min() - 1e-6)
        wx1, wy1 = max(wx1, b4[:, 2].max() + 1e-6), max(wy1, b4[:, 3].max() + 1e-6)
    st["window_deg"] = [round(wx0 - x0, 4), round(wy0 - y0, 4), round(wx1 - x1, 4), round(wy1 - y1, 4)]
    G = read_google(wx0, wy0, wx1, wy1).sort_values(["lon", "lat", "area", "pc"], kind="mergesort").reset_index(drop=True)
    glon, glat, garea, gpc = G.lon.values.astype(float), G.lat.values.astype(float), G.area.values.astype(float), G.pc.values.astype(str)
    dd = ~G.duplicated(["lon", "lat", "area"]).values
    gid = gpc.astype(object).copy(); rp = np.flatnonzero(inset(gpc, set(RP.pc)))     # frame ids (id~2) for the repeated plus codes
    for i in rp: gid[i] = REN[(str(gpc[i]), float(glon[i]), float(glat[i]))]
    gtx, gty = tidx(glon, glat); coreG = (gtx == tx) & (gty == ty)
    gx, gy = T29.transform(glon, glat); gx, gy = np.asarray(gx, float), np.asarray(gy, float)
    nbG = np.arange(len(G)); p4 = shapely.from_wkt(G.wkt.values) if len(G) else np.zeros(0, dtype=object); p29 = proj(p4, T29)
    st["google_diag_max_m"] = 0.0
    if len(G):
        bb = shapely.bounds(p29); dg = np.hypot(bb[:, 2] - bb[:, 0], bb[:, 3] - bb[:, 1]); st["google_diag_max_m"] = float(dg.max())
        if dg.max() > EXT_MAX:
            raise RuntimeError(f"CHECK EXT: Google outline {gpc[dg.argmax()]} is {dg.max():.0f} m across (> {EXT_MAX:.0f} m)")
    # ---- Google centroids within frame polygons: k, pieces, covered
    di = np.flatnonzero(dd)
    if len(B) and len(di):
        ip, ib = shapely.STRtree(B29).query(shapely.points(gx[di], gy[di]), predicate="within"); gp = di[ip]
    else:
        gp = ib = np.zeros(0, np.int64)
    k = np.bincount(ib, minlength=len(B)); covered = np.zeros(len(G), bool); covered[gp] = True
    # ---- Google-only: core, first copy, not covered, commune by own point
    cand = np.flatnonzero(coreG & dd & ~covered); giso = np.full(len(G), None, dtype=object)
    if len(cand):
        P = gpd.GeoDataFrame(geometry=gpd.points_from_xy(glon[cand], glat[cand]), crs=4326)
        j = gpd.sjoin(P, CM, predicate="within", how="left"); j = j[~j.index.duplicated()]; giso[cand] = j.ISO.reindex(P.index).values
    go = cand[inset(giso[cand], lr | lt)]; go_r = go[inset(giso[go], lr)]
    # ---- pieces of split polygons of ROWS communes (core by the parent's point), ranked by area
    sel = coreB[ib] & (k[ib] >= 2) & inset(biso[ib], lr)
    PC = pd.DataFrame({"bi": ib[sel], "gi": gp[sel], "area": garea[gp[sel]]}).sort_values(["bi", "area"], kind="mergesort").reset_index(drop=True)
    PC["rank"] = PC.groupby("bi").cumcount().values
    # ---- swap
    trg = go[inset(giso[go], lt)]; pool = np.flatnonzero(inset(biso, lp)); rem = np.zeros(0, np.int64); st["swap_pairs"] = 0
    if len(trg) and len(pool):
        Gb = shapely.buffer(p29[trg], 0); Pb = shapely.buffer(B29[pool], 0)
        ig, jp = shapely.STRtree(Pb).query(Gb, predicate="intersects")
        X = pd.DataFrame({"g": ig, "p": jp, "ov": shapely.area(shapely.intersection(Gb[ig], Pb[jp]))}); X = X[X.ov > 0]
        fG = np.zeros(len(Gb))
        for g, d in X.groupby("g"):
            fG[g] = (shapely.area(shapely.intersection(Gb[g], shapely.union_all(Pb[d.p.values]))) if len(d) > 1 else d.ov.iloc[0])
        fG = np.clip(fG / shapely.area(Gb), 0, 1)
        top = X.sort_values(["g", "ov"], ascending=[True, False]).drop_duplicates("g")
        pp = np.full(len(Gb), -1, np.int64); pp[top.g.values] = top.p.values
        pair = (fG > 0.10) & (pp >= 0); pair &= k[pool[np.maximum(pp, 0)]] == 0
        rem = np.unique(pool[pp[pair]]); st["swap_pairs"] = int(pair.sum())
    # ---- attributes: GBA rows of ROWS communes (kind 0 and split parents), Google-only rows of ROWS communes
    r0 = np.flatnonzero(coreB & bROW & (k <= 1)); rp = np.flatnonzero(coreB & bROW & (k >= 2)); rb = np.r_[r0, rp]
    ob = obat_use(np.r_[blon[rb], glon[go_r]], np.r_[blat[rb], glat[go_r]])
    ob_b = np.full(len(B), np.nan); ob_b[rb] = ob[:len(rb)]; ob_g = np.full(len(G), np.nan); ob_g[go_r] = ob[len(rb):]
    osm_b = np.zeros(len(B), bool); osm_b[rb] = osm_in(blon[rb], blat[rb])
    area_b = np.full(len(B), np.nan); w = rb[blon[rb] < -6]; e = rb[blon[rb] >= -6]
    area_b[w] = shapely.area(proj(B4[w], T29)); area_b[e] = shapely.area(proj(B4[e], T30))
    sm0 = np.nan_to_num(bsmod[r0], nan=-1.0)
    z0 = (ob_b[r0] == 2) | osm_b[r0] | ((sm0 < 21) & (area_b[r0] > 1000))
    w0 = why(len(r0), ("obat", ob_b[r0] == 2), ("osm", osm_b[r0]), ("area", (sm0 < 21) & (area_b[r0] > 1000)))
    # ---- kinds 1 and 3: (OBAT != 2) x f x s
    n1 = len(go_r); q_gi = np.r_[go_r, PC.gi.values].astype(np.int64); q_kind = np.r_[np.ones(n1, int), np.full(len(PC), 3)]
    q_iso = np.r_[giso[go_r], biso[PC.bi.values]].astype(object); q_ob = np.r_[ob_g[go_r], ob_b[PC.bi.values]]
    q_f = np.where(osm_in(glon[q_gi], glat[q_gi]), 0.0, 1.0); q_area = garea[q_gi]
    ctq = pd.Series(q_iso, dtype=object).map(CT).values; assert pd.notna(ctq).all(), f"communes without census type {sorted(set(q_iso[pd.isna(ctq)]))}"
    q_urb = ctq == "urban"; q_smod = np.r_[smod_at(glon[go_r], glat[go_r]), bsmod[PC.bi.values]]; q_disp = np.isin(q_smod, [10, 11, 12])
    smin = hscore(q_area, np.ones(len(q_gi), bool), np.ones(len(q_gi), bool), q_urb); q_cand = np.rint(smin * 1000) == 0
    need = np.ones(len(q_gi), bool) if full else q_cand.copy(); q_iso10 = np.full(len(q_gi), np.nan); q_s = np.full(len(q_gi), np.nan)
    st.update(candidates=int(q_cand.sum()), scored=int(need.sum()), gob_self_unmatched=0)
    if need.any():
        pos = np.full(len(G), -1, np.int64); pos[nbG] = np.arange(len(nbG)); selfi = pos[q_gi].copy()
        assert (selfi[need] >= 0).all(), "a scored outline outside the tile border"
        gm = need & (q_kind == 1)
        if gm.any():   # self = the Google polygon with the same centroid (< 0.5 m) and area (< 1 %)
            kd = cKDTree(np.c_[gx[nbG], gy[nbG]]); c = shapely.centroid(p29[q_gi[gm]]); dk, jk = kd.query(np.c_[shapely.get_x(c), shapely.get_y(c)])
            okk = (dk < 0.5) & (np.abs(garea[nbG][jk] / q_area[gm] - 1) < 0.01); selfi[gm] = np.where(okk, jk, -1)
            st["gob_self_unmatched"] = int((~okk).sum())
        qi = np.flatnonzero(need); qb = shapely.bounds(p4[q_gi[qi]])
        far = (qb[:, 0] - NBX < x0 - BUF) | (qb[:, 1] - NBX < y0 - BUF) | (qb[:, 2] + NBX > x1 + BUF) | (qb[:, 3] + NBX > y1 + BUF)
        if far.any():   # a frame polygon near it could have its strata point outside the tile border (only pieces of very wide polygons)
            raise RuntimeError(f"CHECK REACH: {int(far.sum())} scored outlines closer than {NBX} deg to the tile border, e.g. {gpc[q_gi[qi][far][0]]}")
        NB = np.concatenate([p29[nbG], B29[k == 0]]); tN = shapely.STRtree(NB)
        i, j = tN.query(p29[q_gi[qi]], predicate="dwithin", distance=10.0); has = np.zeros(len(qi), bool); has[i[j != selfi[qi][i]]] = True
        q_iso10[qi] = (~has).astype(float); q_s[qi] = hscore(q_area[qi], q_disp[qi], ~has, q_urb[qi])
    sc0 = np.zeros(len(q_gi), bool); sc0[need] = np.rint(q_s[need] * 1000) == 0
    q_rs0 = (q_ob == 2) | (q_f == 0) | sc0
    q_why = why(len(q_gi), ("obat", q_ob == 2), ("osm", q_f == 0), ("score", sc0))
    # ---- rows (rs = 0) and removed polygons
    o0 = r0[z0]; m1 = q_rs0 & (q_kind == 1); m3 = (q_rs0 & (q_kind == 3))[n1:]; g1 = q_gi[:n1][m1[:n1]]; P3 = PC[m3]
    assert not pd.Series(gid[g1]).duplicated().any(), "a Google-only id twice in the tile"
    rows = pd.concat([
        pd.DataFrame({"iso": biso[o0], "k": 0, "source": bsrc[o0], "id": bid[o0], "rank": -1, "pc": None, "why": w0[z0],
                      "wkb": [shapely.to_wkb(clean(g)) for g in B4[o0]]}),
        pd.DataFrame({"iso": giso[g1], "k": 1, "source": "gob", "id": gid[g1], "rank": -1, "pc": gpc[g1], "why": q_why[:n1][m1[:n1]],
                      "wkb": [shapely.to_wkb(clean(g)) for g in p4[g1]]}),
        pd.DataFrame({"iso": biso[P3.bi.values], "k": 3, "source": bsrc[P3.bi.values], "id": bid[P3.bi.values], "rank": P3["rank"].values,
                      "pc": gpc[P3.gi.values], "why": q_why[n1:][m3], "wkb": [shapely.to_wkb(clean(g)) for g in p4[P3.gi.values]]})],
        ignore_index=True).astype({"k": "int64", "rank": "int64"})
    removed = pd.DataFrame({"source": bsrc[rem], "id": bid[rem], "iso": biso[rem]})
    st.update(google_core=int((coreG & dd).sum()), gba_core_rows=int(len(rb)), google_only_rows=int(n1), pieces=int(len(PC)),
              removed=int(len(rem)), rs0_k0=int(z0.sum()), rs0_k1=int(m1.sum()), rs0_k3=int(m3.sum()))
    out = dict(rows=rows, removed=removed, st=st)
    if full:
        out["BK"] = pd.DataFrame({"source": bsrc[rb], "id": bid[rb], "iso": biso[rb], "k": k[rb], "obat": ob_b[rb], "osm": osm_b[rb],
                                  "smod": bsmod[rb], "area_attr": area_b[rb], "rs0": np.r_[z0.astype(float), np.full(len(rp), np.nan)]})
        Q = pd.DataFrame({"obat": q_ob, "f": q_f, "smod": q_smod, "s": q_s, "iso10": q_iso10, "disp": q_disp, "cand": q_cand, "sc0": sc0, "rs0": q_rs0})
        out["GOD"] = Q.iloc[:n1].assign(id=gpc[go_r], iso=giso[go_r]).reset_index(drop=True)
        out["PCD"] = Q.iloc[n1:].reset_index(drop=True).assign(source=bsrc[PC.bi.values], id=bid[PC.bi.values], rank=PC["rank"].values, area=PC.area.values)
    return out

# =====================================================================================================================================
# mode=zone
TRIG = {c for c in ZONE if not tanger(c)}; POOL = TRIG; ROWS = sorted(TRIG - set(C15)); CI = {c: i for i, c in enumerate(ROWS)}
assert not any(tanger(c) for c in ROWS)
TGT = ROWS
if "regions" in KW: TGT = [c for c in TGT if c[:5] in KW["regions"].split(",")]
if "isos" in KW:
    want = KW["isos"].split(","); assert set(want) <= set(ROWS), sorted(set(want) - set(ROWS)); TGT = [c for c in TGT if c in want]
TD.mkdir(parents=True, exist_ok=True); PJ = PR / "product_communes.json"
pts = []
for f in sorted(KEYS.glob("keys_google_MA-*.parquet")) + sorted(KEYS.glob("keys_gba_MA-*.parquet")):
    d = pd.read_parquet(f, columns=["lon", "lat", "iso"]); d = d[d.iso.isin(TRIG)]; a, b = tidx(d.lon.values, d.lat.values)
    pts.append(pd.DataFrame({"iso": d.iso.values, "tx": a, "ty": b}).drop_duplicates())
TP = pd.concat(pts, ignore_index=True).drop_duplicates(); TILES = set(zip(TP.tx.tolist(), TP.ty.tolist()))
OWN = {c: set(zip(d.tx.tolist(), d.ty.tolist())) for c, d in TP.groupby("iso")}
def needed(c):
    return {(a + i, b + j) for a, b in OWN.get(c, set()) for i in (-1, 0, 1) for j in (-1, 0, 1) if (a + i, b + j) in TILES}
todo_c = [c for c in TGT if not (PR / f"product_{c}.parquet").exists()]
todo_t = sorted(set().union(*[needed(c) for c in todo_c])) if todo_c else []
if "limit" in KW: todo_t = todo_t[:int(KW["limit"])]
if WORKER: todo_t = todo_t[PART::NPARTS]
say(f"zone: rows of {len(ROWS)} communes (outside the 14 labelled, Tanger out); pool / triggers {len(TRIG)} communes; tiles with zone keys {len(TILES)}; "
    f"selected communes {len(TGT)} (products to make {len(todo_c)}), tiles to visit {len(todo_t)}")
fails, nt = [], 0
for n, (tx, ty) in enumerate(todo_t):
    nm = f"t_{tx}_{ty}"
    if (TD / f"{nm}.json").exists(): continue
    if shutil.disk_usage(PR).free < 5e9: say("disk below 5 GB free: stopped (done tiles kept)"); break
    try:
        r = process_tile(tx, ty, set(ROWS), TRIG, POOL, False)
    except Exception as ex:
        fails.append(dict(tile=nm, error=repr(ex)[:300])); say(f"  {nm}: FAILED {ex!r} (recorded, skipped)"); continue
    r["rows"].to_parquet(TD / f"{nm}_rows.parquet", index=False); r["removed"].to_parquet(TD / f"{nm}_removed.parquet", index=False)
    (TD / f"{nm}.json").write_text(json.dumps(r["st"])); nt += 1
    say(f"  {nm} ({n + 1}/{len(todo_t)}): {r['st']} {mins()}")
if fails: pd.DataFrame(fails).to_csv(PR / f"failures_{time.strftime('%Y%m%d_%H%M%S')}{'_part' + str(PART) if WORKER else ''}.csv", index=False)
say(f"pass B: {nt} tiles made, {len(fails)} failed {mins()}")
if WORKER: say(f"worker {PART} of {NPARTS}: pass B only, pass C = the plain run"); sys.exit(0)
# ---- pass C: one product file per commune whose tiles are all done
pj = json.loads(PJ.read_text(encoding="utf-8")) if PJ.exists() else {}; runs = []
for c in TGT:
    out = PR / f"product_{c}.parquet"
    if out.exists():
        runs.append(dict(iso=c, status="exists")); continue
    nd = needed(c); miss = [t for t in nd if not (TD / f"t_{t[0]}_{t[1]}.json").exists()]
    if miss:
        runs.append(dict(iso=c, status=f"waiting ({len(miss)} of {len(nd)} tiles)")); continue
    D = pd.concat([pd.read_parquet(TD / f"t_{a}_{b}_rows.parquet", filters=[("iso", "==", c)]) for a, b in sorted(OWN[c])], ignore_index=True)
    RM = pd.concat([pd.read_parquet(TD / f"t_{a}_{b}_removed.parquet") for a, b in sorted(nd)], ignore_index=True)
    rmk = set(zip(RM.source.astype(str), RM.id.astype(str)))
    D = D[~((D.k == 0).values & np.array([t in rmk for t in zip(D.source.astype(str), D.id.astype(str))], bool))].reset_index(drop=True)
    assert not D.duplicated(["k", "source", "id", "rank", "wkb"]).any(), f"{c}: a product row twice"
    assert not D[D.k == 1].duplicated(["source", "id"]).any(), f"{c}: a Google-only id twice"
    GP_ = gpd.GeoDataFrame(D.assign(ci=CI[c], rs=0)[["ci", "k", "rs", "source", "id", "rank", "pc", "why"]].astype({"ci": "int64", "rs": "int64"}),
                           geometry=gpd.GeoSeries(shapely.from_wkb(D.wkb.values), crs=4326))
    tmp = out.with_suffix(".tmp"); GP_.to_parquet(tmp); os.replace(tmp, out)
    pj[c] = {"ci": int(CI[c])}; tj = PJ.with_suffix(".tmp"); tj.write_text(json.dumps(pj, indent=0), encoding="utf-8"); os.replace(tj, PJ)
    runs.append(dict(iso=c, status="done", rows=len(D), k0=int((D.k == 0).sum()), k1=int((D.k == 1).sum()), k3=int((D.k == 3).sum())))
RS = pd.DataFrame(runs); RS.to_csv(PR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)
say(f"pass C: {RS.status.value_counts().to_dict() if len(RS) else {}}; communes in product_communes.json {len(pj)} {mins()}")
