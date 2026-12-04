"""zone_frame_prep.py - geometry-only steps of the zone frame (no model, no image features). Reads the zone keys (folder
zone_keys_dir: keys_google_<region>.parquet, keys_gba_<region>.parquet, zone_keys_communes.csv), the national strata table (strata),
the GBA outlines (gba_outlines), GHS-SMOD tiles (smod_dir) and the terrain grids (terrain); writes <out>/frame/prep/.
  per Google key   strata of its point (GHS-SMOD class, terrain class kapos; region = iso[:5], urban = SMOD in 21/22/23/30,
                   mountain = kapos > 0) and host_key = the first GBA polygon (any area; by source, id) that contains the point, in
                   EPSG:32629 (full_wrap.py takes the GBA LoD1 height of the host);
  per GBA key      strata as stored in the national strata table;
  frame            Google conf >= 0.70 and area >= 10 m2 (the zone keys hold only those) + GBA polygons >= 10 m2 with no Google
                   >= 0.70 point inside AND not more than 50 % covered by the union of the Google >= 0.70 polygons that meet them;
  per frame outline area and rectangularity in EPSG:32629 (the attribute area_m2 of full_wrap.py stays apart) and isolated10 = no
                   other frame outline within 10 m.
Cover, isolation and hosts are tested against every zone outline (neighbours across a commune border count). The work is done in
0.25-degree tiles with a 0.05-degree border: every outline the frame reads is smaller than EXT_MAX = 2,000 m across (bounding-box
diagonal, CHECK EXT / EXTZ), so a neighbour within 10 m, or a Google polygon meeting a GBA polygon, has its point within 2 x EXT_MAX +
10 m of the outline's point, less than the border. Host polygons are put in every tile their bounds (+ border) touch, whatever their
size. Pass A buckets keys and hosts into tiles once (and writes the GBA strata into the GBA shards); pass B computes per tile
(resumable: a finished tile has its output file; part=i nparts=N workers share the tiles); pass C writes one prep file per region
sorted by commune, then Google rows, then GBA, each in key-file order. Tile files are written atomically (tmp + replace).
Usage (data json named by EXPOSURE_DATA):
       python -I -X utf8 zone_frame_prep.py mode=zone stage=A
       python -I -X utf8 zone_frame_prep.py mode=zone part=0 nparts=3     (x3, parallel; optional)
       python -I -X utf8 zone_frame_prep.py mode=zone [regions=MA-03,MA-04]"""
import sys, os, glob, time, math
from pathlib import Path
import numpy as np, pandas as pd, shapely, rasterio, pyarrow.parquet as pq
from rasterio.merge import merge
from pyproj import Transformer
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import zone_lib as ZL
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
KEYS = Path(common.data_path("zone_keys_dir")); PD_ = Path(common.data_path("out")) / "frame" / "prep"; PD_.mkdir(parents=True, exist_ok=True)
KW = dict(a.split("=", 1) for a in sys.argv[1:]); assert set(KW) <= {"mode", "regions", "stage", "part", "nparts"} and KW.get("mode") == "zone", KW
WORKER = "part" in KW; assert WORKER == ("nparts" in KW) and (not WORKER or KW["mode"] == "zone") and KW.get("stage", "A") == "A"
PART, NPARTS = (int(KW["part"]), int(KW["nparts"])) if WORKER else (0, 1); assert 0 <= PART < NPARTS
MODE = KW["mode"]; TS, BUF, EXT_MAX = 0.25, 0.05, 2000.0
# the widest zone outlines the frame reads are a GBA candidate of 1,801 m and a Google outline of 809 m; the border must hold every
# neighbour of a core outline (2 x EXT_MAX + 10 m). CHECK EXTZ (pass A) checks every Google key and GBA candidate of the zone against
# EXT_MAX, so no tile can miss a neighbour.
assert 2 * EXT_MAX + 10 < BUF * 111_320 * math.cos(math.radians(36.0)), "border too narrow for EXT_MAX"
L = []; t0 = time.time()
LOGN = f"zone_frame_prep_{MODE}" + (f"_part{PART}" if WORKER else ("_stageA" if "stage" in KW else ""))
def say(s=""):
    print(s, flush=True); L.append(str(s)); (PD_ / f"{LOGN}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
def mins(): return f"({(time.time() - t0) / 60:.1f} min)"
OUTCOLS = ["source", "id", "iso", "reg5", "lon", "lat", "region", "urban", "mountain", "smod", "kapos", "host_key", "conf", "gmax_conf",
           "area_g", "area_key", "gcov_070", "in_frame", "area", "rectang", "isolated10", "ext_m", "in15", "kind", "ord", "geometry"]

# ---- strata + its GATE S
tifs = sorted(glob.glob(str(Path(common.data_path("smod_dir")) / "*.tif"))); srcs = [rasterio.open(t) for t in tifs]; SM, smt = merge(srcs); SM = SM[0]
tsm = Transformer.from_crs(4326, srcs[0].crs, always_xy=True)
T_ = np.load(common.data_path("terrain")); dem, slope, relief = T_["dem"].astype(float), T_["slope"], T_["relief"]; dtr = rasterio.Affine(*T_["transform"])
k = np.zeros(dem.shape, np.int8); land = np.isfinite(dem)
k[(dem >= 300) & (dem < 1000) & (relief >= 300)] = 6
k[(dem >= 1000) & (dem < 1500) & ((slope >= 5) | (relief >= 300))] = 5
k[(dem >= 1500) & (dem < 2500) & (slope >= 2)] = 4
k[(dem >= 2500) & (dem < 3500)] = 3
k[dem >= 3500] = 2
k[~land] = 0
def strata(lon, lat):
    x, y = tsm.transform(lon, lat); r, c = rasterio.transform.rowcol(smt, x, y); r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < SM.shape[0]) & (c >= 0) & (c < SM.shape[1]); smod = np.where(ok, SM[np.clip(r, 0, SM.shape[0] - 1), np.clip(c, 0, SM.shape[1] - 1)], -1)
    r, c = rasterio.transform.rowcol(dtr, lon, lat); r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < k.shape[0]) & (c >= 0) & (c < k.shape[1]); kp = np.where(ok, k[np.clip(r, 0, k.shape[0] - 1), np.clip(c, 0, k.shape[1] - 1)], 0)
    return smod, kp
STC = ["region", "urban", "mountain", "smod", "kapos"]
if not WORKER:   # workers take the GBA strata from the shards (pass A wrote them from this table)
    ST = pd.read_parquet(common.data_path("strata"), columns=["source", "id", "lon", "lat", *STC]); ST["id"] = ST.id.astype(str)
    g5 = ST[ST.region.notna()].sample(5000, random_state=20261108); s5, k5 = strata(g5.lon.values, g5.lat.values)
    say(f"GATE S (5,000 strata points vs the national strata table): smod equal {np.mean(s5 == g5.smod.values):.4f}, kapos equal {np.mean(k5 == g5.kapos.values):.4f}")
    assert np.mean(s5 == g5.smod.values) == 1.0 and np.mean(k5 == g5.kapos.values) >= 0.999
    # 679 (source, id) keys appear twice in the national table (626 ms, 53 Google), each pair with identical strata: one kept
    dk = ST.duplicated(["source", "id"], keep=False); assert (ST[dk].groupby(["source", "id"])[STC].nunique(dropna=False) == 1).all().all(), "doubled key with differing strata"
    say(f"national strata: {int(dk.sum()):,} rows on doubled keys (identical strata), one row per key kept")
    STX = ST.drop_duplicates(["source", "id"]).set_index(["source", "id"])[STC]; del g5, dk
    assert {c: str(t) for c, t in STX.dtypes.items()} == {"region": "object", "urban": "bool", "mountain": "bool", "smod": "int16", "kapos": "int8"}, STX.dtypes
    if MODE == "zone": del ST

def google_strata(D):
    sm_, kp_ = strata(D.lon.values, D.lat.values)
    return D.assign(region=D.iso.str[:5], smod=sm_, urban=np.isin(sm_, [21, 22, 23, 30]), kapos=kp_, mountain=kp_ > 0)

STD = {"region": object, "urban": bool, "mountain": bool, "smod": "int16", "kapos": "int8"}   # dtypes of the national strata table
def gba_strata(D):
    if WORKER or "st_smod" in D.columns:   # written by pass A from the national strata table (STX), the same values and dtypes
        if "st_smod" not in D.columns:      # a tile with Google keys only
            assert len(D) == 0, "GBA keys without st_* columns"; return D.assign(**{c: np.array([], dtype=STD[c]) for c in STC})
        assert D.st_smod.notna().all(), "GBA key without strata"; return D.assign(**{c: D[f"st_{c}"].values.astype(STD[c]) for c in STC})
    s = STX.reindex(pd.MultiIndex.from_arrays([D.source.values, D.id.values])); assert s.smod.notna().all(), "GBA key without strata"
    return D.assign(**{c: s[c].values for c in STC})

def hosts(gl, HB):
    """host_key of Google points gl (lon, lat) among GBA polygons HB (source, id, gba_region, geometry WKB 4326): point within polygon
    in EPSG:32629; first polygon by source, id; key = source + id + gba_region"""
    out = np.full(len(gl), None, dtype=object)
    if len(gl) == 0 or len(HB) == 0: return out
    GH = ZL.to32629(HB.geometry.values); px, py = ZL.xy32629(gl.lon.values, gl.lat.values)
    ip, ig = shapely.STRtree(GH).query(shapely.points(px, py), predicate="within")
    if len(ip) == 0: return out
    hk = (HB.source.astype(str) + HB.id.astype(str) + HB.gba_region.astype(str)).values
    o = np.lexsort((HB.id.values[ig], HB.source.values[ig], ip)); f = pd.DataFrame({"p": ip[o], "g": ig[o]}).drop_duplicates("p")
    out[f.p.values] = hk[f.g.values]; return out

def frame_and_metrics(G, core):
    """G: rows of one work unit (core + border; every Google row conf >= 0.70) with kind, gmax_conf, geometry; core: bool.
    Returns gcov_070 (GBA candidates), in_frame (every row), and area, rectang, isolated10, ext_m for the core frame rows."""
    GG = ZL.to32629(G.geometry.values); gob = (G.kind == "google").values; gpos = np.where(gob)[0]
    cand = np.where(~gob & (G.gmax_conf.values < 0.70))[0]
    cov = np.full(len(G), np.nan); cov[cand] = ZL.gba_cover(GG[cand], GG[gpos])
    fr = gob | ((~gob) & (G.gmax_conf.values < 0.70) & ~(np.nan_to_num(cov, nan=0.0) > 0.5))
    pool = np.where(fr)[0]; cf = np.where(fr & core)[0]; pos = pd.Series(np.arange(len(pool)), index=pool).reindex(cf).values
    iso10 = np.full(len(G), None, dtype=object); area = np.full(len(G), np.nan); rect = np.full(len(G), np.nan); ext = np.full(len(G), np.nan)
    if len(cf):
        iso10[cf] = ZL.isolated10(GG[cf], GG[pool], pos); area[cf] = shapely.area(GG[cf]); rect[cf] = ZL.rectang(GG[cf])
        b = shapely.bounds(GG[cf]); ext[cf] = np.hypot(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    return cov, fr, area, rect, iso10, ext

# =====================================================================================================================================
C = pd.read_csv(KEYS / "zone_keys_communes.csv"); assert not C.iso.str.contains("-511-").any(), "Tanger-Assilah (511) in the zone keys"
regs = sorted({f.stem.split("_")[-1] for f in KEYS.glob("keys_google_*.parquet")}); REG = KW["regions"].split(",") if "regions" in KW else regs
assert set(REG) <= set(regs), (REG, regs)
SH = PD_ / "shards"; TO = PD_ / "tiles"; SH.mkdir(parents=True, exist_ok=True); TO.mkdir(parents=True, exist_ok=True)

def tiles_of_boxes(x0, y0, x1, y1):
    """(row, tx, ty) for every tile whose border box (tile + BUF) meets the box [x0, x1] x [y0, y1]"""
    a0 = np.floor((np.asarray(x0) - BUF) / TS).astype(int); a1 = np.floor((np.asarray(x1) + BUF) / TS).astype(int)
    b0 = np.floor((np.asarray(y0) - BUF) / TS).astype(int); b1 = np.floor((np.asarray(y1) + BUF) / TS).astype(int); out = []
    for dx in range(int((a1 - a0).max()) + 1 if len(a0) else 0):
        for dy in range(int((b1 - b0).max()) + 1):
            r = np.where((a0 + dx <= a1) & (b0 + dy <= b1))[0]; out.append(pd.DataFrame({"row": r, "tx": a0[r] + dx, "ty": b0[r] + dy}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["row", "tx", "ty"])

# ---- pass A: bucket keys (every region: a border tile needs its neighbours' keys) and host polygons into tiles
doneA = PD_ / "passA.done"
if WORKER: assert doneA.exists(), "run mode=zone stage=A first (pass A)"
if not doneA.exists():
    nren = 0
    for f in sorted(KEYS.glob("keys_google_*.parquet")) + sorted(KEYS.glob("keys_gba_*.parquet")):
        kind = "google" if "google" in f.name else "gba"; r = f.stem.split("_")[-1]
        D = pd.read_parquet(f); D["id"] = D.id.astype(str); D["ord"] = np.arange(len(D)); D["kind"] = kind
        if kind == "google":
            D, nr = ZL.unique_google_ids(D); nren += nr
            if nr: say(f"{f.name}: {nr} repeated plus codes, second copy renamed id~2 (both outlines kept)")
        assert not D.duplicated(["source", "id"]).any(), f"{f.name}: repeated key"
        rel = np.ones(len(D), bool) if kind == "google" else (D.gmax_conf.values < 0.70)   # rows frame_and_metrics reads (GBA candidates)
        bz = shapely.bounds(ZL.to32629(D.geometry.values[rel])); ez = float(np.hypot(bz[:, 2] - bz[:, 0], bz[:, 3] - bz[:, 1]).max()) if rel.any() else 0.0
        say(f"CHECK EXTZ {f.name}: widest outline the frame reads {ez:.0f} m (< {EXT_MAX:.0f} m)"); assert ez < EXT_MAX, f"CHECK EXTZ failed: {f.name} {ez:.0f} m"
        if kind == "gba":
            D = D.rename(columns={"area_m2": "area_key"}); s = STX.reindex(pd.MultiIndex.from_arrays([D.source.values, D.id.values]))
            assert s.smod.notna().all(), f"{f.name}: GBA key without strata"; D = D.assign(**{f"st_{c}": s[c].values for c in STC})
        cx = np.floor(D.lon.values / TS).astype(int); cy = np.floor(D.lat.values / TS).astype(int)
        tn = tiles_of_boxes(D.lon.values, D.lat.values, D.lon.values, D.lat.values)
        for (x, y), t in tn.groupby(["tx", "ty"]):
            d = D.iloc[t.row.values]; d = d.assign(core=(cx[t.row.values] == x) & (cy[t.row.values] == y))
            p = SH / f"{x}_{y}"; p.mkdir(exist_ok=True); d.to_parquet(p / f"{kind}_{r}.parquet", index=False)
        say(f"pass A: {f.name} {len(D):,} rows -> {tn[['tx', 'ty']].drop_duplicates().shape[0]} tiles {mins()}"); del D, tn
    tiles = {tuple(map(int, p.name.split("_"))) for p in SH.iterdir() if p.is_dir()}; n = 0
    for b in pq.ParquetFile(common.data_path("gba_outlines")).iter_batches(batch_size=500_000, columns=["source", "id", "region", "geometry"]):
        d = b.to_pandas(); d["id"] = d.id.astype(str); bb = shapely.bounds(shapely.from_wkb(d.geometry.values))
        t = tiles_of_boxes(bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]); t = t[[(x, y) in tiles for x, y in zip(t.tx, t.ty)]]
        for (x, y), tt in t.groupby(["tx", "ty"]):
            d.iloc[tt.row.values].rename(columns={"region": "gba_region"}).to_parquet(SH / f"{x}_{y}" / f"host_{n:03d}.parquet", index=False)
        n += 1; say(f"pass A: host polygons batch {n} {mins()}")
    say(f"repeated Google plus codes renamed in the zone: {nren} (expected 22)"); assert nren == 22, nren
    doneA.write_text("ok")
tiles = sorted(tuple(map(int, p.name.split("_"))) for p in SH.iterdir() if p.is_dir())
say(f"tiles {len(tiles)}")
if KW.get("stage") == "A": say(f"stage A done {mins()}"); sys.exit(0)
if WORKER: tiles = tiles[PART::NPARTS]; say(f"worker {PART} of {NPARTS}: {len(tiles)} tiles")
def put(df, of):
    tmp = of.with_name(of.name + ".tmp")
    if df is None: tmp.write_bytes(b"")
    else: df.to_parquet(tmp, index=False)
    os.replace(tmp, of)

# ---- pass B: per tile (resumable); strata and hosts for core rows, cover / isolation against core + border
ext_all = 0.0
for (x, y) in tiles:
    of = TO / f"{x}_{y}.parquet"
    if of.exists(): continue
    p = SH / f"{x}_{y}"; fk = sorted(p.glob("google_*.parquet")) + sorted(p.glob("gba_*.parquet"))
    D = pd.concat([pd.read_parquet(q) for q in fk], ignore_index=True) if fk else pd.DataFrame({"core": []})
    if not D.core.astype(bool).any(): put(None, of); continue
    for c in ("conf", "gmax_conf", "area_g", "area_key"):
        if c not in D.columns: D[c] = np.nan
    core = D.core.values.astype(bool); g = (D.kind == "google").values
    S = pd.concat([google_strata(D[g & core]), gba_strata(D[~g & core])])
    fh =sorted(p.glob("host_*.parquet")); HB = pd.concat([pd.read_parquet(q) for q in fh], ignore_index=True) if fh else pd.DataFrame(
        columns=["source", "id", "gba_region", "geometry"])
    hk = np.full(len(D), None, dtype=object); gc = np.where(g & core)[0]; hk[gc] = hosts(D.iloc[gc], HB)
    cov, fr, area, rect, iso10, ext = frame_and_metrics(D, core)
    e = float(np.nanmax(ext)) if np.isfinite(ext).any() else 0.0
    assert e < EXT_MAX, f"CHECK EXT failed in tile {x}_{y}: a frame outline {e:.0f} m across (border {BUF} deg)"
    ext_all = max(ext_all, e)
    D = D.assign(host_key=hk, gcov_070=cov, in_frame=fr, area=area, rectang=rect, isolated10=iso10, ext_m=ext, reg5=D.iso.str[:5])[core].copy()
    for c in ("region", "urban", "mountain", "smod", "kapos"): D[c] = S[c].reindex(D.index).values
    D["isolated10"] = D.isolated10.where(D.in_frame, None)
    put(D[OUTCOLS], of)
    say(f"pass B tile {x}_{y}: core {len(D):,} (frame {int(D.in_frame.sum()):,}, GBA dropped by the cover {int(((D.kind == 'gba') & ~D.in_frame).sum()):,}) "
        f"{mins()}")
say(f"CHECK EXT passed this run: largest frame outline {ext_all:.0f} m across (< {EXT_MAX:.0f} m; earlier tiles were checked when written)")
if WORKER: say(f"worker {PART} done {mins()}"); sys.exit(0)

# ---- pass C: one prep file per region, key-file order (Google rows, then GBA)
TF = [f for f in sorted(TO.glob("*.parquet")) if f.stat().st_size > 0]
for r in REG:
    out = PD_ / f"prep_{r}.parquet"
    if out.exists(): say(f"pass C {r}: exists, kept"); continue
    t = pd.concat([pd.read_parquet(f, filters=[("reg5", "==", r)]) for f in TF], ignore_index=True)
    # order: commune, then Google rows, then GBA, each in key-file order (row groups of 100,000 rows: a commune read by filter is quick)
    t = t.assign(_k=(t.kind == "gba").astype(int)).sort_values(["iso", "_k", "ord"], kind="mergesort").drop(columns="_k").reset_index(drop=True)
    assert not t.duplicated(["source", "id"]).any(), f"{r}: a key in two tiles' cores"
    n_g = pq.ParquetFile(KEYS / f"keys_google_{r}.parquet").metadata.num_rows; n_b = pq.ParquetFile(KEYS / f"keys_gba_{r}.parquet").metadata.num_rows
    assert int((t.kind == "google").sum()) == n_g and int((t.kind == "gba").sum()) == n_b, (r, len(t), n_g, n_b)
    assert (np.sort(t[t.kind == "google"].ord.values) == np.arange(n_g)).all() and (np.sort(t[t.kind == "gba"].ord.values) == np.arange(n_b)).all()
    t.to_parquet(out, index=False, row_group_size=100_000)
    say(f"pass C {r}: {len(t):,} keys, frame {int(t.in_frame.sum()):,} (Google {int(((t.kind == 'google') & t.in_frame).sum()):,}, GBA "
        f"{int(((t.kind == 'gba') & t.in_frame).sum()):,}); Google without a host {float(t[t.kind == 'google'].host_key.isna().mean()):.3f} {mins()}")
    del t
say(f"done {mins()}")
