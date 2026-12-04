"""zone_heights.py - the heights input of the placement step (zone_place.py: heights_<iso>.parquet) for the zone communes,
by placement_inputs.raster_heights: GBA height raster on the Google outlines with no GBA outline, empty-ground control shapes, the band
rule + city test, own-tile reading, storeys from the storey rule (storey_params) mixed by the storey step's city weight.
Inputs per commune: the zone frame output of zone_frame.py (<out>/frame/out/<iso>/exposure_final.parquet: the whole commune frame,
unmasked, in its row order; city_w.parquet: city weight + medina flag of the storey step), gba_outlines (per commune only those whose
bounds meet the frame bounds +- 0.02 deg, a superset of raster_heights' own +- 0.01 filter, file order kept, so the result is the one
on the whole file), communes, the medina layer (medina), the GBA height tiles (0.2-degree cells '<x0>_<y1>_<x1>_<y0>_sr_ss.tif'; folder
gba_height_dir or the tiles= list, the first folder holding a cell wins as in raster_heights).
Self-check before a file is written (what placement.load asserts): a row for every frame outline; swapped rows have a non-finite frame
gba_height_m; on the other rows storeys_mean and p_3plus = the frame's within 1e-12. Also: the medina flag of storeys.medina = the
storey step's flag (city_w.parquet). Outputs in <out>/heights/.
mode=cells [regions=...]: the 0.2-degree cells the zone communes need, from the prep files (frame outlines: cell of the point on the
  outline's surface, as raster_heights' own_cell; control shapes lie inside the commune, so every cell meeting the commune polygon is
  listed as 'possible'), against the tile folders -> cells_needed.csv (iso, cell, need = outline | possible, present). No download.
mode=zone [regions=...] [isos=...] [limit=N] [tiles=dir1,dir2,...]: every commune with a zone frame (done.json) and a city_w file;
  resumable (a written heights file is skipped); a commune whose height cells are missing is recorded 'waiting' with the cell list
  (raster_heights' own assert; the list also in waiting_<iso>.json, removed once the commune is done); a failure is recorded and
  skipped. Stops when the output disk has less than 5 GB free.
[absent=<file>]: the cells listed in the file (cells the GBA height archive does not hold) give no raster reading
  (raster_heights_zone.raster_heights_absent; identical to raster_heights where no shape lies in a listed cell); per commune
  heights_notile_<iso>.csv lists the outlines in such cells and heights_<iso>.json the counts + both band readings.
Tanger-Assilah (-511-) stays out of every mode. Data json named by EXPOSURE_DATA.
Usage: python -I -X utf8 zone_heights.py mode=cells
       python -I -X utf8 zone_heights.py mode=zone [regions=MA-03] [limit=20] [tiles=<folder>,...] [absent=<file>]"""
import os, sys, json, time, shutil, traceback, ast
os.environ["NUMEXPR_MAX_THREADS"] = "1"; os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, pyarrow.parquet as pq, shapely
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
from placement_inputs import raster_heights, _cell_name
from storeys import medina
ZR = Path(common.data_path("out")); FR = ZR / "frame"; PREP = FR / "prep"; HD = ZR / "heights"; HD.mkdir(parents=True, exist_ok=True)
MEDL = common.data_path("medina")
KW = dict(a.split("=", 1) for a in sys.argv[1:]); assert set(KW) <= {"mode", "regions", "isos", "limit", "tiles", "absent"}, KW
MODE = KW.get("mode"); assert MODE in ("cells", "zone"), KW
TILES = KW["tiles"].split(",") if "tiles" in KW else [common.data_path("gba_height_dir")]
R = json.load(open(common.data_path("storey_params"), encoding="utf-8"))
ABS = None
if "absent" in KW:
    sys.path.append(str(HERE)); from raster_heights_zone import raster_heights_absent
    ABS = sorted({ln.strip() for ln in open(KW["absent"], encoding="utf-8") if ln.strip() and not ln.startswith("#")}); assert ABS, "empty absent list"
L = []; t0 = time.time()
def say(s=""):
    print(s, flush=True); L.append(str(s)); (HD / f"zone_heights_{MODE}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
def mins(): return f"({(time.time() - t0) / 60:.1f} min)"
FCOLS = ["source", "id", "iso", "lon", "lat", "smod", "gba_height_m", "storeys_mean", "p_3plus", "geometry"]
OUTC = ["source", "id", "grp", "raster_h", "dist_gba_m", "swapped", "height_source", "height_m", "storeys_mean", "p_3plus"]


class communes:
    """commune polygon per ISO, made when asked: COM[COM.ISO == iso].geometry.union_all() (one ISO at a time: the commune layer has
    79 invalid outlines, 46 in zone communes, none whose own union fails; no repair, as the release)"""
    def __init__(self):
        self.C = gpd.read_file(common.data_path("communes"))[["ISO", "geometry"]].to_crs(4326); self.g = {}
    def __getitem__(self, iso):
        if iso not in self.g: self.g[iso] = self.C[self.C.ISO == iso].geometry.union_all()
        return self.g[iso]


def tile_cells():
    """cell -> first tile path over the folders (raster_heights' own scan)"""
    T = {}
    for d in TILES:
        for p in sorted(Path(d).glob("*_sr_ss.tif")):
            T.setdefault(p.name[:-len("_sr_ss.tif")], str(p))
    return T


def own_cells(geom4326):
    """raster_heights.own_cell on outlines given in EPSG:4326 (point on the surface in EPSG:32629, back to 4326)"""
    g = gpd.GeoSeries(geom4326, crs=4326).to_crs(32629)
    pt = gpd.GeoSeries(shapely.point_on_surface(np.asarray(g.values, dtype=object)), crs=32629).to_crs(4326)
    xx = np.floor(pt.x.values / 0.2).astype(int); yy = np.ceil(pt.y.values / 0.2).astype(int)
    return np.array([_cell_name(a, b) for a, b in zip(xx, yy)], dtype=object)


class GBA:
    """GBA outlines held as WKB + bounds (row-group reads); sub(b0) = the outlines whose bounds meet b0 +- 0.02 deg, file order"""
    def __init__(self):
        pf = pq.ParquetFile(common.data_path("gba_outlines")); S, I, W, B = [], [], [], []
        for k in range(pf.num_row_groups):
            t = pf.read_row_group(k, columns=["source", "id", "geometry"]).to_pandas()
            S.append(t.source.astype(str).values); I.append(t.id.astype(str).values); W.append(t.geometry.values)
            B.append(shapely.bounds(shapely.from_wkb(t.geometry.values)))
        self.s, self.i, self.w, self.b = np.concatenate(S), np.concatenate(I), np.concatenate(W), np.concatenate(B)
    def sub(self, b0, pad=0.02):
        m = (self.b[:, 2] >= b0[0] - pad) & (self.b[:, 0] <= b0[2] + pad) & (self.b[:, 3] >= b0[1] - pad) & (self.b[:, 1] <= b0[3] + pad)
        j = np.nonzero(m)[0]
        return gpd.GeoDataFrame({"source": self.s[j], "id": self.i[j]}, geometry=shapely.from_wkb(self.w[j]), crs=4326)


def heights_of(F, CW, B, cgeom):
    """one commune: F = its whole frame (exposure_final order), CW = city weight file; returns the heights frame (self-checked)"""
    F = F.reset_index(drop=True); F["id"] = F.id.astype(str); F["source"] = F.source.astype(str)
    CW = CW.copy(); CW["id"] = CW.id.astype(str); CW["source"] = CW.source.astype(str)
    cw = CW.set_index(CW.source + "|" + CW.id).reindex(F.source + "|" + F.id); assert cw.city_w.notna().all(), "city weight missing for a frame outline"
    med = medina(F.lon.values, F.lat.values, str(MEDL)); assert (med == cw.medina.values.astype(bool)).all(), "storeys.medina differs from the storey step's medina flag"
    if ABS is None:
        H = raster_heights(F[["source", "id", "smod", "gba_height_m", "geometry"]], B, cgeom, TILES, cw.city_w.values.astype(float), med, R)
        ia, nt = {}, np.zeros(len(F), bool)
    else:
        H, ia, nt = raster_heights_absent(F[["source", "id", "smod", "gba_height_m", "geometry"]], B, cgeom, TILES, cw.city_w.values.astype(float), med, R, ABS)
        assert not H.swapped.values[nt].any() and not np.isfinite(H.raster_h.values[nt]).any(), "an outline in an absent cell has a raster reading"
    assert list(H.columns) == OUTC and len(H) == len(F) and (H.source.values == F.source.values).all() and (H.id.values == F.id.values).all()
    sw = H.swapped.values.astype(bool); assert H.swapped.notna().all()
    assert not np.isfinite(F.gba_height_m.values.astype(float)[sw]).any(), "a swapped outline has a frame GBA height"
    e1 = float(np.max(np.abs(H.storeys_mean.values[~sw] - F.storeys_mean.values[~sw]), initial=0.0))
    e2 = float(np.max(np.abs(H.p_3plus.values[~sw] - F.p_3plus.values[~sw]), initial=0.0))
    assert e1 <= 1e-12 and e2 <= 1e-12, f"heights step storeys differ from the frame's on unswapped outlines ({e1:.1e}, {e2:.1e})"
    return H, dict(outlines=len(H), swapped=int(sw.sum()), group_C=int((H.grp == "C").sum()), max_err_storeys=e1, max_err_p3=e2, **ia), nt


# =====================================================================================================================================
if MODE == "cells":
    CM = communes(); T = tile_cells(); rows = []
    REGS = sorted(f.stem.split("_")[1] for f in PREP.glob("prep_MA-*.parquet")); assert REGS, "no prep files"
    REG = KW["regions"].split(",") if "regions" in KW else REGS
    for r in REG:
        P = pd.read_parquet(PREP / f"prep_{r}.parquet", columns=["iso", "in_frame", "in15", "geometry"])   # pandas file, geometry = WKB 4326
        P = P[P.in_frame.astype(bool) & ~P.in15.astype(bool)]
        for iso, g in P.groupby("iso", sort=True):
            if "-511-" in iso: continue
            oc = set(own_cells(shapely.from_wkb(g.geometry.values)))
            x0, y0, x1, y1 = CM[iso].bounds
            pc = {_cell_name(a, b) for a in range(int(np.floor(x0 / 0.2)), int(np.floor(x1 / 0.2)) + 1)
                  for b in range(int(np.ceil(y0 / 0.2)), int(np.ceil(y1 / 0.2)) + 1)
                  if shapely.intersects(CM[iso], shapely.box(a * 0.2, (b - 1) * 0.2, (a + 1) * 0.2, b * 0.2))}
            rows += [dict(iso=iso, cell=c, need="outline", present=c in T) for c in sorted(oc)]
            rows += [dict(iso=iso, cell=c, need="possible", present=c in T) for c in sorted(pc - oc)]
        say(f"{r}: {P.iso.nunique()} communes {mins()}")
    D = pd.DataFrame(rows); HD.mkdir(parents=True, exist_ok=True); D.to_csv(HD / "cells_needed.csv", index=False)
    o = D[D.need == "outline"]; p_ = D[D.need == "possible"]
    say(f"cells holding zone frame outlines: {o.cell.nunique():,} ({o[~o.present].cell.nunique():,} without a tile); "
        f"communes with every outline cell present {int(o.groupby('iso').present.all().sum())} of {o.iso.nunique()}; "
        f"'possible' cells (commune area only) {p_.cell.nunique():,} ({p_[~p_.present].cell.nunique():,} without a tile); wrote cells_needed.csv")
    sys.exit(0)

CM = communes(); B = GBA(); say(f"zone_heights.py mode={MODE} {time.strftime('%Y-%m-%d %H:%M:%S')}: GBA outlines {len(B.s):,}; tile folders {TILES} {mins()}")
if ABS is not None: say(f"absent cells (no raster reading; raster_heights_zone): {len(ABS)} from {KW['absent']}")

# =====================================================================================================================================
# mode=zone
HD.mkdir(parents=True, exist_ok=True); FO = FR / "out"
REG = set(KW["regions"].split(",")) if "regions" in KW else None; WANT = set(KW["isos"].split(",")) if "isos" in KW else None
LIM = int(KW.get("limit", 10 ** 9)); n_run = 0; LOGR = []
cand = sorted(p.parent.name for p in FO.glob("MA-*/done.json"))
cand = [i for i in cand if "-511-" not in i and (REG is None or i[:5] in REG) and (WANT is None or i in WANT)]
say(f"{len(cand)} communes with a zone frame")
for iso in cand:
    out = HD / f"heights_{iso}.parquet"
    if out.exists(): continue
    if n_run >= LIM: break
    free = shutil.disk_usage(HD).free / 1e9
    if free < 5.0: say(f"stop: the output disk has {free:.1f} GB free (< 5 GB)"); break
    t1 = time.time(); rec = dict(iso=iso)
    try:
        if json.loads((FO / iso / "done.json").read_text()).get("status") != "done": raise RuntimeError("zone frame not done")
        if not (FO / iso / "city_w.parquet").exists(): raise RuntimeError("no city_w.parquet (zone frame made before the city weight was saved)")
        F = gpd.read_parquet(FO / iso / "exposure_final.parquet", columns=FCOLS)
        try:
            H, info, nt = heights_of(F, pd.read_parquet(FO / iso / "city_w.parquet"), B.sub(F.total_bounds), CM[iso])
        except AssertionError as e:
            if str(e).startswith("no height tile for cells"):
                miss = ast.literal_eval(str(e)[len("no height tile for cells "):]); assert isinstance(miss, list) and miss, str(e)[:200]
                (HD / f"waiting_{iso}.json").write_text(json.dumps(dict(iso=iso, cells=miss)))
                rec.update(status="waiting", why=str(e)[:600]); LOGR.append(rec); say(f"  {iso}: waiting ({str(e)[:160]})"); continue
            raise
        if nt.any(): H.loc[nt, ["source", "id"]].to_csv(HD / f"heights_notile_{iso}.csv", index=False)   # written before the heights file
        n_run += 1; tmp = out.with_suffix(".tmp"); H.to_parquet(tmp, index=False); tmp.replace(out)
        (HD / f"waiting_{iso}.json").unlink(missing_ok=True)
        rec.update(status="done", minutes=round((time.time() - t1) / 60, 2), **info)
        (HD / f"heights_{iso}.json").write_text(json.dumps(rec))
    except Exception as e:
        rec.update(status="FAILED", why=repr(e)[:400], tb=traceback.format_exc()[-800:])
    LOGR.append(rec); say(f"  {iso}: {rec['status']} {rec.get('why', '')} {mins()}")
if LOGR: pd.DataFrame(LOGR).to_csv(HD / f"run_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)
say(f"done: {sum(1 for x in LOGR if x['status'] == 'done')} communes this run, {sum(1 for x in LOGR if x['status'] == 'FAILED')} failed, "
    f"{sum(1 for x in LOGR if x['status'] == 'waiting')} waiting {mins()}")
