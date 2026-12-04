"""zone_gpu_features.py - DINOv2-B image features of the zone frame buildings outside the 15 labelled communes, on a GPU,
reading ONLY a local folder of imagery tiles (no download in this code). Method: Esri World Imagery Wayback release 64776, zoom 18,
77 m square -> 224 px bicubic, DINOv2 ViT-B/14 (local hub code dinov2_repo + weights dinov2_weights), class token + mean of the
normalised patch tokens whose centre lies inside the outline (2 x 2 centre patches if none, flagged), TF32 off, fp32. Decoder: Pillow
12.0.0 with IJG libjpeg 9 (not libjpeg-turbo) installed in PIL12_DIR (asserted before anything else), the decoder of the published
features. Crops and masks are made in DataLoader worker processes; the forward pass and the masked mean run on the GPU.
CHECK TILES: before each region, every tile its keys need is in the tile folder or listed in <tile dir>/tiles_none.csv (x, y: tiles
the imagery service does not have); any other missing tile stops the run.
Keys: the zone key files (zone_keys_dir: keys_google_<region>.parquet, keys_gba_<region>.parquet; GBA rows without a Google >= 0.70
point inside, the frame rule). Resumable (a part on disk is skipped; parts are written atomically).
Output: <out dir>/<region>/part_<gob|gba>_<nnnn>.npz with source, id, esri_cls, esri_fp, esri_fallback, esri_missing_tiles (numeric
and unicode arrays only: loads with allow_pickle=False); <out dir>/log.txt; <out dir>/speed_run_<time>.json. zone_frame.py reads the
parts from its feat= folder (default zone_features_dir).
Usage: PIL12_DIR=<dir> EXPOSURE_DATA=<json> python zone_gpu_features.py <tile dir> <out dir> mode=run [part=5000] [batch=64]
       [workers=<cpu-1>] [regions=MA-03,MA-04]
Imagery terms: the tiles are not part of this repository; obtain them under the provider's terms."""
import os, sys
sys.path.insert(0, os.environ["PIL12_DIR"])
import PIL
from PIL import features
assert PIL.__file__.startswith(os.environ["PIL12_DIR"]) and PIL.__version__ == "12.0.0" and features.version("jpg") == "9.0" \
    and not features.check_feature("libjpeg_turbo"), f"decoder check failed: {PIL.__file__} {PIL.__version__} {features.version('jpg')}"
import math, time, json
from pathlib import Path
import numpy as np, pandas as pd, shapely, torch, torchvision
from PIL import Image
from shapely.geometry import Point

TILES, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
KEYS = Path(common.data_path("zone_keys_dir"))
KW = dict(a.split("=", 1) for a in sys.argv[3:]); assert set(KW) <= {"mode", "part", "batch", "workers", "regions"}, KW
MODE = KW.get("mode", "run"); assert MODE == "run", MODE
PART, BATCH = int(KW.get("part", 5000)), int(KW.get("batch", 64))
WORKERS = int(KW.get("workers", max(1, (os.cpu_count() or 2) - 1)))
Z, TS, WIN, PX, PATCH = 18, 256, 77.0, 224, 14
LOG = open(OUT / "log.txt", "a", encoding="utf-8")
def say(s):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()

# ---- method (tile(): local folder only, never a download)
def tile(x, y):
    p = TILES / f"{Z}_{x}_{y}.jpg"
    return p if p.exists() and p.stat().st_size > 500 else None
def gpx(lat, lon):
    n = 2 ** Z * TS; return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
def tiles_of(lat, lon):
    mpp = 156543.03392 * math.cos(math.radians(lat)) / 2 ** Z; half = WIN / 2 / mpp; gx, gy = gpx(lat, lon)
    x0, y0, x1, y1 = int(gx - half), int(gy - half), int(gx + half), int(gy + half)
    return [(tx, ty) for tx in range(x0 // TS, x1 // TS + 1) for ty in range(y0 // TS, y1 // TS + 1)]
def crop(lat, lon, keep_canvas=False):
    mpp = 156543.03392 * math.cos(math.radians(lat)) / 2 ** Z; half = WIN / 2 / mpp; gx, gy = gpx(lat, lon)
    x0, y0, x1, y1 = int(gx - half), int(gy - half), int(gx + half), int(gy + half); can = Image.new("RGB", (x1 - x0, y1 - y0)); miss = 0
    for tx in range(x0 // TS, x1 // TS + 1):
        for ty in range(y0 // TS, y1 // TS + 1):
            p = tile(tx, ty)
            if p:
                with Image.open(p) as t: can.paste(t.convert("RGB"), (tx * TS - x0, ty * TS - y0))
            else: miss += 1
    if keep_canvas: return can, can.resize((PX, PX), Image.BICUBIC), miss
    return can.resize((PX, PX), Image.BICUBIC), (x0, y0, (x1 - x0) / PX), miss
def mask(geom, frame, patch):
    G = PX // patch; x0, y0, s = frame; polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    px = [shapely.Polygon([((gpx(la, lo)[0] - x0) / s, (gpx(la, lo)[1] - y0) / s) for lo, la in p.exterior.coords]) for p in polys]
    m = np.array([[any(q.contains(Point((c + .5) * patch, (r + .5) * patch)) for q in px) for c in range(G)] for r in range(G)]).ravel()
    fb = not m.any()
    if fb: m = np.zeros((G, G), bool); m[G // 2 - 1:G // 2 + 1, G // 2 - 1:G // 2 + 1] = True; m = m.ravel()
    return m, fb
N2 = torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)); TT = torchvision.transforms.functional

class Crops(torch.utils.data.Dataset):
    """item i: normalised crop tensor, outline mask, fallback flag, missing-tile count (made in a worker process)"""
    def __init__(self, lats, lons, geoms): self.lat, self.lon, self.geo = lats, lons, geoms
    def __len__(self): return len(self.lat)
    def __getitem__(self, i):
        im, frame, miss = crop(float(self.lat[i]), float(self.lon[i])); mk, fb = mask(shapely.from_wkb(self.geo[i]), frame, PATCH)
        return N2(TT.to_tensor(im)), torch.from_numpy(mk), int(fb), int(miss)

# ---- device and model (fp32, TF32 off)
assert torch.cuda.is_available(), "no CUDA device: stop (this script is for the GPU machine)"
dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
v2 = torch.hub.load(str(common.data_path("dinov2_repo")), "dinov2_vitb14", source="local", pretrained=False)
v2.load_state_dict(torch.load(common.data_path("dinov2_weights"), map_location="cpu")); v2 = v2.eval().to(dev)
say(f"START mode {MODE} | decoder Pillow {PIL.__version__} jpg {features.version('jpg')} turbo False | torch {torch.__version__} "
    f"cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)} | cpus {os.cpu_count()} workers {WORKERS} | batch {BATCH} part {PART}")

NONE = set(map(tuple, pd.read_csv(TILES / "tiles_none.csv")[["x", "y"]].values.tolist())) if (TILES / "tiles_none.csv").exists() else set()
def gate_tiles(K, what):
    need = sorted({t for la, lo in zip(K.lat.values, K.lon.values) for t in tiles_of(la, lo)})
    gone = [t for t in need if t not in NONE and tile(*t) is None]
    say(f"CHECK TILES {what}: {len(K):,} keys need {len(need):,} tiles; listed none {sum(t in NONE for t in need):,}; missing {len(gone):,}")
    assert not gone, f"CHECK TILES {what}: {len(gone)} tiles missing from the tile folder (first {gone[:5]}): stop"

def save(f, A, cls_, fp_, fbk, mis):
    tmp = f.with_name(f.name + ".tmp.npz")
    np.savez_compressed(tmp, source=A.source.values.astype(str), id=A.id.values.astype(str), esri_cls=cls_, esri_fp=fp_, esri_fallback=fbk,
                        esri_missing_tiles=mis)
    os.replace(tmp, f)

def keys(r, src, in15=False, iso=None):
    K = pd.read_parquet(KEYS / f"keys_{'google' if src == 'gob' else 'gba'}_{r}.parquet")
    K["id"] = K.id.astype(str); assert (K.source == "gob").all() == (src == "gob")
    if src == "gba": K = K[K.gmax_conf < 0.70]                       # frame rule: GBA polygons without a Google >= 0.70 point inside
    K = K[K.in15 == in15] if iso is None else K[K.iso == iso]
    return K.reset_index(drop=True)

def stream(K, parts, folder, src, tm):
    """one DataLoader over the rows of the parts still to do (in order); one part's buffers at a time (memory stays at one part), each part
    saved as soon as its rows are complete"""
    rows = np.concatenate([np.arange(pi * PART, min(len(K), (pi + 1) * PART)) for pi in parts]); n = len(rows)
    sizes = [min(len(K), (pi + 1) * PART) - pi * PART for pi in parts]; ends = np.cumsum(sizes)
    dl = torch.utils.data.DataLoader(Crops(K.lat.values[rows], K.lon.values[rows], K.geometry.values[rows]), batch_size=BATCH, shuffle=False,
                                     num_workers=WORKERS, pin_memory=True, prefetch_factor=4 if WORKERS > 0 else None)
    def buf(m): return [np.zeros((m, 768), np.float32), np.zeros((m, 768), np.float32), np.zeros(m, np.int16), np.zeros(m, np.int16)]
    k, i0, tw, t0 = 0, 0, time.time(), time.time(); cur = buf(sizes[0])
    for x, mk, fb, ms in dl:
        tg = time.time()
        with torch.no_grad(): o = v2.forward_features(x.to(dev, non_blocking=True))
        c2, t2 = o["x_norm_clstoken"].float().cpu().numpy(), o["x_norm_patchtokens"].float().cpu().numpy(); mk, fb, ms = mk.numpy(), fb.numpy(), ms.numpy()
        te = time.time(); tm["wait"] += tg - tw; tm["gpu"] += te - tg
        for j in range(len(c2)):
            r = i0 - (0 if k == 0 else ends[k - 1])
            cur[0][r] = c2[j]; cur[1][r] = t2[j][mk[j]].mean(0); cur[2][r] = fb[j]; cur[3][r] = ms[j]; i0 += 1
            if i0 == ends[k]:
                b0 = 0 if k == 0 else ends[k - 1]; A = K.iloc[rows[b0:ends[k]]].reset_index(drop=True)
                save(folder / f"part_{src}_{parts[k]:04d}.npz", A, *cur); el = time.time() - t0
                say(f"{folder.name} {src} part {parts[k] + 1} saved | {ends[k]:,}/{n:,} rows of this pass | {el / ends[k] * 1000:.1f} ms/building | "
                    f"data wait {tm['wait']:.0f} s, GPU {tm['gpu']:.0f} s | fallback {int(cur[2].sum())} | missing-tile crops {int((cur[3] > 0).sum())}")
                k += 1
                if k < len(parts): cur = buf(sizes[k])
        tw = time.time()
    assert i0 == n and k == len(parts)
    return n

REG = KW["regions"].split(",") if "regions" in KW else sorted(f.stem.split("_")[-1] for f in KEYS.glob("keys_google_MA-*.parquet"))
tm = {"wait": 0.0, "gpu": 0.0}; t0 = time.time(); done = 0
for r in REG:
    for src in ("gob", "gba"):
        K = keys(r, src); gate_tiles(K, f"{r} {src}"); (OUT / r).mkdir(exist_ok=True)
        todo = [pi for pi in range((len(K) + PART - 1) // PART) if not (OUT / r / f"part_{src}_{pi:04d}.npz").exists()]
        say(f"{r} {src}: {len(K):,} keys, {len(todo)} parts to do")
        if todo: done += stream(K, todo, OUT / r, src, tm)
el = time.time() - t0
(OUT / f"speed_{MODE}_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(dict(
    mode=MODE, gpu=torch.cuda.get_device_name(0), cpus=os.cpu_count(), workers=WORKERS, batch=BATCH, buildings=done, seconds=round(el, 1),
    ms_per_building=round(el / max(done, 1) * 1000, 2), data_wait_s=round(tm["wait"], 1), gpu_s=round(tm["gpu"], 1)), indent=1))
say(f"END mode {MODE}: {done:,} buildings in {el / 60:.1f} min" + (f" = {el / done * 1000:.1f} ms/building" if done else ""))
