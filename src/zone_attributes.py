"""zone_attributes.py - building attributes of the zone frame outlines, made by full_wrap.py (event_attributes.py with the
patches for the combined outline layer; run as a subprocess per batch) on key tables written from the prep files of zone_frame_prep.py
(<out>/frame/prep): source, id, lon, lat, iso, region, urban, mountain, smod, kapos, host_key, geometry (WKB 4326; full_wrap.py takes
the Google outline from it and the GBA outline from gba_outlines). Writes <out>/frame/attr/zone/ (attr_<region>_<batch>.parquet and
iso_batch.json: commune -> attribute file).
Every attribute is per building (point samples, nearest features, the national GBA point density), so the batch split does not change
a value; batches are spatially compact (communes sorted by 0.5-degree latitude strip, then longitude; at most cap keys and span degrees
across) because event_attributes.py reads the OBAT layer in the batch's bounding box. Only frame outlines (in_frame) get attributes.
Communes: every zone commune outside the 15 labelled communes (in15). Resumable (a batch with its done marker is skipped); a failed
batch is recorded in failures_<time>.csv and skipped. part=i nparts=N runs only the batches whose number (counted over the regions in
order) is i mod N, with its own log; the plain run afterwards finds every batch done and writes iso_batch.json.
Usage (data json named by EXPOSURE_DATA): python -I -X utf8 zone_attributes.py mode=zone [regions=MA-03] [cap=250000] [span=1.0] [part=i nparts=N]"""
import sys, json, time, subprocess
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
PY = sys.executable; PREP = Path(common.data_path("out")) / "frame" / "prep"; AD = Path(common.data_path("out")) / "frame" / "attr"; AD.mkdir(parents=True, exist_ok=True)
KW = dict(a.split("=", 1) for a in sys.argv[1:]); assert set(KW) <= {"mode", "regions", "cap", "span", "part", "nparts"} and KW.get("mode") == "zone", KW
WORKER = "part" in KW; assert WORKER == ("nparts" in KW) and (not WORKER or KW["mode"] == "zone")
PART, NPARTS = (int(KW["part"]), int(KW["nparts"])) if WORKER else (0, 1); assert 0 <= PART < NPARTS
MODE = KW["mode"]; CAP = int(KW.get("cap", 250_000)); SPAN = float(KW.get("span", 1.0))
L = []; t0 = time.time()
def say(s=""):
    print(s, flush=True); L.append(str(s)); (AD / f"zone_attributes_{MODE}{f'_part{PART}' if WORKER else ''}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
def mins(): return f"({(time.time() - t0) / 60:.1f} min)"
KCOLS = ["source", "id", "lon", "lat", "iso", "region", "urban", "mountain", "smod", "kapos", "host_key", "geometry"]
REGS = sorted(f.stem.split("_")[1] for f in PREP.glob("prep_MA-*.parquet")); assert REGS, "no prep files: run zone_frame_prep.py mode=zone first"
REG = KW["regions"].split(",") if "regions" in KW else REGS; assert set(REG) <= set(REGS), (REG, REGS)

def plan(r, want):
    """batches of one region: communes (frame rows only) sorted by 0.5-deg latitude strip then longitude, greedy under CAP keys / SPAN deg"""
    P = pd.read_parquet(PREP / f"prep_{r}.parquet", columns=["iso", "lon", "lat", "in_frame", "in15"]); P = P[P.in_frame.astype(bool)]
    P = P[P.iso.isin(want(P))]
    c = P.groupby("iso").agg(n=("lon", "size"), x0=("lon", "min"), x1=("lon", "max"), y0=("lat", "min"), y1=("lat", "max"),
                             xm=("lon", "mean"), ym=("lat", "mean"))
    c = c.assign(strip=np.floor(c.ym / 0.5)).sort_values(["strip", "xm"], kind="mergesort"); out, cur = [], None
    for iso, q in c.iterrows():
        if cur is not None:
            nb = (min(cur["x0"], q.x0), min(cur["y0"], q.y0), max(cur["x1"], q.x1), max(cur["y1"], q.y1))
            if cur["n"] + q.n <= CAP and nb[2] - nb[0] <= SPAN and nb[3] - nb[1] <= SPAN:
                cur["isos"].append(iso); cur["n"] += int(q.n); cur.update(x0=nb[0], y0=nb[1], x1=nb[2], y1=nb[3]); continue
            out.append(cur)
        cur = dict(region=r, isos=[iso], n=int(q.n), x0=q.x0, y0=q.y0, x1=q.x1, y1=q.y1)
    if cur is not None: out.append(cur)
    return out

def run_batch(b, name, od):
    """keys table -> full_wrap.py subprocess -> checked attribute file; returns the attribute frame"""
    out, done = od / f"attr_{name}.parquet", od / f"attr_{name}.done"
    if done.exists(): return pd.read_parquet(out)
    K = pd.read_parquet(PREP / f"prep_{b['region']}.parquet", columns=KCOLS + ["in_frame"], filters=[("iso", "in", b["isos"])])
    K = K[K.in_frame.astype(bool)].drop(columns="in_frame").reset_index(drop=True)
    K = K.astype({"smod": "int16", "kapos": "int8", "urban": bool, "mountain": bool}); assert len(K) == b["n"], (name, len(K), b["n"])
    kf = od / f"keys_{name}.parquet"; K.to_parquet(kf, index=False)
    with open(od / f"log_{name}.txt", "w", encoding="utf-8") as lg:
        rc = subprocess.run([PY, "-I", "-X", "utf8", str(HERE / "full_wrap.py"), str(kf), str(out)], stdout=lg, stderr=subprocess.STDOUT).returncode
    if rc != 0: raise RuntimeError(f"full_wrap.py exit {rc} (log_{name}.txt)")
    A = pd.read_parquet(out); A["id"] = A.id.astype(str)
    assert len(A) == len(K) and (A.source.values == K.source.values).all() and (A.id.values == K.id.values).all(), f"{name}: rows differ from keys"
    kf.unlink(); done.write_text(json.dumps(dict(isos=b["isos"], n=len(A), made=time.strftime("%Y-%m-%d %H:%M:%S"))))
    return A

def coverage(A):
    return " / ".join(f"{c} {A[c].notna().mean():.3f}" for c in ("gba_height_m", "obat_use", "wsf_first_year", "elev_m", "census_rural_dwelling_norm"))

# =====================================================================================================================================
od = AD / "zone"; od.mkdir(parents=True, exist_ok=True); IX = od / "iso_batch.json"; ix = json.loads(IX.read_text()) if IX.exists() else {}
fails = []; gi = -1
for r in REG:
    B = plan(r, lambda P: set(P.iso[~P.in15.astype(bool)]))
    say(f"{r}: {sum(len(b['isos']) for b in B)} communes in {len(B)} batches, {sum(b['n'] for b in B):,} frame outlines {mins()}")
    for i, b in enumerate(B):
        name = f"{r}_{i:03d}"; gi += 1
        if WORKER and gi % NPARTS != PART: continue
        try:
            A = run_batch(b, name, od)
        except Exception as e:
            fails.append(dict(batch=name, isos=" ".join(b["isos"]), error=repr(e)[:300])); say(f"  {name}: FAILED {e!r} (recorded, skipped)"); continue
        for iso in b["isos"]: ix[iso] = f"attr_{name}.parquet"
        if not WORKER: IX.write_text(json.dumps(ix, indent=0))
        say(f"  {name}: {len(b['isos'])} communes, {len(A):,} outlines; coverage {coverage(A)} {mins()}")
if fails: pd.DataFrame(fails).to_csv(od / f"failures_{time.strftime('%Y%m%d_%H%M%S')}{f'_part{PART}' if WORKER else ''}.csv", index=False)
say(f"done: {len(ix)} communes with attributes, {len(fails)} batches failed {mins()}")
