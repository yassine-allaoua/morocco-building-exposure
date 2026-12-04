"""zone_place.py - placement and ages of every commune of the study zone from the zone frame.

Per commune: a data table (the --data json with the commune's own files filled in) -> placement.py -> age_code.py, each as its own
process (flags -I -X utf8, NUMEXPR_MAX_THREADS=1), then checked outputs and done.json. The switches of each commune come from
zone_settings.py (environment variables read by placement.py; every other ZONE_ variable is removed from the child's environment).
Resumable: a commune with done.json in the output folder is skipped. A commune whose zone frame, attributes, non-residential rows or
heights are missing is recorded 'waiting' and skipped; a failure is recorded with the log tail and skipped. Stops when the output
drive has less than 5 GB free.

--data json: every key placement.py and age_code.py read (FILES of common.py; relative paths from the json's folder), with these
per-commune keys as templates holding {iso}:
  zone_frame        folder of the commune's zone frame (exposure_final.parquet, occupancy_sys.parquet, done.json)
  product           non-residential rows of the commune (columns ci, k, rs, geometry)
  product_communes  json {iso: {"ci": <int>}, ...}
  heights           heights of the commune (columns source, id, swapped, height_m, storeys_mean, p_3plus, dist_gba_m)
and
  zone_attributes_index  json {iso: <attribute file name>} (files in the json's folder)
  tall_override          (optional) tall-buildings table; used for the communes of zone_settings.TALL_TABLE only

Usage: python -I -X utf8 zone_place.py --data <json> --out <folder> [--isos a,b] [--part i --nparts n] [--limit n]"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

pd.set_option("compute.use_numexpr", False)
pd.set_option("compute.use_bottleneck", False)
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zone_settings as ZS          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--isos", default=None)
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--nparts", type=int, default=1)
ap.add_argument("--limit", type=int, default=10 ** 9)
A = ap.parse_args()
FLAGS = ["-I", "-X", "utf8"]
QC = ["qPS", "qCH", "qAV", "qMK"]
FRAME_COLS = ["source", "id", "iso", "lon", "lat", "area_m2", "smod", *QC, "storeys_mean", "p_3plus", "gba_height_m", "n_res_bld", "home_score",
              "units", "commune_census_units", "geometry"]
OCC_COLS = ["source", "id", "iso", "band7", "isolated10", "dispersed", "score", "units_sys", "e"]
DRIVER_KEYS = ("zone_frame", "zone_attributes_index", "tall_override")
CODE = dict(code=str(HERE), **{f"sha_{n.split('.')[0]}": hashlib.sha256((HERE / n).read_bytes()).hexdigest()[:16]
                               for n in ("placement.py", "age_code.py")})
OD = Path(A.out)
OD.mkdir(parents=True, exist_ok=True)
L = []
t0 = time.time()
LOG = OD / f"zone_place_{time.strftime('%Y%m%d_%H%M%S')}_part{A.part}.txt"


def say(s=""):
    print(s, flush=True)
    L.append(str(s))
    LOG.write_text("\n".join(L) + "\n", encoding="utf-8")


def mins():
    return f"({(time.time() - t0) / 60:.1f} min)"


def data_table(path):
    """the --data json, relative paths from its folder (as common.set_data)"""
    J = json.loads(Path(path).read_text(encoding="utf-8"))
    b = Path(path).resolve().parent
    return {k: (v if os.path.isabs(v) or v.startswith("/vsi") else str(b / v)) for k, v in J.items()}


def call(script, args, log, switches):
    """one module as its own process; the commune's switches only"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ZONE_")}
    env.setdefault("NUMEXPR_MAX_THREADS", "1")
    env.update(switches)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, *FLAGS, str(HERE / script), *[str(a) for a in args]], stdout=f, stderr=subprocess.STDOUT,
                            env=env).returncode
    if rc != 0:
        tail = log.read_text(encoding="utf-8", errors="replace")[-600:]
        raise RuntimeError(f"{script} exit {rc} ({log.name}): ...{tail}")


def place_one(iso, D, od, switches):
    """data json -> placement.py -> age_code.py; returns the output paths"""
    od.mkdir(parents=True, exist_ok=True)
    dj = od / "data.json"
    dj.write_text(json.dumps(D, indent=1, sort_keys=True), encoding="utf-8")
    call("placement.py", [iso, "--data", dj, "--out", od / "placement"], od / "log_placement.txt", switches)
    pp = [od / "placement" / f"placement_{iso}{s}" for s in (".parquet", "_pieces.parquet", "_summary.json")]
    assert all(p.exists() for p in pp), f"placement outputs missing: {[p.name for p in pp if not p.exists()]}"
    call("age_code.py", [iso, "--data", dj, "--placement", od / "placement", "--out", od / "age"], od / "log_age.txt", switches)
    pa = od / "age" / f"age_{iso}.parquet"
    assert pa.exists(), "age output missing"
    return pp, pa


B = data_table(A.data)
IXP = Path(B["zone_attributes_index"])
IXA = json.loads(IXP.read_text(encoding="utf-8")) if IXP.exists() else {}
TALL = B.get("tall_override")
base = {k: v for k, v in B.items() if k not in DRIVER_KEYS}
want = set(A.isos.split(",")) if A.isos else None
cand = [i for i in sorted(ZS.ZONE_COMMUNES) if want is None or i in want][A.part::A.nparts]
say(f"zone_place.py {time.strftime('%Y-%m-%d %H:%M:%S')}: {len(cand)} communes (part {A.part} of {A.nparts}); code {CODE}; out {OD}")
n_run = 0
LOGR = []
for iso in cand:
    od = OD / iso
    if (od / "done.json").exists():
        continue
    if n_run >= A.limit:
        break
    free = shutil.disk_usage(OD).free / 1e9
    if free < 5.0:
        say(f"stop: the output drive has {free:.1f} GB free (< 5 GB)")
        break
    t1 = time.time()
    rec = dict(iso=iso)
    sw = ZS.switches(iso)
    if iso in ZS.TALL_TABLE and TALL:
        sw["ZONE_TALL_OVERRIDE"] = TALL
    try:
        fz = Path(B["zone_frame"].format(iso=iso))
        fr = json.loads((fz / "done.json").read_text()) if (fz / "done.json").exists() else {}
        if fr.get("status") != "done":
            raise RuntimeError(f"zone frame not done: {fr.get('status')}")
        P = {k: B[k].format(iso=iso) for k in ("product", "product_communes", "heights")}
        miss_in = [k for k, p in (("attributes", iso in IXA), ("product", Path(P["product"]).exists()),
                                  ("product_communes", Path(P["product_communes"]).exists()), ("heights", Path(P["heights"]).exists())) if not p]
        if not miss_in and iso not in json.loads(Path(P["product_communes"]).read_text(encoding="utf-8")):
            miss_in = ["commune in product_communes"]
        if miss_in:
            rec.update(status="waiting", why="missing " + ", ".join(miss_in))
            LOGR.append(rec)
            say(f"  {iso}: waiting ({rec['why']})")
            continue
        fe, fo = fz / "exposure_final.parquet", fz / "occupancy_sys.parquet"
        mc = [c for c in FRAME_COLS if c not in pq.read_schema(fe).names] + [c for c in OCC_COLS if c not in pq.read_schema(fo).names]
        assert not mc, f"zone frame columns missing: {mc}"
        D = dict(base, frame=str(fe), occupancy=str(fo), attributes=str(IXP.parent / IXA[iso]), **P)
        pp, pa = place_one(iso, D, od, sw)
        n_run += 1
        n_fr = pq.read_metadata(fe).num_rows
        Ag = pd.read_parquet(pa, columns=["source", "id"])
        assert len(Ag) == n_fr, f"age rows {len(Ag)} != frame rows {n_fr}"
        SM = json.loads(pp[2].read_text(encoding="utf-8"))
        rec.update(status="done", outlines=n_fr, census_villa_homes=SM.get("census_villa_homes"),
                   census_apartment_homes=SM.get("census_apartment_homes"), minutes=round((time.time() - t1) / 60, 2),
                   switches={k: ("table" if k == "ZONE_TALL_OVERRIDE" else v) for k, v in sw.items()}, **CODE)
        (od / "done.json").write_text(json.dumps(rec))
    except Exception as e:
        rec.update(status="FAILED", why=repr(e)[:400], tb=traceback.format_exc()[-800:])
    LOGR.append(rec)
    say(f"  {iso}: {rec['status']} {rec.get('why', '')} {mins()}")
if LOGR:
    pd.DataFrame(LOGR).to_csv(OD / f"run_{time.strftime('%Y%m%d_%H%M%S')}_part{A.part}.csv", index=False)
say(f"done: {sum(1 for x in LOGR if x['status'] == 'done')} communes placed this run, {sum(1 for x in LOGR if x['status'] == 'FAILED')} failed, "
    f"{sum(1 for x in LOGR if x['status'] == 'waiting')} waiting {mins()}")
