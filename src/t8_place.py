"""t8_place.py - placement and ages of one Table 8 case on the 15 communes: placement.py -> age_code.py per commune, each as its own
process, with the switches of t8_common_rules.switches (ZONE_MIN50_HARD=1 everywhere, ZONE_MIN_AREA=20 in the urban communes; every
other ZONE_ variable removed).
Data table per commune: the 14 demonstration communes take the release data table (key demo_data, a data json) with the young-house
shares of the zone (key house_young_shares); the study-zone commune takes the data table of the zone placement (key zone_place_data:
the --data json of zone_place.py, with its per-commune files filled in as zone_place.py does).
Frame, occupancy, heights and storey parameters come from the case folders (t8_common_rules). Case sfr (apartment size S from the
final model's own buildings): share rows = the commune's base frame rows with residential weight > 0, and in the urban communes
without the outlines under 20 m2 (they are not buildings under the first rule).
Outputs: <table8_place of the case>/<iso>/{placement,age}/, data.json, done.json. Resumable.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 t8_place.py <case> [isos=a,b] [workers=3]"""
import os
import sys
import json
import time
import hashlib
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ["NUMEXPR_MAX_THREADS"] = "1"
import pandas as pd                 # noqa: E402
pd.set_option("compute.use_numexpr", False)
pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t8_common_rules import *      # noqa: E402,F401,F403
from t8_common_rules import common, CASES, ISOS, SIDI, POP, NEWKEY, frame_case, frame_dir, heights_dir, place_dir, urban_isos, switches   # noqa: E402

FLAGS = ["-I", "-X", "utf8"]
DRIVER_KEYS = ("zone_frame", "zone_attributes_index", "tall_override")
case = sys.argv[1]
C = CASES[case]
fc = frame_case(case)
KW = dict(a.split("=", 1) for a in sys.argv[2:])
assert set(KW) <= {"isos", "workers"}
WANT = KW["isos"].split(",") if "isos" in KW else ISOS
POD = place_dir(case)
POD.mkdir(parents=True, exist_ok=True)
L = []
t0 = time.time()
LOG = POD / f"t8_place_{case}_{time.strftime('%Y%m%d_%H%M%S')}.txt"


def say(s=""):
    print(s, flush=True)
    L.append(str(s))
    LOG.write_text("\n".join(L) + "\n", encoding="utf-8")


URB = urban_isos()
CODE = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()[:16] for n in ("placement.py", "apartment_cap.py", "age_code.py")}


def resolved(path):
    """a data json, relative paths from its folder (as common.set_data)"""
    J = json.loads(Path(path).read_text(encoding="utf-8"))
    b = Path(path).resolve().parent
    return {k: (v if os.path.isabs(v) or v.startswith("/vsi") else str(b / v)) for k, v in J.items()}


def demo_table():
    """the data table of a demonstration commune"""
    D = resolved(common.data_path("demo_data"))
    D["house_young_shares"] = common.data_path("house_young_shares")
    return D


def zone_table(iso):
    """the data table zone_place.py writes for a study-zone commune"""
    B = resolved(common.data_path("zone_place_data"))
    ixp = Path(B["zone_attributes_index"])
    ixa = json.loads(ixp.read_text(encoding="utf-8"))
    D = {k: v for k, v in B.items() if k not in DRIVER_KEYS}
    fz = Path(B["zone_frame"].format(iso=iso))
    D.update(frame=str(fz / "exposure_final.parquet"), occupancy=str(fz / "occupancy_sys.parquet"), attributes=str(ixp.parent / ixa[iso]),
             **{k: B[k].format(iso=iso) for k in ("product", "product_communes", "heights")})
    return D


def env_of(iso):
    env = dict(os.environ)
    env["NUMEXPR_MAX_THREADS"] = "1"
    for k in POP:
        env.pop(k, None)
    env.update(switches(iso, URB))
    return env


def call(script, args, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, *FLAGS, str(HERE / script), *[str(a) for a in args]], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        raise RuntimeError(f"{script} exit {rc} ({log}): ...{log.read_text(encoding='utf-8', errors='replace')[-700:]}")


def sfr_inputs(iso, od):
    F = pd.read_parquet(frame_dir("base", iso) / "exposure_final.parquet",
                        columns=["iso", "source", "id", "n_res_bld", "qPS", "qCH", "qAV", "qMK", "storeys_mean", "area_m2", "smod", "p_3plus"])
    F = F[F.n_res_bld > 0]
    if iso in URB:
        F = F[~(F.area_m2.values.astype(float) < 20.0)]   # same test as placement.py (area_m2 < ZONE_MIN_AREA)
    F = F.reset_index(drop=True)
    F["id"] = F.id.astype(str)
    F["kind"] = "frame"
    d = od / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    assert not F.duplicated(["source", "id"]).any()
    F.rename(columns={"area_m2": "area"})[["iso", "kind", "source", "id", "area", "smod"]].to_parquet(d / "share_keys.parquet", index=False)
    F.rename(columns={"n_res_bld": "W", "storeys_mean": "st"})[["iso", "W", "qPS", "qCH", "qAV", "qMK", "st"]].to_parquet(d / "share_rows.parquet", index=False)
    F[["source", "id", "kind", "p_3plus"]].to_parquet(d / "predictions.parquet", index=False)
    return dict(share_keys=str(d / "share_keys.parquet"), share_rows=str(d / "share_rows.parquet"), predictions=str(d / "predictions.parquet"))


def one(iso):
    od = POD / iso
    if (od / "done.json").exists():
        return None
    t1 = time.time()
    rec = dict(iso=iso, case=case)
    env = env_of(iso)
    try:
        D = zone_table(iso) if iso == SIDI else demo_table()
        fo = frame_dir(case, iso)
        hd = heights_dir(case)
        D.update(frame=str(fo / "exposure_final.parquet"), occupancy=str(fo / "occupancy_sys.parquet"),
                 heights=str(hd / f"heights_{iso}.parquet"), storey_params=str(hd / "storey_params.json"))
        assert all(Path(D[k]).exists() for k in ("frame", "occupancy", "heights", "storey_params")), "case inputs missing"
        if C.get("sfr"):
            D.update(sfr_inputs(iso, od))
        od.mkdir(parents=True, exist_ok=True)
        dj = od / "data.json"
        dj.write_text(json.dumps(D, indent=1, sort_keys=True), encoding="utf-8")
        call("placement.py", [iso, "--data", dj, "--out", od / "placement"], od / "log_placement.txt", env)
        pp = [od / "placement" / f"placement_{iso}{s}" for s in (".parquet", "_pieces.parquet", "_summary.json")]
        assert all(p.exists() for p in pp)
        call("age_code.py", [iso, "--data", dj, "--placement", od / "placement", "--out", od / "age"], od / "log_age.txt", env)
        assert (od / "age" / f"age_{iso}.parquet").exists()
        SM = json.loads(pp[2].read_text(encoding="utf-8"))
        rec.update(status="done", code_sha=CODE, ZONE_MIN_AREA=env.get("ZONE_MIN_AREA"), ZONE_MIN50_HARD=env.get("ZONE_MIN50_HARD"),
                   homes_placed=SM.get("homes_placed"), census_homes=SM.get("census_homes"), homes_without_place=SM.get("homes_without_place"),
                   hard_min=SM.get(NEWKEY), minutes=round((time.time() - t1) / 60, 2))
        (od / "done.json").write_text(json.dumps(rec, default=str))
    except Exception as e:
        rec.update(status="FAILED", why=repr(e)[:900], minutes=round((time.time() - t1) / 60, 2))
    return rec


say(f"t8_place.py case {case} {C}: frame / heights of case {fc}; code {CODE}; ZONE_MIN50_HARD=1 all, ZONE_MIN_AREA=20 in {URB}; communes {len(WANT)}")
with ThreadPoolExecutor(max_workers=int(KW.get("workers", 3))) as ex:
    R = [r for r in ex.map(one, WANT) if r is not None]
for r in R:
    say(f"  {r['iso']}: {r}")
if R:
    pd.DataFrame(R).to_csv(POD / f"run_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)
nf = sum(r["status"] == "FAILED" for r in R)
say(f"t8_place {case}: done {sum(r['status'] == 'done' for r in R)}, failed {nf} ({(time.time() - t0) / 60:.1f} min)")
sys.exit(1 if nf else 0)
