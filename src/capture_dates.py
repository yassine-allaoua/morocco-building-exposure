"""capture_dates.py - capture dates of the zoom-18 imagery (paper 2.3): one sample building per commune of the study zone (drawn at random
among the commune's sample buildings, seed 20261113; the drawn points are an input, capture_points, deposited with their dates), dated by
the imagery provider's capture-date metadata (no image is read or downloaded).

  fetch    the capture-date record of each point: Esri World_Imagery_Metadata_2023_r08, layer 5 (the 60 cm level = zoom 18), identify at
           the point; 4 parallel requests, 3 tries; resumable (answered points in the output are kept, failed ones tried again)
           -> capture_points.csv
  summary  the dates of the zone communes against the imagery release (2023-08-31) and the census (2024-09-01): ages, shares before
           2015 / 2018 / 2020, capture years, by commune and weighted by the commune's GBA outlines N_c; source resolution and sensor;
           by region; the worked-example communes -> capture_summary.txt

Input (names in common.FILES): capture_points (iso, source, id, lon, lat, N_c, region; with the dates for summary), zone_communes,
product_communes.
Usage: python capture_dates.py fetch|summary --data D --out O"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import set_data, data_path          # noqa: E402

URL = "https://metadata.maptiles.arcgis.com/arcgis/rest/services/World_Imagery_Metadata_2023_r08/MapServer/identify"
REL, CEN = pd.Timestamp("2023-08-31"), pd.Timestamp("2024-09-01")


def fetch(out):
    import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed
    S = pd.read_csv(data_path("capture_points"), dtype={"id": str}, usecols=["iso", "source", "id", "lon", "lat", "N_c", "region"])
    f = os.path.join(out, "capture_points.csv")
    done = pd.read_csv(f, dtype={"id": str, "SRC_DATE": str}) if os.path.exists(f) else pd.DataFrame(columns=["iso", "status"])
    done = done[done.status.isin(["ok", "no_result"])]; todo = S[~S.iso.isin(set(done.iso))].reset_index(drop=True)   # failed points are tried again
    print(f"points {len(S)}; answered already {len(done)}; to fetch {len(todo)}", flush=True)
    s = requests.Session(); s.headers["User-Agent"] = "research-client/1.0"

    def one(r):
        x, y = r.lon, r.lat; err = ""
        prm = {"f": "json", "geometry": f"{x},{y}", "geometryType": "esriGeometryPoint", "sr": 4326, "layers": "all:5", "tolerance": 0,
               "mapExtent": f"{x - 0.001},{y - 0.001},{x + 0.001},{y + 0.001}", "imageDisplay": "400,400,96", "returnGeometry": "false"}
        for k in range(3):
            try:
                j = s.get(URL, params=prm, timeout=120).json()
                if "error" in j:
                    err = json.dumps(j["error"])[:200]; time.sleep(5 * (k + 1)); continue
                res = [q["attributes"] for q in j.get("results", [])]
                if not res:
                    return dict(r._asdict(), status="no_result", n_res=0)
                a = res[0]
                return dict(r._asdict(), status="ok", n_res=len(res), SRC_DATE=a.get("SRC_DATE"), SRC_RES=a.get("SRC_RES"), SRC_DESC=a.get("SRC_DESC"),
                            NICE_NAME=a.get("NICE_NAME"), MinMapLevel=a.get("MinMapLevel"), MaxMapLevel=a.get("MaxMapLevel"))
            except Exception as e:
                err = type(e).__name__; time.sleep(5 * (k + 1))
        return dict(r._asdict(), status="failed", error=err)

    rows = []; t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(one, r) for r in todo.itertuples(index=False)]
        for i, fu in enumerate(as_completed(futs), 1):
            rows.append(fu.result())
            if i % 25 == 0 or i == len(futs):
                pd.concat([done, pd.DataFrame(rows)], ignore_index=True).sort_values("iso").to_csv(f, index=False)
                print(f"{i}/{len(futs)} fetched, {time.time() - t0:.0f} s; status {pd.DataFrame(rows).status.value_counts().to_dict()}", flush=True)
    D = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).sort_values("iso"); D.to_csv(f, index=False)
    print("fetched", D.status.value_counts().to_dict(), flush=True)


def wq(x, q, w):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum(); return float(x[o][np.searchsorted(c, q)])


def summary(out):
    Z = pd.read_parquet(data_path("zone_communes"), columns=["iso", "zone"]); ZONE = set(Z.iso[Z.zone.astype(bool)])
    D = pd.read_csv(data_path("capture_points"), dtype={"id": str, "SRC_DATE": str}); assert D.iso.is_unique
    D = D[D.iso.isin(ZONE)].reset_index(drop=True)
    F15 = set(json.load(open(data_path("product_communes"), encoding="utf-8"))) & ZONE
    T = open(os.path.join(out, "capture_summary.txt"), "w", encoding="utf-8")

    def say(s=""):
        print(s, flush=True); T.write(str(s) + "\n")
    say(f"points: {len(D)} (one national-sample building per commune); status {D.status.value_counts().to_dict()}")
    for r in D[D.status != "ok"].itertuples(index=False):
        say(f"  no record in the 60 cm metadata layer: {r.iso} ({r.lon:.4f}, {r.lat:.4f}), N_c {r.N_c:,}")
    G = D[D.status == "ok"].copy(); G["date"] = pd.to_datetime(G.SRC_DATE, format="%Y%m%d"); G["year"] = G.date.dt.year
    G["age_rel"] = (REL - G.date).dt.days / 365.25; G["age_cen"] = (CEN - G.date).dt.days / 365.25
    w = G.N_c.values.astype(float)
    say(f"\nfootprints N_c covered by the dated points: {w.sum() / D.N_c.sum():.4f} of the {len(D)} zone communes' footprints")
    say(f"all capture dates before the release date 2023-08-31: {bool((G.date <= REL).all())}; latest {G.date.max().date()}, earliest {G.date.min().date()}")
    for nm, ww in (("communes (unweighted)", np.ones(len(G))), ("weighted by footprints N_c", w)):
        say(f"\n{nm}:")
        say(f"  age at the release (years): median {wq(G.age_rel.values, 0.5, ww):.2f}, 10th / 90th percentile {wq(G.age_rel.values, 0.1, ww):.2f} / "
            f"{wq(G.age_rel.values, 0.9, ww):.2f}")
        say(f"  age at the census, 1 Sept 2024 (years): median {wq(G.age_cen.values, 0.5, ww):.2f}, 90th percentile {wq(G.age_cen.values, 0.9, ww):.2f}")
        for lim in (2015, 2018, 2020):
            say(f"  captured before {lim}: {ww[G.year.values < lim].sum() / ww.sum():.3f}")
        yrs = pd.Series(ww, index=G.year.values).groupby(level=0).sum() / ww.sum()
        say("  capture year shares: " + ", ".join(f"{int(y)} {v:.3f}" for y, v in yrs.items()))
    res = pd.to_numeric(G.SRC_RES, errors="coerce")
    say("\nsource resolution (m): " + ", ".join(f"{k} {v}" for k, v in res.round(2).value_counts().sort_index().items()))
    say("sensor / product: " + ", ".join(f"{k} {v}" for k, v in G.SRC_DESC.value_counts().items()) + " | "
        + ", ".join(f"{k} {v}" for k, v in G.NICE_NAME.value_counts().items()))
    say("\nby region (communes; median capture year; share before 2020, footprint-weighted):")
    for rg, g in G.groupby("region"):
        ww = g.N_c.values.astype(float)
        say(f"  {rg}: {len(g):4d} | median year {int(np.median(g.year))} | before 2020 {ww[g.year.values < 2020].sum() / ww.sum():.3f} | "
            f"median age at census {g.age_cen.median():.2f} y")
    say(f"\nthe {len(F15)} demonstration communes in the zone (point date, resolution):")
    for r in G[G.iso.isin(F15)].sort_values("iso").itertuples(index=False):
        say(f"  {r.iso}: {r.date.date()} | {r.SRC_RES} m | {r.SRC_DESC}")
    say(f"  demonstration communes without a dated point: {sorted(F15 - set(G.iso))}")
    T.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["fetch", "summary"])
    ap.add_argument("--data", required=True, help="input folder (default file names) or a json of input key -> path")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args(); set_data(a.data); os.makedirs(a.out, exist_ok=True)
    pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
    fetch(a.out) if a.what == "fetch" else summary(a.out)
