"""Held-out tests (paper 5.1-5.2, 6.1-6.2, 6.4) and the villa checks (6.3): scores of the model's per-building predictions on the frozen, labelled test sets against
the census and GEM baselines, with commune-cluster bootstrap intervals and paired differences.

Input (one table per item, names in common.FILES):
  heldout_mountain mountain test: every drawn building (task_id, source, id, iso, stratum, weight, design_weight, lon, lat), its label
                   (wall answer, flags) and the model's predictions (p_current_stock: current-stock version, p_ranking_alone:
                   building-ranking model alone)
  heldout_earthen_region  earthen-region test: every labelled building (task_id, source, id, iso, wall answer, flags) and, for the
                   usable ones, target_stratum, weight, lon, lat and the predictions of the held-out fit: pre-event version,
                   current-stock version and building-ranking model alone, each fitted on three label sets (all labels; without
                   the earthquake-zone labels; without the earthen-region labelling round)
  heldout_random_province  random-province test: every labelled building (source, id, iso, target_stratum = census-share band,
                   footprint area_m2, smod = GHS-SMOD cell class, wall answer, flags) and, for the usable ones, weight, lon, lat and
                   the predictions of the held-out fit (pre-event version, current-stock version, building-ranking model alone)
  heldout_dev      development set: the confident wall labels of the labelling rounds in the twelve random provinces (source, id,
                   iso, lon, lat, y) and the predictions of the same held-out fit
  heldout_dev_communes  development communes (held-out communes of the twelve random provinces): earthen-or-stone share of each
                   version over the commune's buildings (dwelling-weighted and plain mean), GEM cell share (mean over the buildings),
                   buildings and buildings without a GEM cell
  heldout_layers   layers test: the drawn buildings (task_id, source, id, iso, kind = sample, target_stratum, weight), their labels (wall, flags) and
                   P(ES) of the final model (p_final) and of the building-ranking fit without the layer covariates (p_without_layers)
  heldout_repeat   blind repeat of 100 wall labels: first answers (first_class ES / C, first_wall, first_roof, first_cls, ...) and the
                   second, blind answers (wall, wall_probable, flags, roof, cls; lead_s = seconds spent)
  heldout_occupancy  occupancy test (set O): drawn outlines (task_id, source, id, iso, group, size band, stratum, N_stratum, area_m2),
                   the home score, the residential-buildings lookup n_res_bld, and the answers (object, n_buildings, lead_s)
  heldout_occupancy_context  the labels the home score was fitted on (set rural_mixed / urban, object, home score, frame cell, N_cell)
  heldout_villa_close  GBA sample buildings of the zone, residential: iso, qAV, storeys, p_3plus, smod, footprint area (closeness check)
  heldout_villa_tagged  residential GBA sample buildings of the zone in urban cells inside an OSM villa-type or apartments polygon
                   (source, id, iso, cls VILLA / APT, tags, p_3plus)
  heldout_villa_location  residential sample buildings of the zone in urban cells of the cities with 100 or more of them (source, id,
                   iso, city = GHSL urban-centre label, lon, lat, w = commune sampling weight, qAV, p_3plus)
  heldout_villa_cities  per city: name, shop and office peak (m1_lon, m1_lat, m1_n500), one town point (m2_lon, m2_lat, m2_name)
  heldout_villa_points  the OSM city / town points inside each city (city, lon, lat, name)
  heldout_villa_reference  OSM-tagged GBA buildings of the zone in urban cells with a GBA height (osm_id, osm_way_id, building, cls, lon,
                   lat, iso)
  heldout_villa_places  OSM place = city / town points of the extract (osm_id, name, place, lon, lat)
  zone_villa_fit   villa fit per commune (f, g, regime) of the study-zone run; census_urban, census_douars, communes (census villa and
                   apartment dwellings per commune)
  heldout_label_smod  GHS-SMOD cell class of the labelled, not-flagged buildings of the four held-out tests (test, source, id,
                   smod)
  heldout_meta     per set: the constant-rate baseline (the training label rate of the held-out fit); random_province: the twelve
                   held-out provinces; earthen_region: the sizes of the three label sets (labels, earthen or stone)
  census_targets   census earthen-or-stone share per commune (baseline)
  gem_1km          GEM residential model, 1 km grid (GEM grid baseline: earthen-or-stone share of the nearest cell within 1.5 km)
Labels: usable = sure wall answer and no BAD flag (NOT_A_BUILDING | FOOTPRINT_WRONG); y = 1 adobe / pise or rubble stone, 0 concrete.
Output: heldout_<set>.txt (scores), heldout_<set>_scores.csv (the same numbers: kind score = one row per subset x predictor, kind
paired = one row per subset x pair, for the tables) and heldout_<set>_predictions.csv (usable buildings, every predictor).
Layers test also: heldout_layers_breakdown.txt (by census-share band, by sample, calibration). Labels without a confident wall
answer by settlement class: heldout_unsure.txt.
Villa checks: heldout_villa_close.txt, heldout_villa_tagged.txt, heldout_villa_location.txt (three centre markers) and
heldout_villa_reference.txt.
Usage: python heldout.py --data D --out O [--test mountain --test earthen_region]"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import set_data, data_path, CURRENT, PRE_EVENT, RANKING, CENSUS_BASE, GEM_BASE, CONSTANT_BASE, NO_EQ_LABELS, NO_ROUND  # noqa: E402
from shares import dwelling_mult, villa_prob     # noqa: E402

pd.set_option("compute.use_numexpr", False)
pd.set_option("compute.use_bottleneck", False)
NBOOT, SEED = 2000, 20261116
BAD = "NOT_A_BUILDING|FOOTPRINT_WRONG"
YMAP = {"ADOBE_PISE": 1, "RUBBLE_STONE": 1, "CONCRETE_BLOCK_OR_RC": 0}
CENSUS = CENSUS_BASE
BASELINES = (CENSUS_BASE, GEM_BASE, CONSTANT_BASE)   # no calibration table for these
FIT3 = [PRE_EVENT, CURRENT, RANKING]                                       # the random-province fit
FIT = [f"{p}{s}" for s in (NO_ROUND, NO_EQ_LABELS, "") for p in FIT3]     # predictions of the earthen-region fit, three label sets


def _ecef(lon, lat):
    lo, la = np.radians(lon), np.radians(lat); R = 6_371_000
    return np.c_[R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)]


def gem_cell_share(lon, lat, max_m=1500):
    """earthen-or-stone share of the buildings of the nearest GEM 1 km cell (cell centre within max_m), else nan"""
    G = pd.read_csv(data_path("gem_1km"), usecols=["LONGITUDE", "LATITUDE", "TAXONOMY", "BUILDINGS"])
    mat = G.TAXONOMY.str.split("/").str[0]
    G["ps"] = np.where(mat.isin(["MUR+ADO", "E+ETO"]) | mat.str.startswith("MUR+ST"), G.BUILDINGS, 0.0)
    GP = G.groupby(["LONGITUDE", "LATITUDE"])[["BUILDINGS", "ps"]].sum().reset_index(); GP["share"] = GP.ps / GP.BUILDINGS
    d, i = cKDTree(_ecef(GP.LONGITUDE.values, GP.LATITUDE.values)).query(_ecef(lon, lat))
    return np.where(d <= max_m, GP.share.values[i], np.nan)


def census_share(iso):
    return pd.read_csv(data_path("census_targets")).set_index("iso").PS.reindex(iso).values


def _wauc(yy, p, w):
    return roc_auc_score(yy, p, sample_weight=w) if 0 < yy.sum() < len(yy) and np.ptp(p) > 0 else np.nan


def metrics(p, yy, w):
    """AUC, log loss, Brier, mean P, observed share (all weighted)"""
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return (_wauc(yy, p, w), log_loss(yy, pc, sample_weight=w, labels=[0, 1]), np.average((p - yy) ** 2, weights=w),
            np.average(p, weights=w), np.average(yy, weights=w))


def _ci(v):
    v = np.array(v, float); v = v[~np.isnan(v)]
    return f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]" if len(v) else "[n/a]"


def _pct(v):
    v = np.array(v, float); v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def _bins(p, yy, w):
    out = []
    for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, 1.01)):
        m = (p >= lo) & (p < hi)
        out.append(f"      {lo:.2f}-{min(hi, 1):.2f}: n {m.sum():3d} | mean predicted {np.average(p[m], weights=w[m]) if m.any() else np.nan:.3f} | "
                   f"observed PS {np.average(yy[m], weights=w[m]) if m.any() else np.nan:.3f} ({int(yy[m].sum()) if m.any() else 0})")
    return chr(10).join(out)


def report(say, title, PRED, y, com, w, rows, subset, style="mountain", pairs=(), calib=False, base=CENSUS, seed=SEED):
    """scores of every predictor (buildings with every predictor available), paired differences against the census share (and the
    extra pairs), commune-cluster bootstrap (NBOOT resamples of the communes, seed); appends the numbers to rows"""
    ok = np.all([~np.isnan(p) for p in PRED.values()], 0)
    uc = np.array(sorted(set(com[ok]))); ib = {c: np.where(ok & (com == c))[0] for c in uc}; rb = np.random.default_rng(seed)
    if style == "mountain":
        say(f"\n=== {title}: n {len(y)}; every predictor available {ok.sum()} (earthen or stone {y[ok].sum()}) ===")
    else:
        say(f"\n=== {title}: n {len(y)} (PS {y.sum()}); every predictor available {ok.sum()} (PS {y[ok].sum()}) ===")
        if y[ok].sum() < 5:
            say("  *** fewer than 5 earthen / stone labels: AUC UNSTABLE ***")
    BOOT = [np.concatenate([ib[c] for c in rb.choice(uc, len(uc), replace=True)]) for _ in range(NBOOT)]
    if style == "mountain":
        say(f"  bootstrap {NBOOT:,} commune resamples ({len(uc)} communes), seed {seed}")
    else:
        say(f"  bootstrap {NBOOT:,} commune resamples ({len(uc)} communes), seed {seed}; with both classes {sum(0 < y[b].sum() < len(b) for b in BOOT)}")
        say("  predictor                      | AUC (CI)              | log loss (CI)          | Brier (CI)             | mean P vs observed")
    M0, BM = {}, {}
    for k, p in PRED.items():
        M0[k] = metrics(p[ok], y[ok], w[ok]); BM[k] = [metrics(p[b], y[b], w[b]) for b in BOOT]
        c = [_ci([b[j] for b in BM[k]]) for j in range(3)]
        if style == "mountain":
            say(f"  {k:30} | AUC {M0[k][0]:.3f} {c[0]} | log loss {M0[k][1]:.4f} {c[1]} | Brier {M0[k][2]:.4f} {c[2]} | "
                f"mean P {M0[k][3]:.3f} vs observed {M0[k][4]:.3f}")
        else:
            say(f"  {k:30} | {M0[k][0]:.3f} {c[0]} | {M0[k][1]:.4f} {c[1]} | {M0[k][2]:.4f} {c[2]} | {M0[k][3]:.3f} vs {M0[k][4]:.3f}")
        r = dict(subset=subset, kind="score", predictor=k, versus="", n=len(y), n_ok=int(ok.sum()), n_es_ok=int(y[ok].sum()))
        for j, nm in enumerate(("auc", "logloss", "brier")):
            r[nm] = M0[k][j]; r[nm + "_lo"], r[nm + "_hi"] = _pct([b[j] for b in BM[k]])
        r["mean_p"], r["observed"] = M0[k][3], M0[k][4]
        rows.append(r)
    for a, b in [(k, base) for k in PRED if k != base] + list(pairs):
        dA = [x[0] - z[0] for x, z in zip(BM[a], BM[b])]; dL = [x[1] - z[1] for x, z in zip(BM[a], BM[b])]
        if style == "mountain":
            say(f"  paired {a:30} - census share | dAUC {M0[a][0] - M0[b][0]:+.3f} {_ci(dA)} | dlog loss {M0[a][1] - M0[b][1]:+.4f} {_ci(dL)}")
        else:
            say(f"  paired {a:30} vs {b:28} | dAUC {M0[a][0] - M0[b][0]:+.3f} {_ci(dA)} | dlog loss {M0[a][1] - M0[b][1]:+.4f} {_ci(dL)}")
        r = dict(subset=subset, kind="paired", predictor=a, versus=b, n=len(y), n_ok=int(ok.sum()), n_es_ok=int(y[ok].sum()),
                 dauc=M0[a][0] - M0[b][0], dlogloss=M0[a][1] - M0[b][1])
        (r["dauc_lo"], r["dauc_hi"]), (r["dlogloss_lo"], r["dlogloss_hi"]) = _pct(dA), _pct(dL)
        rows.append(r)
    if calib:
        for k in [k for k in PRED if k not in BASELINES]:
            say(f"  calibration {k}:" + chr(10) + _bins(PRED[k][ok], y[ok], w[ok]))


def _writer(path):
    OUT = []

    def say(s=""):
        print(s, flush=True); OUT.append(str(s))
    return OUT, say


def mountain(od):
    """mountain test: drawn buildings of the high / middle / low strata of the mountain communes; primary = weighted dAUC of the
    current-stock version minus the census share; secondary unweighted and design weight N_h / n_h"""
    OUT, say = _writer(None)
    X = pd.read_parquet(data_path("heldout_mountain")); X["id"] = X.id.astype(str)
    rate = float(json.load(open(data_path("heldout_meta"), encoding="utf-8"))["mountain"]["constant_rate"])
    fl = X["flags"].fillna("").astype(str); bad = fl.str.contains(BAD, regex=True)
    X["y"] = X.wall.map(YMAP)
    say(f"drawn {len(X)}; labelled {int(X.wall.notna().sum() + (X.wall.isna() & (fl != '')).sum())} with a wall answer or a flag; BAD flag {int(bad.sum())}; "
        f"no sure wall answer (not flagged) {int((X.y.isna() & ~bad).sum())}")
    say("  by stratum: drawn / BAD / no answer / usable / earthen or stone: " + "; ".join(
        f"{s} {int((X.stratum == s).sum())} / {int((bad & (X.stratum == s)).sum())} / {int((X.y.isna() & ~bad & (X.stratum == s)).sum())} / "
        f"{int((X.y.notna() & ~bad & (X.stratum == s)).sum())} / {int(((X.y == 1) & ~bad & (X.stratum == s)).sum())}" for s in ("H", "M", "L")))
    X = X[X.y.notna() & ~bad].reset_index(drop=True); y = X.y.values.astype(int)
    say(f"usable {len(X)}: earthen or stone {y.sum()}, concrete {(y == 0).sum()}; communes {X.iso.nunique()}")
    PRED = {CURRENT: X.p_current_stock.values, RANKING: X.p_ranking_alone.values,
            CENSUS: census_share(X.iso), GEM_BASE: gem_cell_share(X.lon.values, X.lat.values),
            CONSTANT_BASE: np.full(len(X), rate)}
    say(f"constant rate {rate:.3f} (training label rate); GEM cell within 1.5 km for "
        f"{int(np.isfinite(PRED[GEM_BASE]).sum())} of {len(X)}")
    com = X.iso.values; R = []
    report(say, "mountain test, WEIGHTED (primary: dAUC current-stock - census share)", PRED, y, com, X.weight.values.astype(float), R, "weighted")
    report(say, "mountain test, UNWEIGHTED (secondary)", PRED, y, com, np.ones(len(X)), R, "unweighted")
    report(say, "mountain test, DESIGN WEIGHT N_h / n_h (secondary)", PRED, y, com, X.design_weight.values.astype(float), R, "design")
    pd.DataFrame(R).to_csv(os.path.join(od, "heldout_mountain_scores.csv"), index=False, float_format="%.17g")
    O = X[["task_id", "source", "id", "iso", "stratum", "weight", "design_weight", "y"]].copy()
    for k, v in PRED.items():
        O[k] = v
    O.to_csv(os.path.join(od, "heldout_mountain_predictions.csv"), index=False)
    open(os.path.join(od, "heldout_mountain.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def earthen_region(od):
    """earthen-region test: the held-out fit (zone-test provinces left out) scored on the frozen labels of the desert, mountain
    and plain zones; primary = pooled, weighted; per zone weighted; pooled unweighted. Extra pairs: the effect of the earthen-region
    labelling round (pre-event version without the earthquake-zone labels against it without the round) and of its earthquake-zone
    labels (current-stock version against it without them)"""
    OUT, say = _writer(None)
    A = pd.read_parquet(data_path("heldout_earthen_region")); A["id"] = A.id.astype(str)
    rate = float(json.load(open(data_path("heldout_meta"), encoding="utf-8"))["earthen_region"]["constant_rate"])
    fl = A["flags"].fillna("").astype(str); use = A.wall.map(YMAP).notna() & ~fl.str.contains(BAD, regex=True)
    has = A[FIT].notna().all(axis=1)
    assert (use == has).all(), "usable buildings and buildings with predictions differ"
    say(f"\nEARTHEN-REGION TEST: labelled {len(A)} -> usable {int(use.sum())} (sure wall answer, no BAD flag); "
        f"wall answers {A.wall.fillna('(none)').value_counts().to_dict()}; BAD flags {int(fl.str.contains(BAD, regex=True).sum())}")
    X = A[use].reset_index(drop=True)
    y = X.wall.map(YMAP).values.astype(int); zone = X.target_stratum.astype(str).str.split("|").str[0].values
    say("  usable by zone: " + str(pd.DataFrame({"z": zone, "y": y}).groupby("z").y.agg(["size", "sum"]).to_dict("index")))
    PRED = {k: X[k].values for k in FIT}
    PRED[CONSTANT_BASE] = np.full(len(X), rate)
    PRED[CENSUS] = census_share(X.iso)
    PRED[GEM_BASE] = gem_cell_share(X.lon.values, X.lat.values)
    w = X.weight.values.astype(float); com = X.iso.values; R = []
    pairs = [(PRE_EVENT + NO_EQ_LABELS, PRE_EVENT + NO_ROUND), (CURRENT, CURRENT + NO_EQ_LABELS)]
    report(say, "earthen-region test POOLED, WEIGHTED (primary)", PRED, y, com, w, R, "pooled weighted", style="province", pairs=pairs, calib=True)
    for z in ("DESERT_T", "MOUNTAIN_T", "PLAIN_T"):
        m = zone == z
        report(say, f"earthen-region test {z}, WEIGHTED", {k: v[m] for k, v in PRED.items()}, y[m], com[m], w[m], R, f"{z} weighted", style="province", pairs=pairs)
    report(say, "earthen-region test POOLED, UNWEIGHTED (secondary)", PRED, y, com, np.ones(len(y)), R, "pooled unweighted", style="province", pairs=pairs)
    pd.DataFrame(R).to_csv(os.path.join(od, "heldout_earthen_region_scores.csv"), index=False, float_format="%.17g")
    O = X[["task_id", "source", "id", "iso", "target_stratum", "weight"]].copy(); O["y"] = y.astype(float)
    for k, v in PRED.items():
        O[k] = v
    O.to_csv(os.path.join(od, "heldout_earthen_region_predictions.csv"), index=False)
    open(os.path.join(od, "heldout_earthen_region.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def random_province(od):
    """random-province test: the held-out fit (the twelve random provinces left out) scored on the frozen labels drawn in three
    census-share bands; primary = weighted; secondary unweighted; AUC within each band (unweighted, every usable label)"""
    OUT, say = _writer(None)
    A = pd.read_parquet(data_path("heldout_random_province")); A["id"] = A.id.astype(str)
    rate = float(json.load(open(data_path("heldout_meta"), encoding="utf-8"))["random_province"]["constant_rate"])
    fl = A["flags"].fillna("").astype(str); bad = fl.str.contains(BAD, regex=True); use = A.wall.map(YMAP).notna() & ~bad
    assert (use == A[FIT3].notna().all(axis=1)).all(), "usable buildings and buildings with predictions differ"
    say(f"\n(A) RANDOM-PROVINCE TEST: labelled {len(A)} -> usable {int(use.sum())} (flags NOT_A_BUILDING / FOOTPRINT_WRONG {int(bad.sum())}; "
        f"wall answers {A.wall.fillna('(none)').value_counts().to_dict()})")
    X = A[use].reset_index(drop=True); X["y"] = X.wall.map(YMAP).astype(int); y = X.y.values
    say("  usable by design stratum: " + str(X.assign(y=X.y.astype(float)).groupby("target_stratum").y.agg(["size", "sum"]).to_dict("index")))
    PRED = {k: X[k].values for k in FIT3}
    PRED[CONSTANT_BASE] = np.full(len(X), rate)
    PRED[CENSUS] = census_share(X.iso)
    PRED[GEM_BASE] = gem_cell_share(X.lon.values, X.lat.values)
    com = X.iso.values; R = []
    report(say, "random-province test WEIGHTED (primary)", PRED, y, com, X.weight.values.astype(float), R, "weighted", style="province", calib=True, seed=20261112)
    report(say, "random-province test UNWEIGHTED", PRED, y, com, np.ones(len(y)), R, "unweighted", style="province", calib=True, seed=20261112)
    for b in ("LOW", "MID", "HIGH"):
        m = X.target_stratum.values == b
        if m.sum() and 0 < y[m].sum() < m.sum():
            say(f"  stratum {b}: n {m.sum()} PS {y[m].sum()} | " + " | ".join(f"{k} AUC {roc_auc_score(y[m], PRED[k][m]):.3f}" for k in FIT3))
        elif m.sum():
            say(f"  stratum {b}: n {m.sum()} PS {y[m].sum()} (AUC undefined) | mean P " + " | ".join(f"{k} {PRED[k][m].mean():.3f}" for k in FIT3))
    pd.DataFrame(R).to_csv(os.path.join(od, "heldout_random_province_scores.csv"), index=False, float_format="%.17g")
    O = X[["source", "id", "iso", "target_stratum", "weight", "y"]].copy()
    for k, v in PRED.items():
        O[k] = v
    O.to_csv(os.path.join(od, "heldout_random_province_predictions.csv"), index=False, float_format="%.17g")
    open(os.path.join(od, "heldout_random_province.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def development(od):
    """development set: the labels of the labelling rounds in the twelve random provinces, scored with the same held-out fit as the
    random-province test (unweighted; not a test: design choices were compared on it); commune level: the development communes'
    earthen-or-stone shares of each version against the census and GEM"""
    from scipy.stats import spearmanr
    OUT, say = _writer(None)
    X = pd.read_parquet(data_path("heldout_dev")); X["id"] = X.id.astype(str)
    rate = float(json.load(open(data_path("heldout_meta"), encoding="utf-8"))["random_province"]["constant_rate"])
    y = X.y.values.astype(int); com = X.iso.values
    say(f"development set: labels {len(X)} (PS {y.sum()}) in {len(set(com))} communes")
    PRED = {k: X[k].values for k in FIT3}
    PRED[CONSTANT_BASE] = np.full(len(X), rate)
    PRED[CENSUS] = census_share(X.iso)
    PRED[GEM_BASE] = gem_cell_share(X.lon.values, X.lat.values)
    say(f"missing: census share {int(np.isnan(PRED[CENSUS]).sum())} labels | GEM cell within 1,500 m missing "
        f"{int(np.isnan(PRED[GEM_BASE]).sum())} labels")
    R = []
    report(say, "development set, UNWEIGHTED (GEM-covered subset: every predictor available)", PRED, y, com, np.ones(len(y)), R,
           "GEM-covered subset",
           style="province", seed=20261109)
    pd.DataFrame(R).to_csv(os.path.join(od, "heldout_development_scores.csv"), index=False, float_format="%.17g")
    O = X[["source", "id", "iso"]].copy(); O["y"] = y
    for k, v in PRED.items():
        O[k] = v
    O.to_csv(os.path.join(od, "heldout_development_predictions.csv"), index=False, float_format="%.17g")
    C = pd.read_parquet(data_path("heldout_dev_communes"))
    C["census"] = census_share(C.iso)
    say("\ncommune level, development communes (every building of the commune)")
    say(f"    communes {len(C)}; with any GEM cell {int(np.isfinite(C.gem_buildings).sum())}; buildings without a GEM cell "
        f"{C.bag_no_gem.sum() / C.bag_buildings.sum():.3f}")
    CS = {"census 2024 (dwellings)": C.census.values, "GEM 1 km (buildings)": C.gem_buildings.values}
    for v in FIT3:
        CS[f"{v} (dwelling-weighted)"] = C[f"{v} (dwelling-weighted)"].values; CS[f"{v} (buildings)"] = C[f"{v} (buildings)"].values
    say("    mean PS share: " + " | ".join(f"{k} {np.nanmean(v):.3f}" for k, v in CS.items()))
    CR = []
    for k1, k2 in ([("census 2024 (dwellings)", f"{v} (dwelling-weighted)") for v in FIT3] + [("GEM 1 km (buildings)", f"{v} (buildings)") for v in FIT3]
                   + [("census 2024 (dwellings)", "GEM 1 km (buildings)")]):
        m = np.isfinite(CS[k1]) & np.isfinite(CS[k2]); rho = spearmanr(CS[k1][m], CS[k2][m])[0]; mad = np.abs(CS[k1][m] - CS[k2][m]).mean()
        say(f"    {k1:26} vs {k2:30}: n {m.sum()} | Spearman {rho:.3f} | mean |diff| {mad:.3f}")
        CR.append(dict(reference=k1, version=k2, n=int(m.sum()), spearman=rho, mean_abs_diff=mad))
    pd.DataFrame(CR).to_csv(os.path.join(od, "heldout_development_communes.csv"), index=False, float_format="%.17g")
    open(os.path.join(od, "heldout_development.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def _met5(y, p, w):
    """layers test metrics (weighted): log loss, AUC, Brier, mean P, observed share"""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / w.sum()
    auc = roc_auc_score(y, p, sample_weight=w) if 0 < y.sum() < len(y) else np.nan
    return ll, auc, np.sum(w * (p - y) ** 2) / w.sum(), np.sum(w * p) / w.sum(), np.sum(w * y) / w.sum()


def layers(od):
    """layers test: buildings (not provinces) held out, drawn in three census-share bands from the GBA and Google-only samples; the
    final model against the building-ranking fit without the ten layer covariates. Weighted (primary) and unweighted; paired
    difference with a commune-cluster bootstrap (2,000, seed 20261122). Pre-registered rule: the layers enter only if the weighted
    log loss is lower and the weighted AUC is not lower"""
    OUT, say = _writer(None)
    X = pd.read_parquet(data_path("heldout_layers")); X["id"] = X.id.astype(str)
    fl = X["flags"].fillna("").astype(str); bad = fl.str.contains("NOT_A_BUILDING") | fl.str.contains("FOOTPRINT_WRONG")
    X["y"] = X.wall.map(YMAP)
    say(f"drawn {len(X)}; answered {int((X.wall.notna() | (fl != '')).sum())} with a wall answer or a flag; flagged NOT_A_BUILDING / "
        f"FOOTPRINT_WRONG {int(bad.sum())}; no confident wall answer (not flagged) {int((X.y.isna() & ~bad).sum())}")
    X = X[X.y.notna() & ~bad].copy(); X["y"] = X.y.astype(int)
    say(f"usable {len(X)}: earthen or stone {int(X.y.sum())}, concrete {int((X.y == 0).sum())}; by stratum {X.target_stratum.value_counts().to_dict()}")
    say("  usable by sample (gba: GBA sample, gob: Google-only sample): " + str(X.groupby("kind").y.agg(["size", "sum"]).to_dict("index")))
    X["p_census"] = census_share(X.iso)
    y = X.y.values; W = {"weighted": X.weight.values.astype(float), "unweighted": np.ones(len(X))}; R = []
    for wn, w in W.items():
        say(f"\n{wn}:")
        for c in ("p_without_layers", "p_final", "p_census"):
            ll, auc, br, mp, mo = _met5(y, X[c].values, w)
            say(f"  {c:11}: log loss {ll:.4f} | AUC {auc:.3f} | Brier {br:.4f} | mean P {mp:.3f} vs observed {mo:.3f}")
            R.append(dict(subset=wn, kind="score", predictor=c, versus="", n=len(X), n_es=int(y.sum()), logloss=ll, auc=auc, brier=br,
                          mean_p=mp, observed=mo))
    rng = np.random.default_rng(20261122); com = X.iso.values; uc = np.unique(com); idx = {c: np.flatnonzero(com == c) for c in uc}; B = []
    for _ in range(NBOOT):
        ii = np.concatenate([idx[c] for c in rng.choice(uc, len(uc), replace=True)]); w = X.weight.values[ii]; yy = y[ii]
        a, b = _met5(yy, X.p_without_layers.values[ii], w), _met5(yy, X.p_final.values[ii], w); B.append((b[0] - a[0], b[1] - a[1]))
    B = np.array(B); a, b = _met5(y, X.p_without_layers.values, W["weighted"]), _met5(y, X.p_final.values, W["weighted"])
    say(f"\nPAIRED final - without layers (weighted): log loss {b[0] - a[0]:+.4f} [95 % {np.nanpercentile(B[:, 0], 2.5):+.4f}, "
        f"{np.nanpercentile(B[:, 0], 97.5):+.4f}] | AUC {b[1] - a[1]:+.3f} [{np.nanpercentile(B[:, 1], 2.5):+.3f}, "
        f"{np.nanpercentile(B[:, 1], 97.5):+.3f}] ({len(uc)} communes)")
    R.append(dict(subset="weighted", kind="paired", predictor="p_final", versus="p_without_layers", n=len(X), n_es=int(y.sum()),
                  dlogloss=b[0] - a[0], dlogloss_lo=np.nanpercentile(B[:, 0], 2.5), dlogloss_hi=np.nanpercentile(B[:, 0], 97.5),
                  dauc=b[1] - a[1], dauc_lo=np.nanpercentile(B[:, 1], 2.5), dauc_hi=np.nanpercentile(B[:, 1], 97.5), communes=len(uc)))
    ok = (b[0] < a[0]) and not (b[1] < a[1])
    say(f"rule (pre-registered): weighted log loss lower {b[0] < a[0]} and weighted AUC not lower {not (b[1] < a[1])} -> layers "
        f"{'ENTER' if ok else 'do NOT enter'} the final model")
    pd.DataFrame(R).to_csv(os.path.join(od, "heldout_layers_scores.csv"), index=False, float_format="%.17g")
    open(os.path.join(od, "heldout_layers.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")
    layers_breakdown(od)


LAB5 = {"p_without_layers": "without layers", "p_final": "final", "p_census": "census"}


def _met5_line(d, c):
    ll, auc, _, mp, _ = _met5(d.y.values, d[c].values, d.weight.values.astype(float))
    return f"{LAB5[c]:9} ll {ll:.3f} AUC {auc:.3f} meanP {mp:.3f}"


def layers_breakdown(od):
    """layers test, descriptive breakdown of the same usable labels and predictions: by census-share band and by sample (n, observed
    earthen-or-stone share, weighted log loss, AUC and mean P within the group) and calibration in 5 bins of predicted P (n unweighted,
    means weighted)"""
    OUT, say = _writer(None)
    X = pd.read_parquet(data_path("heldout_layers")); X["id"] = X.id.astype(str)
    fl = X["flags"].fillna("").astype(str); bad = fl.str.contains("NOT_A_BUILDING") | fl.str.contains("FOOTPRINT_WRONG")
    X["y"] = X.wall.map(YMAP)
    say("ALL DRAWN by sample (gba: GBA sample, gob: Google-only sample): " + str(X.kind.value_counts().to_dict()) + " | flagged by sample " + str(X[bad].kind.value_counts().to_dict())
        + " | no confident wall answer by sample " + str(X[X.y.isna() & ~bad].kind.value_counts().to_dict()))
    say("wall answers (all drawn): " + str(X.wall.fillna("none").value_counts().to_dict()))
    X = X[X.y.notna() & ~bad].copy(); X["y"] = X.y.astype(int); X["p_census"] = census_share(X.iso)
    for by, head in (("target_stratum", "census-share band"), ("kind", "sample")):
        say(f"\nBY {head} (weighted within group):")
        for g, d in X.groupby(by):
            say(f"  {g:6} n {len(d):3} (earthen/stone {int(d.y.sum()):2}) observed {np.sum(d.weight * d.y) / d.weight.sum():.3f} | "
                + " | ".join(_met5_line(d, c) for c in LAB5))
    for c in ("p_without_layers", "p_final"):
        say(f"\nCALIBRATION {LAB5[c]} (5 bins of predicted P; n unweighted, means weighted):")
        b = pd.cut(X[c], [0, 0.1, 0.25, 0.5, 0.75, 1.0], include_lowest=True)
        for k, d in X.groupby(b, observed=True):
            say(f"  P {str(k):14} n {len(d):3} | mean P {np.sum(d.weight * d[c]) / d.weight.sum():.3f} | observed "
                f"{np.sum(d.weight * d.y) / d.weight.sum():.3f}")
    open(os.path.join(od, "heldout_layers_breakdown.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def unsure(od):
    """labelled buildings without a confident wall answer, by settlement class of the building (GHS-SMOD >= 21 = urban cells, else
    rural cells), in the four held-out tests; flagged buildings left out (as in the scores). Descriptive, unweighted"""
    OUT, say = _writer(None)
    S = pd.read_parquet(data_path("heldout_label_smod")); S["id"] = S.id.astype(str); tot = {}
    for name, t, key in (("random-province test", "random_province", "heldout_random_province"),
                         ("earthen-region test", "earthen_region", "heldout_earthen_region"),
                         ("layers test", "layers", "heldout_layers"), ("mountain test", "mountain", "heldout_mountain")):
        L = pd.read_parquet(data_path(key), columns=["source", "id", "wall", "flags"]); L["id"] = L.id.astype(str)
        L = L[~L["flags"].fillna("").astype(str).str.contains(BAD, regex=True)]
        L = L.merge(S.loc[S.test == t, ["source", "id", "smod"]], on=["source", "id"], how="left", validate="1:1")
        assert L.smod.notna().all(), name
        G = pd.DataFrame({"u": np.where(L.smod >= 21, "urban cells", "rural cells"), "n": ~L.wall.isin(list(YMAP))}).groupby("u").n.agg(["size", "sum"])
        say(f"{name}: " + "; ".join(f"{u} {int(r['sum'])} of {int(r['size'])} without a confident wall label ({r['sum'] / r['size']:.3f})"
                                     for u, r in G.iterrows()))
        for u, r in G.iterrows():
            tot.setdefault(u, [0, 0]); tot[u][0] += int(r["size"]); tot[u][1] += int(r["sum"])
    say("ALL FOUR TESTS: " + "; ".join(f"{u} {b} of {a} ({b / a:.3f})" for u, (a, b) in sorted(tot.items())))
    open(os.path.join(od, "heldout_unsure.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def _auc_pairs(p, y, g, same):
    """AUC over (ES, concrete) pairs whose groups g are equal (same=True) or differ (same=False); ties count 1/2"""
    p, y, g = np.asarray(p, float), np.asarray(y, int), np.asarray(g)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan, 0
    m = g[pos][:, None] == g[neg][None, :]
    if not same:
        m = ~m
    n = int(m.sum())
    if n == 0:
        return np.nan, 0
    P, N = p[pos][:, None], p[neg][None, :]
    return float((((P > N).astype(float) + 0.5 * (P == N))[m]).sum() / n), n


def high_band(od):
    """random-province test, descriptive look at the census-share bands (Online Resource 5; unweighted, all usable labels): per band
    (a) communes with their census share, labels and ES labels; (b) AUC within and between communes; (c) spread of P; (d) footprint
    area, wall answers and urban cells (GHS-SMOD >= 21) of ES and concrete labels"""
    OUT, say = _writer(None)
    A = pd.read_parquet(data_path("heldout_random_province")); fl = A["flags"].fillna("").astype(str)
    D = A[A.wall.map(YMAP).notna() & ~fl.str.contains(BAD, regex=True)].copy()
    D["y"] = D.wall.map(YMAP).astype(int); D["census_es"] = census_share(D.iso); D = D.rename(columns={"iso": "commune", "target_stratum": "band"})
    PRED = {CURRENT: "current-stock", RANKING: "ranking alone", "census_es": "census share"}
    say(f"random-province test, census-share bands: {len(D)} usable labels ({int(D.y.sum())} ES), unweighted")
    say("band = target_stratum (census ES share of the commune: LOW / MID / HIGH; HIGH = 0.6 or more)")
    for b in ("HIGH", "MID", "LOW"):
        d = D[D.band == b]
        say("")
        say(f"=== band {b}: {len(d)} labels ({int(d.y.sum())} ES) in {d.commune.nunique()} communes")
        say("(a) communes: census ES share | labels | ES labels")
        a = d.groupby("commune").agg(census=("census_es", "first"), n=("y", "size"), es=("y", "sum"))
        a = a.sort_values(["census", "n"], ascending=[False, False])
        for c, r in a.iterrows():
            say(f"  {c} | {r.census:.3f} | {int(r.n)} | {int(r.es)}")
        say(f"  census share of the communes: min {a.census.min():.3f}, median {a.census.median():.3f}, max {a.census.max():.3f}")
        say(f"  communes with both classes: {int(((a.es > 0) & (a.es < a.n)).sum())}; only concrete: {int((a.es == 0).sum())}; "
            f"only ES: {int((a.es == a.n).sum())}")
        say(f"  ES share of the labels {d.y.mean():.3f}; mean census share over the labels {d.census_es.mean():.3f}")
        say("(b) AUC by pair type: all pairs | within communes (n pairs) | between communes (n pairs)")
        for k, nm in PRED.items():
            w, nw = _auc_pairs(d[k], d.y, d.commune, True); bt, nb = _auc_pairs(d[k], d.y, d.commune, False)
            say(f"  {nm:14s} | {_auc_pairs(d[k], d.y, np.zeros(len(d)), True)[0]:.3f} | {w:.3f} ({nw}) | {bt:.3f} ({nb})")
        say("(c) spread of P: SD | IQR (q25, q75) | mean within-commune SD (communes with 2+ labels)")
        for k in (CURRENT, RANKING):
            q25, q75 = d[k].quantile([0.25, 0.75])
            wsd = d.groupby("commune")[k].agg(lambda v: v.std(ddof=0) if len(v) > 1 else np.nan).dropna()
            say(f"  {PRED[k]:14s} | {d[k].std(ddof=0):.3f} | {q75 - q25:.3f} ({q25:.3f}, {q75:.3f}) | {wsd.mean():.3f} ({len(wsd)} communes)")
        say("(d) ES vs concrete labels: footprint area m2 median (q25, q75) | wall answers | urban cells (SMOD >= 21)")
        for yv, nm in ((1, "ES"), (0, "concrete")):
            e = d[d.y == yv]
            if len(e) == 0:
                say(f"  {nm}: none")
                continue
            q = e.area_m2.quantile([0.25, 0.5, 0.75])
            walls = ", ".join(f"{w} {n}" for w, n in e.wall.value_counts().sort_index().items())
            say(f"  {nm:8s} n {len(e)} | {q[0.5]:.1f} ({q[0.25]:.1f}, {q[0.75]:.1f}) | {walls} | urban {int((e.smod >= 21).sum())} "
                f"({(e.smod >= 21).mean():.3f})")
    open(os.path.join(od, "heldout_high_band.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def _kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); cats = sorted(set(a) | set(b)); po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def repeat(od):
    """blind repeat of 100 wall labels (Section 2.6): M1 answers the second time; M2 (main) agreement and Cohen's kappa of the two-class
    answer, confident both times; M3 changes by first class; M4 best guess, three classes, roof and building class. Bootstrap 2,000
    draws over buildings, seed 20261112"""
    OUT, say = _writer(None)
    X = pd.read_parquet(data_path("heldout_repeat"))
    say(f"labelled {len(X)} of 100; median {X.lead_s.clip(upper=600).median():.0f} s per building")
    CL = {"ADOBE_PISE": "ES", "RUBBLE_STONE": "ES", "CONCRETE_BLOCK_OR_RC": "C"}; PR = {"PROBABLY_EARTHEN_OR_STONE": "ES", "PROBABLY_CONCRETE": "C"}
    bad2 = X["flags"].fillna("").str.contains(BAD, regex=True)
    X["second"] = np.where(bad2, None, X.wall.map(CL)); X["second_any"] = np.where(bad2, None, X.wall.map(CL).fillna(X.wall_probable.map(PR)))
    rng = np.random.default_rng(20261112)

    def boot(a, b, f, B=NBOOT):
        a, b = np.asarray(a), np.asarray(b); v = [f(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(B))]
        return np.nanpercentile(v, [2.5, 97.5])

    def rep2(label, a, b):
        agr = lambda u, v: (u == v).mean(); lo, hi = boot(a, b, agr); klo, khi = boot(a, b, _kappa)
        say(f"  {label}: n {len(a)} | agreement {agr(np.asarray(a), np.asarray(b)):.3f} [{lo:.3f}, {hi:.3f}] | Cohen kappa {_kappa(a, b):.3f} "
            f"[{klo:.3f}, {khi:.3f}]")
    say("\nM1 answers the second time (first answer confident in all 100)")
    say(f"  NOT_A_BUILDING / FOOTPRINT_WRONG flagged: {int(bad2.sum())}")
    say(f"  confident wall answer again: {X.second.notna().sum()} of 100 ({X.second.notna().mean():.2f}); any wall answer (confident or best guess): "
        f"{X.second_any.notna().sum()} ({X.second_any.notna().mean():.2f})")
    for c, nm in (("ES", "earthen or stone"), ("C", "concrete")):
        g = X[X.first_class == c]; say(f"    first {nm} ({len(g)}): confident again {g.second.notna().mean():.2f}, any {g.second_any.notna().mean():.2f}")
    B = X[X.second.notna()]
    say("\nM2 (main) confident both times, earthen or stone vs concrete"); rep2("two classes", B.first_class, B.second)
    say("\nM3 by first class and direction of changes (confident both times)")
    for c, nm in (("ES", "earthen or stone"), ("C", "concrete")):
        g = B[B.first_class == c]; say(f"  first {nm}: {len(g)}, same {(g.second == c).sum()} ({(g.second == c).mean():.3f})")
    say(f"  changes ES -> C {int(((B.first_class == 'ES') & (B.second == 'C')).sum())} | C -> ES {int(((B.first_class == 'C') & (B.second == 'ES')).sum())}")
    say("\nM4 secondary")
    A2 = X[X.second_any.notna()]; rep2("best guess as second answer where no confident one", A2.first_class, A2.second_any)
    rep2("three classes (adobe / rubble stone / concrete), confident both times", B.first_wall, B.wall)
    R = X[X.first_roof.notna() & X.roof.notna() & (X.first_roof != "CANNOT_TELL") & (X.roof != "CANNOT_TELL")]
    rep2("roof (CANNOT_TELL out)", R.first_roof, R.roof)
    C = X[X.first_cls.notna() & X.cls.notna() & (X.first_cls != "CANT_TELL") & (X.cls != "CANT_TELL")]
    rep2("building class (CANT_TELL out)", C.first_cls, C.cls)
    say("\ncross-tab first (rows) x second (columns), confident wall answers, all 100:")
    say(pd.crosstab(X.first_wall, X.wall.fillna("(none)").where(~bad2, "(flagged)")).to_string())
    open(os.path.join(od, "heldout_repeat.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def _wauc2(s, y, w):
    """weighted AUC (ties 1/2)"""
    s, y, w = np.asarray(s), np.asarray(y) > 0.5, np.asarray(w)
    if y.all() or (~y).all():
        return np.nan
    sp, wp, sn, wn = s[y], w[y], s[~y], w[~y]; o = np.argsort(sn); sn, wn = sn[o], wn[o]; cw = np.concatenate([[0], np.cumsum(wn)])
    lo = np.searchsorted(sn, sp, "left"); hi = np.searchsorted(sn, sp, "right")
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (wp.sum() * wn.sum()))


def occupancy(od):
    """occupancy test (Section 6.4): fresh outlines of Casablanca-Settat (rural and mixed / urban communes) and of the Rif towns, labelled
    by use and building count; CANT_TELL out, y = DWELLING, r = n_buildings x y; weight = N_stratum over the labelled outlines of the
    stratum. Per group: weighted AUC of the home score, weighted mean score against the labelled share, Brier, weighted total ratio of
    residential buildings (lookup / labels), per size band; stratified bootstrap 2,000, seed 20261115. Context: the same on the labels the
    score was fitted on (in-sample). Second output: the gap mean score - share split by label, size band and source layer"""
    OUT, say = _writer(None)
    X = pd.read_parquet(data_path("heldout_occupancy"))
    say(f"labelled {len(X)} of 198; median {X.lead_s.clip(upper=600).median():.0f} s per outline")
    say("answers: " + ", ".join(f"{k} {v}" for k, v in X.object.value_counts().items()))
    D = X[X.object != "CANT_TELL"].copy(); D["y"] = (D.object == "DWELLING").astype(float); D["r"] = D.n_buildings * D.y
    D["weight"] = D.N_stratum / D.groupby("stratum").stratum.transform("size")

    def stats(G):
        w = G.weight.values
        return {"auc": _wauc2(G.score, G.y, w), "mean_score": np.average(G.score, weights=w), "share": np.average(G.y, weights=w),
                "brier": np.average((G.score - G.y) ** 2, weights=w), "ratio": (w * G.n_res_bld).sum() / (w * G.r).sum()}
    rng = np.random.default_rng(20261115)

    def boot(G):
        parts = [g for _, g in G.groupby("stratum")]
        return pd.DataFrame([stats(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in parts], ignore_index=True)) for _ in range(NBOOT)])
    ORDER = ["<20", "20-40", "40-80", "80-150", "150-500", ">=500", "500-2000", ">=2000"]
    for grp in ("CASA_rural_mixed", "CASA_urban", "RIF_urban"):
        G = D[D.group == grp]; st = stats(G); bt = boot(G); ci = lambda k: np.nanpercentile(bt[k], [2.5, 97.5])
        say(f"\n{grp}: labelled {int((X.group == grp).sum())}, used {len(G)} (CANT_TELL out {int(((X.group == grp) & (X.object == 'CANT_TELL')).sum())})")
        say(f"  home score: weighted AUC {st['auc']:.3f} [{ci('auc')[0]:.3f}, {ci('auc')[1]:.3f}] | weighted mean score {st['mean_score']:.3f} "
            f"[{ci('mean_score')[0]:.3f}, {ci('mean_score')[1]:.3f}] vs labelled DWELLING share {st['share']:.3f} [{ci('share')[0]:.3f}, "
            f"{ci('share')[1]:.3f}] | Brier {st['brier']:.3f}")
        say(f"  residential buildings: weighted total ratio lookup / labels {st['ratio']:.3f} [{ci('ratio')[0]:.3f}, {ci('ratio')[1]:.3f}]")
        for b in [b for b in ORDER if b in set(G.band)]:
            g = G[G.band == b]
            say(f"    {b:>9}: n {len(g):2d} | mean score {g.score.mean():.2f} vs share {g.y.mean():.2f} | lookup {g.n_res_bld.mean():.2f} vs labelled "
                f"{g.r.mean():.2f} residential buildings per outline")
    C = pd.read_parquet(data_path("heldout_occupancy_context"))
    say("\ncontext, IN-SAMPLE (the score was fitted on these labels):")
    for nm, st_, cells in (("F + S rural + mixed", "rural_mixed", ["band6", "dispersed"]), ("K + K2 urban", "urban", ["band7"])):
        T = C[C.set == st_].copy(); T["weight"] = T.N_cell / T.groupby(cells, dropna=False).N_cell.transform("size")
        T["y"] = (T.object == "DWELLING").astype(float); w = T.weight.values
        say(f"  {nm}: n {len(T)} | weighted AUC {_wauc2(T.score, T.y, w):.3f} | weighted mean score {np.average(T.score, weights=w):.3f} vs share "
            f"{np.average(T.y, weights=w):.3f} | Brier {np.average((T.score - T.y) ** 2, weights=w):.3f}")
    open(os.path.join(od, "heldout_occupancy.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")
    OUT, say = _writer(None)
    say("Set O: the home-score level (descriptive)")
    for g, G in D.groupby("group", sort=True):
        w = G.weight; W = w.sum(); gap = (w * (G.score - G.y)).sum() / W
        say(f"\n== {g}: n {len(G)} | weighted mean score {np.average(G.score, weights=w):.3f} | DWELLING share {np.average(G.y, weights=w):.3f} | gap {gap:+.3f}")
        say("  by label: n | weighted share of outlines | mean score | contribution to the gap")
        for o, H in G.groupby("object"):
            say(f"    {o:<14} {len(H):>3} | {H.weight.sum() / W:.3f} | {np.average(H.score, weights=H.weight):.3f} | {(H.weight * (H.score - H.y)).sum() / W:+.3f}")
        say("  by size band: n | DWELLING share | mean score | gap")
        for b, H in G.groupby("band", sort=False):
            say(f"    {b:<9} {len(H):>3} | {np.average(H.y, weights=H.weight):.3f} | {np.average(H.score, weights=H.weight):.3f} | "
                f"{np.average(H.score - H.y, weights=H.weight):+.3f}")
        say("  by source layer: n | DWELLING share | mean score")
        for s_, H in G.groupby("source"):
            say(f"    {s_:<5} {len(H):>3} | {np.average(H.y, weights=H.weight):.3f} | {np.average(H.score, weights=H.weight):.3f}")
    U = D[(D.group == "CASA_urban") & (D.y == 0)].sort_values("score", ascending=False)
    say(f"\n== CASA_urban outlines NOT labelled DWELLING ({len(U)}): label, band, area m2, source, score")
    for r in U.itertuples():
        say(f"  {r.object:<14} {r.band:<9} {r.area_m2:>8.1f} {r.source:<5} {r.score:.3f}")
    open(os.path.join(od, "heldout_occupancy_gap.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------
# Villa checks (Section 6.3, Online Resource 8): no wall label is used
# ---------------------------------------------------------------------------------------------------------------------------------
def census_villa_apartment():
    """census villa (V) and apartment (A) dwellings per commune (RGPH 2024): urban table columns 7 / 8 (type shares rescaled with the
    other classes and scaled to the commune's dwellings), douar table columns 10 / 11 (shares scaled to households); returns the
    urban communes and all communes (mixed communes summed). Check: (V + A) / all classes = the AV share of census_targets"""
    import geopandas as gpd
    C = ["PS", "CH", "AV", "MK"]
    iso = set(gpd.read_file(data_path("communes"), ignore_geometry=True).ISO); key = {"-".join(i.split("-")[2:]): i for i in iso}
    R = pd.read_excel(data_path("census_douars"), sheet_name=1, header=None, skiprows=4, dtype={0: str},
                      usecols=[0, 8] + list(range(10, 18)))
    R = R[R[0].astype(str).str.fullmatch(r"\d{11,13}")].copy(); R[0] = R[0].str.zfill(13)
    for c in [8] + list(range(10, 18)):
        R[c] = pd.to_numeric(R[c], errors="coerce")
    R["iso"] = (R[0].str[:3] + "-" + R[0].str[3:7]).map(key); R = R[R.iso.notna() & (R[8] > 0)]
    sh = R[list(range(10, 18))].fillna(0); R["PS"], R["CH"], R["AV"], R["MK"] = sh[15], sh[12] + sh[13] + sh[16], sh[10] + sh[11], sh[14] + sh[17]
    R["V"], R["A"] = sh[10], sh[11]; R["tot"] = R[C].sum(1); R = R[R.tot > 0]
    for c in C + ["V", "A"]:
        R[c] = R[c] / R.tot * R[8]
    RG = R.groupby("iso")[C + ["V", "A"]].sum()
    U = pd.read_excel(data_path("census_urban"), sheet_name=0, header=None, skiprows=5, dtype={0: str},
                      usecols=[0, 1, 2, 7, 8, 12, 14, 48]); U = U[U[0].notna()].copy()

    def uiso(code):
        for r in (1, 2):
            b = code[r:]
            if len(b) in (7, 8) and b[:3] + "-" + b[3:7] in key:
                return key[b[:3] + "-" + b[3:7]]
        return None
    U = U[U[1].astype(str).str.match(r"(Commune|Arrondissement) ")].copy(); U["iso"] = U[0].map(uiso); U = U[U.iso.notna()].copy()
    num = lambda v: pd.to_numeric(v, errors="coerce")
    U["n"], villa, apt, somm, aut, wo = num(U[2]), num(U[7]), num(U[8]), num(U[12]), num(U[14]), num(U[48])
    ok = U.n.notna() & villa.notna() & apt.notna() & somm.notna() & aut.notna() & wo.notna()
    U = U[ok].assign(PS=wo[ok], AV=villa[ok] + apt[ok], MK=somm[ok] + aut[ok], V=villa[ok], A=apt[ok]); U["CH"] = (100 - U.PS - U.AV - U.MK).clip(lower=0)
    U["tot"] = U[C].sum(1)
    for c in C + ["V", "A"]:
        U[c] = U[c] / U.tot * U.n
    UG = U.groupby("iso")[C + ["V", "A"]].sum()
    G = RG.add(UG, fill_value=0)
    T = pd.read_csv(data_path("census_targets")).set_index("iso")
    gv = np.abs((G.V + G.A) / G[C].sum(1) - T.AV.reindex(G.index)).max()
    assert gv < 1e-9, f"census villa + apartment share differs from the census targets ({gv:.1e})"
    return UG, G


def villa_close(od):
    """closeness check (Section 6.3): per commune, the urban-cell villa share of the apartment-or-villa dwellings (sum q_AV pi over
    sum q_AV d_AV, urban cells SMOD >= 21) against the census urban villa share V / (V + A), communes with both; statistic = mean
    |model - census| weighted by the census urban V + A"""
    OUT, say = _writer(None)
    UG, G = census_villa_apartment(); say(f"census parsed: urban {len(UG)} communes, all {len(G)}")
    cu = pd.DataFrame({"v": UG.V / (UG.V + UG.A), "w": UG.V + UG.A})[UG.V + UG.A > 0]
    P = pd.read_parquet(data_path("heldout_villa_close"))
    iso, sm, st, p3, ar, q = P.iso.values, P.smod.values, P.storeys_mean.values, P.p_3plus.values, P.area_m2.values, P.qAV.values
    urb = np.nan_to_num(sm.astype(float), nan=-1.0) >= 21
    M = dwelling_mult(iso, sm, st, p3, ar, data_path("zone_villa_fit")); vp = np.where(urb, villa_prob(iso, p3, data_path("zone_villa_fit")), 0.0)
    D = pd.DataFrame({"iso": iso, "vu": np.where(urb, q * vp, 0), "du": np.where(urb, q * M[:, 2], 0)}).groupby("iso").sum()
    say(f"residential buildings {len(P):,} in {len(D)} communes")
    J = D[["vu", "du"]].join(cu, how="inner"); J = J[J.du > 0]; J["vm"] = J.vu / J.du; d = (J.vm - J.v).abs(); wm = (d * J.w).sum() / J.w.sum()
    say(f"communes {len(J)}; weighted mean |diff| {wm:.4f} | pooled model {J.vu.sum() / J.du.sum():.4f} vs census {(J.v * J.w).sum() / J.w.sum():.4f} | "
        f"median |diff| {d.median():.4f}, P90 {d.quantile(0.9):.4f}, max {d.max():.4f}; within 0.02: {(d <= 0.02).mean():.3f}")
    open(os.path.join(od, "heldout_villa_close.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def villa_tagged(od):
    """OSM-tagged buildings (Online Resource 8): AUC of pi, villa-type against apartment, commune-cluster bootstrap (2,000, seed
    20261111, the same resamples for every score), within-commune AUC; fewer than 20 buildings in a class: not read (set beforehand)"""
    OUT, say = _writer(None)
    T = pd.read_parquet(data_path("heldout_villa_tagged")); T["y"] = (T.cls == "VILLA").astype(int)
    T["pi"] = villa_prob(T.iso.values, T.p_3plus.values, data_path("zone_villa_fit"))
    nV, nA = int(T.y.sum()), int((1 - T.y).sum()); say(f"TEST SET (urban cells, residential): VILLA-TYPE {nV}, APARTMENT {nA}, communes {T.iso.nunique()}")
    if min(nV, nA) < 20:
        say("  a class has fewer than 20 buildings: too thin to read (set beforehand); numbers below descriptive only")

    def wauc(d, s_):
        num = den = 0.0
        for _, t in d.groupby("iso"):
            v, a = t[s_].values[t.y.values == 1], t[s_].values[t.y.values == 0]
            if len(v) and len(a):
                Dd = v[:, None] - a[None, :]; num += (Dd > 0).sum() + 0.5 * (Dd == 0).sum(); den += Dd.size
        return num / den if den else np.nan, int(den)
    comm = T.iso.unique(); idx = {c: np.where(T.iso.values == c)[0] for c in comm}
    for s_, lab in (("pi", "villa probability pi"), ("p_3plus", "P(3+ storeys), lower = villa")):
        rng = np.random.default_rng(20261111)
        sc = -T[s_].values if s_ == "p_3plus" else T[s_].values; auc = roc_auc_score(T.y, sc); bs = []
        for _ in range(NBOOT):
            ii = np.concatenate([idx[c] for c in rng.choice(comm, len(comm), replace=True)]); yy = T.y.values[ii]
            if 0 < yy.sum() < len(yy):
                bs.append(roc_auc_score(yy, sc[ii]))
        T["_s"] = sc; w, npairs = wauc(T, "_s")
        say(f"  {lab:52}: AUC {auc:.3f} [{np.quantile(bs, 0.025):.3f}, {np.quantile(bs, 0.975):.3f}] ({len(bs)} resamples with both classes) | "
            f"within-commune AUC {w:.3f} ({npairs:,} pairs)")
    open(os.path.join(od, "heldout_villa_tagged.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


R_E = 6371.0


def _gc_km(lon1, lat1, lon2, lat2):
    lo1, la1, lo2, la2 = (np.radians(np.asarray(v, float)) for v in (lon1, lat1, lon2, lat2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_E * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def _pair_parts(d, a, b):
    """weighted pairs (villa mass a_i, apartment mass b_j, self-pairs out, ties 1/2): AUC numerator and denominator"""
    o = np.argsort(d, kind="mergesort"); d, a, b = d[o], a[o], b[o]; _, st = np.unique(d, return_index=True)
    Ag, Bg = np.add.reduceat(a, st), np.add.reduceat(b, st); Bl = np.concatenate([[0.0], np.cumsum(Bg)[:-1]]); ab = (a * b).sum()
    return (Ag * (Bl + 0.5 * Bg)).sum() - 0.5 * ab, a.sum() * b.sum() - ab


def _wq(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]; cw = np.cumsum(w)
    return float(np.interp(q * cw[-1], cw, x)) if cw[-1] > 0 else np.nan


def villa_location(od):
    """distance to the town centre (Online Resource 8): villa mass a = w q_AV pi and apartment mass b = w q_AV (1 - pi) per building;
    within-city AUC (villa farther = higher) pooled over the cities, city-cluster bootstrap (2,000, seed 20261111), split into pairs
    in one commune and across communes; per-city AUC; villa share by distance band. Three centre markers: the nearest town point in
    the city, one town point per city, the shop and office peak"""
    OUT, say = _writer(None)
    B = pd.read_parquet(data_path("heldout_villa_location"))
    CT = pd.read_parquet(data_path("heldout_villa_cities")).set_index("city"); NP = pd.read_parquet(data_path("heldout_villa_points"))
    B["villa_prob"] = villa_prob(B.iso.values, B.p_3plus.values, data_path("zone_villa_fit"))
    n = B.groupby("city").size(); CITIES = sorted(n[n >= 100].index, key=lambda u: -n[u]); B = B[B.city.isin(CITIES)].copy()
    B["a"], B["b"] = B.w * B.qAV * B.villa_prob, B.w * B.qAV * (1 - B.villa_prob)
    NAME = CT.name.to_dict()
    say(f"cities with >= 100 sampled buildings: {len(CITIES)} ({len(B):,} buildings, {B.iso.nunique()} communes)")
    say(f"villa share of AV buildings, all {len(CITIES)} cities: {B.a.sum() / (B.a.sum() + B.b.sum()):.3f}")
    BANDS = [0, 1, 2, 3, 5, 8, np.inf]

    def readout(label, MK):
        cities = [u for u in CITIES if u in MK]; rows = []; dist = pd.Series(np.nan, index=B.index)
        for u in cities:
            t = B[B.city == u]; pts = MK[u]
            d = np.min(np.stack([_gc_km(t.lon.values, t.lat.values, lo, la) for lo, la in pts]), axis=0); dist.loc[t.index] = d
            num, den = _pair_parts(d, t.a.values, t.b.values); nw = dw = 0.0
            for _, g in t.assign(dist=d).groupby("iso"):
                x, y = _pair_parts(g.dist.values, g.a.values, g.b.values); nw += x; dw += y
            rows.append({"city": u, "name": NAME[u], "n": len(t), "communes": t.iso.nunique(), "vshare": t.a.sum() / (t.a.sum() + t.b.sum()),
                         "num": num, "den": den, "numw": nw, "denw": dw, "auc": num / den if den > 0 else np.nan,
                         "dv": _wq(d, t.a.values, 0.5), "da": _wq(d, t.b.values, 0.5)})
        T = pd.DataFrame(rows); rng = np.random.default_rng(20261111); bs = {"all": [], "within": [], "across": []}
        for _ in range(NBOOT):
            s_ = T.iloc[rng.integers(0, len(T), len(T))]
            bs["all"].append(s_.num.sum() / s_.den.sum()); bs["within"].append(s_.numw.sum() / s_.denw.sum() if s_.denw.sum() > 0 else np.nan)
            bs["across"].append((s_.num.sum() - s_.numw.sum()) / (s_.den.sum() - s_.denw.sum()) if s_.den.sum() > s_.denw.sum() else np.nan)
        ci = lambda k: f"[{np.nanquantile(bs[k], 0.025):.3f}, {np.nanquantile(bs[k], 0.975):.3f}]"
        say(f"\n== {label}: {len(T)} cities, {int(T.n.sum()):,} sampled buildings")
        say(f"  (i)   within-city AUC (villa farther = higher): {T.num.sum() / T.den.sum():.3f} {ci('all')}")
        say(f"  (ii)  pairs in one commune (height decides): {T.numw.sum() / T.denw.sum():.3f} {ci('within')} ({T.denw.sum() / T.den.sum():.1%} of the pair mass); "
            f"pairs across communes: {(T.num.sum() - T.numw.sum()) / (T.den.sum() - T.denw.sum()):.3f} {ci('across')}")
        say(f"  (iii) per-city AUC: median {T.auc.median():.3f}; above 0.5 in {int((T.auc > 0.5).sum())} of {len(T)}")
        Bc = B[B.city.isin(cities)].assign(dist=dist); band = pd.cut(Bc.dist, BANDS, right=False); g = Bc.groupby(band, observed=False)
        say("  (iv)  villa share of AV buildings by distance from the centre: " + "; ".join(
            f"{('> 8' if np.isinf(iv.right) else f'{iv.left:g}-{iv.right:g}')} km {x.a.sum() / (x.a.sum() + x.b.sum()):.3f} (n {len(x):,})" for iv, x in g if len(x)))
        say("  (v)   per city: name | sampled | communes | villa share | AUC | median km villa / apartment")
        for _, x in T.iterrows():
            say(f"        {str(x['name'])[:34]:34} | {x.n:5} | {x.communes:3} | {x.vshare:.3f} | {x.auc:.3f} | {x.dv:5.2f} / {x.da:5.2f}")
    MKn = {u: list(zip(t.lon.values, t.lat.values)) for u, t in NP.groupby("city", sort=False) if u in CITIES}
    k = pd.Series({u: len(MKn[u]) for u in CITIES if u in MKn})
    say(f"town points: {len(k)} cities with >= 1 OSM city / town point in the city; with >= 2: {int((k >= 2).sum())} (max {int(k.max())}, {NAME[k.idxmax()]})")
    readout("nearest town point in the city", MKn)
    M2 = CT[CT.m2_lon.notna()]; readout("one town point per city", {u: [(M2.m2_lon[u], M2.m2_lat[u])] for u in M2.index})
    M1 = CT[CT.m1_lon.notna()]; readout("shop and office peak", {u: [(M1.m1_lon[u], M1.m1_lat[u])] for u in M1.index})
    open(os.path.join(od, "heldout_villa_location.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def villa_reference(od):
    """model-free reference (Online Resource 8): OSM-tagged GBA buildings of the zone in urban cells with a GBA height, centre = the
    nearest OSM city or town point; within-city AUC of the distance (villa farther = higher), cities holding both classes, each pair
    counted once, city-cluster bootstrap (2,000, seed 20261111)"""
    OUT, say = _writer(None)
    C = pd.read_parquet(data_path("heldout_villa_places"))
    say(f"OSM centre points: {len(C)} ({C.place.value_counts().to_dict()})")
    T = pd.read_parquet(data_path("heldout_villa_reference")); T["y"] = (T.cls == "VILLA").astype(int)
    say(f"test set: VILLA-TYPE {int(T.y.sum())}, APARTMENT {int((1 - T.y).sum())}")
    d, i = cKDTree(_ecef_km(C.lon.values, C.lat.values)).query(_ecef_km(T.lon.values, T.lat.values)); T["dist_km"] = 2 * R_E * np.arcsin(np.clip(d / (2 * R_E), 0, 1))
    T["centre"] = (C.place.values[i] + ": " + C.name.fillna("?").values[i] + " (" + C.osm_id.astype(str).values[i] + ")")
    for c, t in T.groupby("cls"):
        say(f"  {c:5}: distance to the nearest city / town centre P25 / P50 / P75 {' / '.join(f'{v:.2f}' for v in t.dist_km.quantile([0.25, 0.5, 0.75]))} km")
    B = T.groupby("centre").filter(lambda t: 0 < t.y.sum() < len(t)); cities = B.centre.unique()
    say(f"\ncities (nearest centre) holding both classes: {len(cities)}; VILLA-TYPE {int(B.y.sum())}, APARTMENT {int((1 - B.y).sum())}")

    def wauc(d_):
        num = den = 0.0
        for _, t in d_.groupby("centre"):
            v, a = t.dist_km.values[t.y.values == 1], t.dist_km.values[t.y.values == 0]
            if len(v) and len(a):
                Dd = v[:, None] - a[None, :]; num += (Dd > 0).sum() + 0.5 * (Dd == 0).sum(); den += Dd.size
        return (num / den if den else np.nan), int(den)
    w, npairs = wauc(B); rng = np.random.default_rng(20261111); idx = {c: B[B.centre == c] for c in cities}; bs = []
    for _ in range(NBOOT):
        s_ = pd.concat([idx[c].assign(centre=f"{c}#{k}") for k, c in enumerate(rng.choice(cities, len(cities), replace=True))]); bs.append(wauc(s_)[0])
    say(f"within-city AUC of distance to the centre (villa farther = higher): {w:.3f} [{np.quantile(bs, 0.025):.3f}, {np.quantile(bs, 0.975):.3f}] ({npairs:,} pairs)")
    say("per city with both classes: villa-type n / median km | apartment n / median km")
    for c, t in sorted(B.groupby("centre"), key=lambda kv: -kv[1].y.sum()):
        v, a = t[t.y == 1].dist_km, t[t.y == 0].dist_km
        say(f"  {c[:60]:60} | {len(v):3} / {v.median():5.2f} | {len(a):5} / {a.median():5.2f}")
    open(os.path.join(od, "heldout_villa_reference.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(OUT) + "\n")


def _ecef_km(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.c_[R_E * np.cos(la) * np.cos(lo), R_E * np.cos(la) * np.sin(lo), R_E * np.sin(la)]


def villa(od):
    villa_close(od); villa_tagged(od); villa_location(od); villa_reference(od)


TESTS = {"mountain": mountain, "earthen_region": earthen_region, "random_province": random_province, "development": development,
         "layers": layers, "high_band": high_band, "repeat": repeat, "occupancy": occupancy, "villa": villa,
         "unsure": unsure}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--test", choices=sorted(TESTS), action="append", help="test set(s) to score (default: all)")
    a = ap.parse_args()
    set_data(a.data); os.makedirs(a.out, exist_ok=True)
    for t in a.test or sorted(TESTS):
        TESTS[t](a.out)
