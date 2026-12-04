"""zone_lib.py - shared functions of the zone frame scripts (zone_frame_prep.py, zone_frame.py, zone_mask.py): projection to
EPSG:32629, area bands, rectangularity, isolation (no other frame outline within 10 m), GBA cover by Google outlines, the home score
(binomial logit), residential buildings per outline cell, the closed-form villa fit of one commune, the systematic whole-number fill of
one commune, the census table per commune and unique ids for repeated Google plus codes. Only census_T reads files (communes,
census_targets, census_douars of the data json named by EXPOSURE_DATA)."""
import numpy as np, pandas as pd, shapely
import common
from pyproj import Transformer

C4 = ["PS", "CH", "AV", "MK"]
BL6 = ["<20", "20-40", "40-80", "80-150", "150-500", ">=500"]
BL7 = ["<20", "20-40", "40-80", "80-150", "150-500", "500-2000", ">=2000"]
_TR = Transformer.from_crs(4326, 32629, always_xy=True)


def to32629(wkb):
    """WKB in EPSG:4326 -> shapely geometries in EPSG:32629 (one transform for every outline, also east of 6 W)"""
    return shapely.transform(shapely.from_wkb(np.asarray(wkb, dtype=object)), lambda xy: np.c_[_TR.transform(xy[:, 0], xy[:, 1])])


def xy32629(lon, lat):
    return _TR.transform(np.asarray(lon, float), np.asarray(lat, float))


def band6(area):
    return np.asarray(pd.cut(np.asarray(area, float), [0, 20, 40, 80, 150, 500, np.inf], right=False, labels=BL6).astype(str))


def band7(area):
    return np.asarray(pd.cut(np.asarray(area, float), [0, 20, 40, 80, 150, 500, 2000, np.inf], right=False, labels=BL7).astype(str))


def rectang(G):
    """G in EPSG:32629: area / area of the minimum rotated rectangle"""
    R = shapely.minimum_rotated_rectangle(G)
    return shapely.area(G) / np.maximum(shapely.area(R), 1e-6)


def isolated10(G_core, G_pool, self_pos):
    """No other frame outline within 10 m. G_core = the outlines to test, G_pool = every frame outline that can be a
    neighbour (the core ones included), self_pos[i] = position of core outline i in G_pool."""
    i, j = shapely.STRtree(G_pool).query(G_core, predicate="dwithin", distance=10.0)
    has = np.zeros(len(G_core), bool)
    has[i[j != np.asarray(self_pos)[i]]] = True
    return ~has


def gba_cover(G_cand, G_google):
    """At t = 0.70: share of each candidate GBA polygon's area covered by the union of the Google
    conf >= 0.70 polygons that intersect it (G_google must hold only conf >= 0.70 polygons)"""
    c = np.zeros(len(G_cand))
    if len(G_cand) == 0 or len(G_google) == 0:
        return c
    ii, jj = shapely.STRtree(G_google).query(G_cand, predicate="intersects")
    for k in np.unique(ii):
        u = shapely.union_all(G_google[jj[ii == k]])
        c[k] = shapely.area(shapely.intersection(G_cand[k], u)) / shapely.area(G_cand[k])
    return c


# ---- home score (statsmodels GLM Binomial logit predict)
NAMES_R = ["const", "log_area", "log_area2", "dispersed", "isolated10"]
NAMES_U = ["const", "log_area", "log_area2", "isolated10"]


def design(area, dispersed, iso10, rural):
    la = np.log(np.asarray(area, float))
    cols = [np.ones(len(la)), la, la ** 2] + ([np.asarray(dispersed).astype(float)] if rural else []) + [np.asarray(iso10).astype(float)]
    return np.column_stack(cols)


def home_score(area, dispersed, iso10, rural, params):
    """statsmodels GLM.predict for the Binomial family with the logit link: inverse link of design @ params"""
    z = np.dot(design(area, dispersed, iso10, rural), np.asarray(params, float))
    t = np.exp(-z)
    return 1.0 / (1.0 + t)


# ---- residential buildings per outline: one value per cell
def nres_cell(area, smod, rect, urban_frame):
    """rural + mixed frame: < 20 / 20-40 m2 x dispersed (SMOD 10-12) or clustered, 40-80, 80-150, 150-500 / >= 500 x rectangularity
    >= 0.8 or not; urban frame: band7"""
    area = np.asarray(area, float)
    if urban_frame:
        return band7(area).astype(object)
    d = np.where(np.isin(np.asarray(smod, float), [10, 11, 12]), "disp", "clus").astype(object)
    r = np.where(np.asarray(rect, float) >= 0.8, "r8", "r<8").astype(object)
    return np.where(area < 20, "<20|" + d, np.where(area < 40, "20-40|" + d, np.where(area < 80, "40-80", np.where(
        area < 150, "80-150", np.where(area < 500, "150-500|" + r, ">=500|" + r))))).astype(object)


# ---- villa fit (villa_fit_v4.py): the closed form of one commune
def villa_sums(w, p3, st, area):
    """Sums over the commune's residential urban-cell (SMOD >= 21) buildings; area = attribute area_m2"""
    w, p3, st, area = (np.asarray(x, float) for x in (w, p3, st, area))
    k = np.maximum(1.0, st * area / 80.0); pi0 = 1.0 - p3
    return dict(w=float(w.sum()), N0=float((w * pi0).sum()), K=float((w * k).sum()), M0=float((w * pi0 * (k - 1)).sum()),
                Pp=float((w * p3).sum()), Q=float((w * p3 * (k - 1)).sum()))


def villa_row(S, v):
    """Regime and f / g of one commune: S = villa_sums, v = census villa target (NaN = none)"""
    w, N0, K, M0, Pp, Q = (S[c] for c in ("w", "N0", "K", "M0", "Pp", "Q"))
    vh = N0 / (K - M0) if K - M0 > 0 else np.nan
    if not np.isfinite(v) or w <= 0:
        reg = "h"
    else:
        reg = "f" if vh >= v else "g"          # NaN >= v is False -> g, as the vectorised original
    f, g = 1.0, 0.0
    if reg == "f":
        den = N0 + v * M0
        f = float(np.clip(v * K / den, 0, 1)) if den > 0 else 1.0
    elif reg == "g":
        den = Pp + v * Q
        g = float(np.clip((v * (K - M0) - N0) / den, 0, 1)) if den > 0 else 0.0
    piN = f * N0 if reg == "f" else (N0 + g * Pp if reg == "g" else N0)
    piM = f * M0 if reg == "f" else (M0 + g * Q if reg == "g" else M0)
    return dict(S, v_target=v, v_height=vh, regime=reg, f=f, g=g, v_fit=piN / (K - piM) if K - piM != 0 else np.nan)


# ---- systematic whole-number fill of one commune
_CL = np.array(C4)


def systematic(g):
    """g: one commune's occupancy frame (score, cap int, storeys_mean, area, U, qPS..qMK, band7, dispersed, isolated10, source, id), in
    the frame order. Returns g with cls, e, units_sys, topup (index kept)."""
    g = g.copy()
    g["cls"] = _CL[np.argmax(g[["qPS", "qCH", "qAV", "qMK"]].values, axis=1)]
    g["dispersed"] = g.dispersed.astype(bool)
    g["band_rank"] = g.band7.map({b: k for k, b in enumerate(BL7)})
    Uc = int(round(g.U.iloc[0])); sc = g.score * g.cap
    if sc.sum() >= Uc:
        e = Uc * sc / sc.sum(); top = False
    else:
        f = g.score * g.storeys_mean * g.area; e = sc + (Uc - sc.sum()) * f / f.sum(); top = True
    g["e"] = e; g["topup"] = top
    o = g.sort_values(["cls", "band_rank", "dispersed", "isolated10", "score", "source", "id"], ascending=[True, True, True, True, False, True, True])
    C = np.cumsum(o.e.values); k = np.floor(C + 0.5).astype(int); u = np.diff(np.r_[0, k])
    g["units_sys"] = 0
    g.loc[o.index, "units_sys"] = u
    assert u.sum() == Uc and (u >= 0).all(), "CHECK fill: units != census units"
    if not top:
        assert (g.units_sys <= g.cap).all(), "CHECK fill: units above capacity where homes >= units"
    return g.drop(columns=["band_rank"])


# ---- census per commune
def census_T():
    import geopandas as gpd
    T = pd.read_csv(common.data_path("census_targets")).set_index("iso"); T["U"] = T.n_rural + T.n_urban
    T["ctype"] = np.select([T.n_urban == 0, T.n_rural == 0], ["rural", "urban"], "mixed")
    iso_all = set(gpd.read_file(common.data_path("communes"), ignore_geometry=True).ISO); key = {"-".join(i.split("-")[2:]): i for i in iso_all}
    R = pd.read_excel(common.data_path("census_douars"), sheet_name=1, header=None, skiprows=4, dtype={0: str})
    R = R[R[0].astype(str).str.fullmatch(r"\d{11,13}")].copy(); R[0] = R[0].str.zfill(13); R[8] = pd.to_numeric(R[8], errors="coerce")
    R["iso"] = (R[0].str[:3] + "-" + R[0].str[3:7]).map(key); R = R[R.iso.notna() & (R[8] > 0)]
    T["n_rural_all"] = R.groupby("iso")[8].sum().reindex(T.index).fillna(0.0); T["U_all"] = T.n_rural_all + T.n_urban
    return T


def census_units(T, iso):
    """occupancy unit total of a commune: U_all for rural / mixed (households_final), n_urban for urban (urban_final)"""
    t = T.loc[iso]
    return float(t.n_urban) if t.ctype == "urban" else float(t.U_all)

def unique_google_ids(D):
    """Google keys (source gob, id = plus code) whose plus code repeats: 22 plus codes on 44 outlines in the zone, different
    outlines ((plus code, lon, lat) unique). Both kept (no drop rule); within a
    repeated plus code the copies are ordered by (lon, lat) and the 2nd, 3rd ... get id + '~2', '~3'. Value-based, so every script that
    reads these outlines (prep, bundle, mask) gives the same ids. Returns (D with unique ids, number of ids changed)."""
    assert D.index.is_unique, "unique_google_ids: index not unique (use ignore_index / reset_index)"
    d = D.id.duplicated(keep=False).values
    if not d.any(): return D, 0
    E = D[d].sort_values(["id", "lon", "lat"], kind="mergesort")
    assert not E.duplicated(["id", "lon", "lat"]).any(), "a plus code repeated with the same point"
    k = E.groupby("id", sort=False).cumcount().values
    D = D.copy(); D.loc[E.index, "id"] = np.where(k > 0, E.id.values + "~" + (k + 1).astype(str), E.id.values)
    assert not D.id.duplicated().any(); return D, int((k > 0).sum())
