"""Storey rule (paper 3.4): whole-storey mixes from the GBA height, by building kind (self-built / city-type) and settlement; and the
estimate of its parameters (python storeys.py estimate --data D --out O -> storey_params.json, case_storey_params.json).

Storey parameters: the storey mixes of the storey rule from the OSM buildings with integer building:levels
matched one-to-one (IoU >= 0.5) to GBA footprints (osm_levels: id, iso, lon, lat, levels, h = GBA height, smod), medina
outlines excluded; and the low / high ends of Table 8 (commune-cluster bootstrap).
  HS1 = HC1  GHS-SMOD >= 21, GBA height missing or < 3 m: mix of 1 / 2 / 3 / 4+ storeys
  PC2        city-type, GHS-SMOD >= 21, 3 <= GBA < 5 m: P(1 storey | 1 or 2)
  BR         rural (GHS-SMOD < 21), 3 <= GBA < 4.5 m: P(1 storey) = n1 / n, rest 2 storeys
  BS         GHS-SMOD >= 21, 3 <= GBA < 4.5 m: mix of 1 / 2 / 3 / 4+
  B3S        GHS-SMOD >= 21, 7.5 < GBA <= 10.5 m: mix of 1 / 2 / 3 / 4 / 5-7 / 8+
  B3R        7.5 < GBA <= 10.5 m (all matches; rural ones too few): P(1 storey), rest 2 storeys
  P1 = 0.825 (rural self-built, GBA missing or < 3 m: P(1 storey)), H8E = 6 (storeys of GBA > 22 m), MEDH2 = (0.6, 0.4) (medina,
  4.5 < GBA <= 7.5 m: 2 / 3 storeys, author choice): fixed values.
Ends (Table 8, storeys_low / storeys_high): per cell 2,000 commune-cluster bootstrap replicates (seed 20261113, cells in the order P1,
HS1 = HC1, PC2, BR, BS, B3S, B3R); the replicate at the 2.5th / 97.5th percentile of mean storeys (nearest rank) replaces the value in
every cell at once. joint_low / joint_high: the ends with the medina rule of medina_storeys_2 (no MEDH2: medina buildings 2 storeys)."""
import numpy as np
import pandas as pd
from scipy.special import expit

V = np.array([1, 2, 3, 4, 5, 6, 8], float)          # storey values (4+ counted 4; 5-7 counted 5; 8+ counted 8; GBA > 22 m counted 6)
VI = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 6}


def hclass(h):
    return np.select([h <= 4.5, h <= 7.5, h <= 10.5, h <= 13.5, h <= 22], [1, 2, 3, 4, 5], 8).astype(float)


def medina(lon, lat, medina_layer):
    """True for points inside the medina layer (polygons)."""
    import geopandas as gpd
    M = gpd.read_file(medina_layer)
    P = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
    j = gpd.sjoin(P, M.to_crs(4326)[["geometry"]], predicate="within")
    return np.isin(np.arange(len(lon)), j.index)


def _v4(m4):
    o = np.zeros((m4.shape[0], 7)); o[:, :4] = m4
    return o


def _band(k):
    o = np.zeros((len(k), 7)); o[np.arange(len(k)), [VI[int(x)] for x in k]] = 1.0
    return o


def storey_mixes(h, smod, med, R):
    """(H_s, H_c): (n, 7) storey mixes over V for self-built and city-type buildings, from the GBA height h (m; NaN or < 3 m = no
    usable height), the GHS-SMOD class (>= 21 = town) and the medina flag. R = the fitted parameters of the storey rule."""
    h = np.asarray(h, float); n = len(h); hz = np.nan_to_num(h, nan=0.0); k = hclass(hz)
    ok3 = np.isfinite(h) & (h >= 3); ok5 = np.isfinite(h) & (h >= 5); sub = np.asarray(smod, float) >= 21; med = np.asarray(med, bool)
    low = ok3 & (h < 4.5); t = lambda v: np.tile(np.asarray(v, float), (n, 1))
    mixL = np.where(sub[:, None], t(R["BS"]), t(R["BR"]))
    fb_s = np.where(sub[:, None], t(R["HS1"]), t([R["P1"], 1 - R["P1"], 0, 0]))
    HC2 = [R["PC2"], 1 - R["PC2"], 0, 0]
    s_mix = np.where((~ok3)[:, None], fb_s, mixL); s_use = ~ok3 | low
    c_mix = np.where(med[:, None], t([0.5, 0.5, 0, 0]), np.where((~ok3)[:, None], t(R["HC1"]), np.where((ok3 & ~ok5)[:, None], t(HC2), mixL)))
    c_use = np.where(med, ~ok3, ~ok5 | low)
    Hs = np.where(s_use[:, None], _v4(s_mix), _band(k)); Hc = np.where(c_use[:, None], _v4(c_mix), _band(k))
    m3 = ok3 & (k == 3); M6 = np.where(sub[:, None], t(R["B3S"]), t(R["B3R"]))
    M6v = np.zeros((n, 7)); M6v[:, [0, 1, 2, 3, 4, 6]] = M6
    Hs = np.where(m3[:, None], M6v, Hs); Hc = np.where((m3 & ~med)[:, None], M6v, Hc)
    m8 = ok3 & (k == 8); b8 = np.zeros(7); b8[VI[int(R["H8E"])]] = 1.0
    Hs = np.where(m8[:, None], b8, Hs); Hc = np.where(m8[:, None], b8, Hc)
    mm = med & ok3 & (k == 2); bm = np.zeros(7); bm[1], bm[2] = R["MEDH2"]
    Hs = np.where(mm[:, None], bm, Hs); Hc = np.where(mm[:, None], bm, Hc)
    # cell label = rule branch (settlement, medina, height cell)
    hc = np.select([~ok3, low, ok3 & ~ok5, (k == 2), m3], ["nohgt", "3-4.5", "4.5-5", "5-7.5", "7.5-10.5"], "band" + k.astype(int).astype(str))
    cell = np.char.add(np.char.add(np.where(sub, "town|", "rural|"), np.where(med, "med|", "")), hc.astype(str))
    return Hs, Hc, cell


def blend(st, h, smod, med, R, p3=None):
    """(H (n, 7), w, cell): the storey mix of each building, w x city-type + (1 - w) x self-built, with the city-type weight w
    recovered from the expected storeys st where the two kinds differ (0 elsewhere); checks that st (and p3) are reproduced."""
    Hs, Hc, cell = storey_mixes(h, smod, med, R); Es, Ec = Hs @ V, Hc @ V; st = np.asarray(st, float); sub = np.asarray(smod, float) >= 21
    dif = sub & (np.abs(Ec - Es) > 1e-9); w = np.zeros(len(st)); w[dif] = (st[dif] - Es[dif]) / (Ec[dif] - Es[dif])
    same = ~dif
    assert (float(np.abs(st[same] - Es[same]).max()) if same.any() else 0.0) < 1e-6
    assert (not dif.any()) or (w[dif].min() > -1e-6 and w[dif].max() < 1 + 1e-6)
    w = np.clip(w, 0, 1); H = w[:, None] * Hc + (1 - w[:, None]) * Hs
    assert np.abs(H @ V - st).max() < 1e-6
    if p3 is not None:
        assert float(np.abs(H[:, 2:].sum(1) - np.asarray(p3, float)).max()) < 1e-6
    return H, w, cell


def wbin(w, Hs_ne_Hc):
    """city-weight bin of 0.25 where the two kinds differ, else 0"""
    return np.where(Hs_ne_Hc, np.minimum((np.asarray(w) * 4).astype(int), 3), 0)


def hilbert_index(lon, lat, order=20, box=(-17.5, 20.0, -0.5, 37.0)):
    """position on a Hilbert curve of the given order over one fixed national square (lon0, lat0, lon1, lat1; cell about 1.8 m at
    order 20): a deterministic map order that keeps neighbours close (standard xy2d)."""
    n = 1 << order; side = box[2] - box[0]; assert abs(side - (box[3] - box[1])) < 1e-12
    x = np.clip(np.floor((np.asarray(lon, float) - box[0]) / side * n), 0, n - 1).astype(np.int64)
    y = np.clip(np.floor((np.asarray(lat, float) - box[1]) / side * n), 0, n - 1).astype(np.int64)
    d = np.zeros(x.shape, np.int64); s = n >> 1
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64); ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        fl = (ry == 0) & (rx == 1); x = np.where(fl, n - 1 - x, x); y = np.where(fl, n - 1 - y, y)
        sw = ry == 0; x, y = np.where(sw, y, x), np.where(sw, x, y)
        s >>= 1
    return d


def hand_out_even(H, groups, pos, tie):
    """whole storeys: per group the counts per storey value are the largest remainder of the summed mixes (total = group size); slot k
    (1..f_v) of value v gets the due point (k - 0.5) / f_v, all slots are sorted by due point (ties: lower value first) and dealt to the
    group's buildings in map order (pos ascending, ties by tie). Buildings whose mix is one value get it directly.
    Returns (storeys, spread flag)."""
    n = H.shape[0]; out = np.full(n, np.nan); one = H.max(1) > 1 - 1e-9
    out[one] = V[H[one].argmax(1)]
    sp = ~one
    for g in np.unique(groups[sp]):
        ix = np.where(sp & (groups == g))[0]; x = H[ix].sum(0); f = np.floor(x + 1e-9).astype(int); r = len(ix) - f.sum()
        o = np.argsort(-(x - f), kind="stable"); f[o[:r]] += 1; assert f.sum() == len(ix)
        val = np.repeat(V, f); due = np.concatenate([(np.arange(fv) + 0.5) / fv if fv > 0 else np.empty(0) for fv in f])
        seq = val[np.lexsort((val, due))]
        ordr = ix[np.lexsort((tie[ix], pos[ix]))]
        out[ordr] = seq
    assert np.isfinite(out).all()
    return out, sp


def hilbert_selftest(order=4):
    """check of hilbert_index: a bijection on the 2^order grid, and every step of the curve moves to a 4-neighbour"""
    n = 1 << order; side = 17.0; gx, gy = np.meshgrid(np.arange(n), np.arange(n)); gx, gy = gx.ravel(), gy.ravel()
    d = hilbert_index(-17.5 + (gx + 0.5) * side / n, 20.0 + (gy + 0.5) * side / n, order=order)
    assert np.array_equal(np.sort(d), np.arange(n * n)); o = np.argsort(d)
    assert (np.abs(np.diff(gx[o])) + np.abs(np.diff(gy[o])) == 1).all()
    return True


# ---- GEM storey bins by kind (shares step) ----
EV = np.array([1.0, 2.0, 3.0, 4.0])


def _t(v, n): return np.tile(np.asarray(v, float), (n, 1))
def _cal(R, h, sub):
    """option 2 storey mixes (n, 4) on GBA height h"""
    a, b = R["CALR"]; pr = expit(a + b * h); rur = np.c_[pr, 1 - pr, 0 * h, 0 * h]
    t1, t2, t3, s = R["CALS"]; c = expit(np.c_[t1 - s * h, t2 - s * h, t3 - s * h]); su = np.c_[c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 1], 1 - c[:, 2]]
    return np.where(sub[:, None], su, rur)
def _cap2(H): o = H.copy(); o[:, 2:] = 0.0; return o / o.sum(1, keepdims=True)
def kinds(h, smod, med, R):
    """storey rule R per building and kind (s = self-built, c = city-type, e = ES): E (expected storeys), P3, P1, H5 (n, 5 GEM bins H:1, H:2, H:3, H:4-7, H:>7)"""
    h = np.asarray(h, float); n = len(h); k = hclass(np.nan_to_num(h, nan=0.0)); ok3 = np.isfinite(h) & (h >= 3); ok5 = np.isfinite(h) & (h >= 5)
    sub = np.ones(n, bool) if R.get("SUB_ALL") else (np.asarray(smod) >= 21); med = np.asarray(med, bool)
    HC2 = R["HC2"] if "HC2" in R else [R["PC2"], 1.0 - R["PC2"], 0.0, 0.0]
    low = np.zeros(n, bool); mixL = np.zeros((n, 4))
    if "BR" in R: low = ok3 & (h < 4.5); mixL = np.where(sub[:, None], _t(R["BS"], n), _t(R["BR"], n))
    if "CALR" in R: low = ok3 & (h < 7.5); mixL = _cal(R, np.nan_to_num(h, nan=0.0), sub)
    fb_s = np.where(sub[:, None], _t(R["HS1"], n), _t([R["P1"], 1 - R["P1"], 0, 0], n))
    # mix (n, 4) and use_mix flag per kind; where use_mix is False the GBA band k applies
    s_mix = np.where((~ok3)[:, None], fb_s, mixL); s_use = ~ok3 | low
    c_mix = np.where(med[:, None], _t([0.5, 0.5, 0, 0], n), np.where((~ok3)[:, None], _t(R["HC1"], n), np.where((ok3 & ~ok5)[:, None], _t(HC2, n), mixL)))
    c_use = np.where(med, ~ok3, ~ok5 | low)
    e_mix = np.where((~ok3)[:, None], _t([0.5, 0.5, 0, 0], n), _cap2(np.where(low[:, None], mixL, _t([1, 0, 0, 0], n)))); e_use = ~ok3 | low
    out = {}
    for nm, mix, use, cap in (("s", s_mix, s_use, 8), ("c", c_mix, c_use, 8), ("e", e_mix, e_use, 2)):
        kk = np.minimum(k, cap); bi = np.select([kk == 1, kk == 2, kk == 3, (kk == 4) | (kk == 5)], [0, 1, 2, 3], 4)
        Hb = np.zeros((n, 5)); Hb[np.arange(n), bi] = 1.0; Hm = np.c_[mix, np.zeros(n)]
        out[nm] = {"E": np.where(use, mix @ EV, kk), "P3": np.where(use, mix[:, 2] + mix[:, 3], (kk >= 3).astype(float)),
                   "P1": np.where(use, mix[:, 0], (kk == 1).astype(float)), "H5": np.where(use[:, None], Hm, Hb)}
    if "B3S" in R:   # add. 67 (a): band H3 (7.5 < GBA <= 10.5 m) -> OSM 6-bin mix 1 / 2 / 3 / 4 / 5-7 / 8+ (5-7 counted 5, 8+ counted 8)
        m3 = ok3 & (k == 3); M6 = np.where(sub[:, None], _t(R["B3S"], n), _t(R["B3R"], n)); E6 = np.array([1.0, 2, 3, 4, 5, 8])
        for nm, where_ in (("s", m3), ("c", m3 & ~med), ("e", m3)):
            X = M6 if nm != "e" else np.c_[M6[:, :2] / M6[:, :2].sum(1, keepdims=True), np.zeros((n, 4))]
            H5 = np.c_[X[:, 0], X[:, 1], X[:, 2], X[:, 3] + X[:, 4], X[:, 5]]; o = out[nm]
            o["E"] = np.where(where_, X @ E6, o["E"]); o["P3"] = np.where(where_, X[:, 2:].sum(1), o["P3"])
            o["P1"] = np.where(where_, X[:, 0], o["P1"]); o["H5"] = np.where(where_[:, None], H5, o["H5"])
    if "H8E" in R:   # add. 67 (b): band H8 (GBA > 22 m) counted H8E storeys (GEM bin H:4-7 when H8E <= 7); ES capped at 2 is unaffected
        m8 = ok3 & (k == 8); b8 = np.zeros(5); b8[3 if R["H8E"] <= 7 else 4] = 1.0
        for nm in ("s", "c"):
            o = out[nm]; o["E"] = np.where(m8, float(R["H8E"]), o["E"]); o["H5"] = np.where(m8[:, None], b8[None, :], o["H5"])
    if "MEDH2" in R:   # add. 74: medina, 4.5 < GBA <= 7.5 m, self-built and city-type -> H2 / H3 = MEDH2 (author assumption); ES unchanged
        mm = med & ok3 & (k == 2); p2, p3 = R["MEDH2"]; b = np.array([0.0, p2, p3, 0.0, 0.0])
        for nm in ("s", "c"):
            o = out[nm]; o["E"] = np.where(mm, 2 * p2 + 3 * p3, o["E"]); o["P3"] = np.where(mm, p3, o["P3"])
            o["P1"] = np.where(mm, 0.0, o["P1"]); o["H5"] = np.where(mm[:, None], b[None, :], o["H5"])
    return out


# ---- storey parameters from the OSM building levels (storeys.py estimate) ----
P1, H8E, MEDH2 = 0.825, 6, [0.6, 0.4]
SEED_ENDS = 20261113


def osm_levels(path, medina_layer):
    """the matched OSM buildings (lon / lat known) and their medina flag"""
    M = pd.read_csv(path, usecols=["id", "iso", "lon", "lat", "levels", "h", "smod"], dtype={"id": str}).reset_index(drop=True)
    M = M[M.lon.notna()].reset_index(drop=True)
    return M, medina(M.lon.values, M.lat.values, medina_layer)


def main_params(M, med):
    """the storey rule's parameters (module docstring), in the order of the deposited table"""
    L = np.minimum(M.levels.values, 4).astype(int); h = M.h.values; s = (M.smod.values >= 21) & ~med
    c1 = np.bincount(L[s & ~(h >= 3)] - 1, minlength=4); c2 = np.bincount(L[s & (h >= 3) & (h < 5)] - 1, minlength=4)
    H1 = (c1 / c1.sum()).round(6).tolist(); PC2 = round(float(c2[0] / (c2[0] + c2[1])), 6)
    N = M[~med].reset_index(drop=True); L = np.minimum(N.levels.values, 4).astype(int); h = N.h.values
    rur, sub = N.smod.values < 21, N.smod.values >= 21; b = (h >= 3) & (h < 4.5)
    p1 = float(np.mean(L[b & rur] == 1)); BR = [round(x, 6) for x in [p1, 1 - p1, 0.0, 0.0]]
    BS = [round(x, 6) for x in [float(np.mean(L[b & sub] == j)) for j in (1, 2, 3, 4)]]
    T = N[(h > 7.5) & (h <= 10.5)].reset_index(drop=True); lv = T.levels.values.astype(int); C6 = np.select([lv <= 4, lv <= 7], [lv - 1, 4], 5)
    B3S = [round(float(x), 6) for x in np.bincount(C6[T.smod.values >= 21], minlength=6) / int((T.smod.values >= 21).sum())]
    q = float(np.mean(C6 == 0)); B3R = [round(q, 6), round(1 - q, 6), 0.0, 0.0, 0.0, 0.0]
    return {"P1": P1, "HS1": H1, "HC1": H1, "PC2": PC2, "BR": BR, "BS": BS, "B3S": B3S, "B3R": B3R, "H8E": H8E, "MEDH2": list(MEDH2)}


def ends(M, med, R, nb=2000):
    """low / high ends of the storey parameters (module docstring); returns (low, high) rules"""
    M = M[~med].reset_index(drop=True); M["iso"] = M.iso.fillna("none")
    h = M.h.values.astype(float); lv = M.levels.values.astype(int); rur = M.smod.values < 21; sub = ~rur; ok3 = np.isfinite(h) & (h >= 3)
    L4 = np.minimum(lv, 4) - 1; L6 = np.select([lv <= 4, lv <= 7], [lv - 1, 4], 5)
    cells = [(["P1"], rur & ~ok3 & (M.iso.values != "none"), L4, 4, "p1"), (["HS1", "HC1"], sub & ~ok3, L4, 4, "mix"),
             (["PC2"], sub & ok3 & (h < 5), L4, 4, "p12"), (["BR"], rur & ok3 & (h < 4.5), L4, 4, "p1"),
             (["BS"], sub & ok3 & (h < 4.5), L4, 4, "mix"), (["B3S"], sub & (h > 7.5) & (h <= 10.5), L6, 6, "mix"),
             (["B3R"], (h > 7.5) & (h <= 10.5), L6, 6, "p1")]
    VAL = {4: np.array([1, 2, 3, 4.]), 6: np.array([1, 2, 3, 4, 6, 8.])}

    def est(y, K, kind):
        c = np.bincount(y, minlength=K).astype(float)
        return c / c.sum() if kind == "mix" else np.array([c[0] / c.sum()]) if kind == "p1" else np.array([c[0] / (c[0] + c[1])])
    rng = np.random.default_rng(SEED_ENDS); LO, HI = {}, {}
    for keys, mask, Y, K, kind in cells:
        iso = M.iso.values[mask]; y = Y[mask]
        if kind == "p12":
            iso, y = iso[y <= 1], y[y <= 1]
        U = np.unique(iso); idx = {u: np.flatnonzero(iso == u) for u in U}
        B = np.array([est(y[np.concatenate([idx[u] for u in rng.choice(U, len(U), replace=True)])], K, kind) for _ in range(nb)])
        ad = R[keys[0]]

        def full(theta):
            if kind == "mix":
                return [float(x) for x in theta]
            p = float(theta[0])
            return p if np.isscalar(ad) else [p, 1.0 - p] + [0.0] * (len(ad) - 2)
        ms = np.array([float(b @ VAL[K]) if kind == "mix" else float(b[0]) + 2 * (1 - float(b[0])) for b in B]); o = np.argsort(ms, kind="stable")
        jlo, jhi = o[int(np.ceil(0.025 * nb)) - 1], o[int(np.ceil(0.975 * nb)) - 1]
        for k in keys:
            LO[k], HI[k] = full(B[jlo]), full(B[jhi])
    lo, hi = dict(R), dict(R); lo.update(LO); hi.update(HI)
    return lo, hi


def case_params(R, lo, hi):
    """storey rules of the Table 8 cases with their own rule"""
    nomed = lambda d: {k: v for k, v in d.items() if k != "MEDH2"}
    return {"storeys_low": lo, "storeys_high": hi, "joint_low": nomed(lo), "joint_high": nomed(hi), "medina_storeys_2": nomed(R)}


def estimate(od, data_path):
    """storey_params.json and case_storey_params.json from the inputs osm_levels and medina"""
    import json
    import os
    os.makedirs(od, exist_ok=True)
    M, med = osm_levels(data_path("osm_levels"), data_path("medina")); R = main_params(M, med); lo, hi = ends(M, med, R)
    json.dump(R, open(os.path.join(od, "storey_params.json"), "w", encoding="utf-8"), indent=1)
    json.dump(case_params(R, lo, hi), open(os.path.join(od, "case_storey_params.json"), "w", encoding="utf-8"), indent=1)
    print(f"matched OSM buildings {len(M):,} (medina {int(med.sum()):,}); storey parameters {', '.join(R)}; Table 8 storey cases "
          f"{', '.join(case_params(R, lo, hi))}", flush=True)


if __name__ == "__main__":
    import argparse
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import set_data, data_path
    ap = argparse.ArgumentParser(description="storey parameters of the storey rule and of the Table 8 cases from the OSM building levels")
    ap.add_argument("command", choices=["estimate"]); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); set_data(a.data); estimate(a.out, data_path)
