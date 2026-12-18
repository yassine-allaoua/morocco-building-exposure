"""Shares (paper 5.3, 6.3): weighted shares of the residential stock of the study zone by region - census dwelling class, wall group,
storeys, code level and the GEM-style joint classes - with cluster-bootstrap intervals.

Input (one table per item, names in common.FILES):
  zone_rows        one row per sampled building or piece of a split building: iso, kind (gba / gob / win), source, id, area_piece,
                   smod, gba_height_m, class probabilities qPS / qCH / qAV / qMK, storeys, p_3plus, city_weight, medina,
                   residential_weight, boot_slot (the cluster's place in the draw order of the bootstrap)
  zone_communes    every sample commune: iso, N_c (footprints >= 10 m2), n_rural / n_urban (census dwellings), zone
  zone_villa_fit   per commune villa regime and factors (dwelling rule)
  zone_meta        number of cluster slots in the bootstrap draw order
  storey_params    the storey rule
  census_urban     RGPH 2024 urban housing by commune (age classes read for the code level; Tanger-Assilah: codes and totals only)
  gem_1km, gem_summary  (--gem) the GEM residential exposure model for Morocco (v2026.0.0, 1 km grid) and its public summary by
                   taxonomy, as downloaded from GEM; communes (commune boundaries) to place the GEM cells
Output: shares.csv (one row per region x dimension x category), totals.csv, young_shares.csv (census under-20 shares per commune);
with --gem also gem_compare.csv / gem_compare_counts.csv / gem_compare.txt (our shares beside GEM in the same communes) and
gem_code_by_wall.txt (GEM code level by wall family in the concrete-and-block group).
Usage: python shares.py --data D --out O [--gem]"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import set_data, data_path          # noqa: E402
import storeys                                   # noqa: E402

pd.set_option("compute.use_numexpr", False)
pd.set_option("compute.use_bottleneck", False)
key = ["source", "id"]
HB = ["H:1", "H:2", "H:3", "H:4-7", "H:>7"]
CD = ["CDN", "CDL", "CDM"]
CDNv = np.array([1.0, 0.0, 0.0])
NB, SEED = 1000, 20261107
_SENSH = "zone_villa_fit_sensH"
# Table 8 sensitivity cases: rows = the case changes per-building columns (deposited, cases/<case>_rows.parquet: storeys and the share of
# 3+ storeys from other storey parameters, the corrected urban-centre weight, or the class probabilities of a refit); storey = own storey
# rule (case_storey_params.json); villa = other villa fit; enl = ENL 2012 dwelling sizes. The young-houses row of Table 8 is the final
# model's code_concrete_sens rows (no run).
CASES = {"final": {},
         "storeys_low": dict(rows=True, storey=True), "storeys_high": dict(rows=True, storey=True),
         "city_weight_refit": dict(rows=True), "city_weight_shares": dict(rows=True),
         "medina_storeys_2": dict(rows=True, storey=True),
         "villa_height_only": dict(villa=_SENSH), "dwelling_sizes_enl": dict(enl=True),
         "joint_low": dict(rows=True, storey=True, villa=_SENSH, enl=True),
         "joint_high": dict(rows=True, storey=True, villa=_SENSH, enl=True)}


def crow(i):
    """census commune code of an ISO commune key"""
    return str(int(i.split("-")[1])) + i.split("-")[2] + i.split("-")[3]


def young_shares(xl, isos):
    """per commune under-20 shares of villa + apartment (y_av) and Moroccan house (y_ch) dwellings from the census urban table;
    Tanger-Assilah (ISO field 511, codes 1511...): only codes and urban dwellings are read, its communes take the pooled share of all
    other communes of the national frame"""
    CR = {crow(i): i for i in isos}
    TCR = {c for c, i in CR.items() if i.split("-")[2] == "511"}
    assert all(c.startswith("1511") for c in TCR) and not any(c.startswith("1511") for c in set(CR) - TCR)
    p1 = pd.read_excel(xl, sheet_name=0, header=None, skiprows=5, usecols=[0, 2], dtype=str)
    p1[0] = p1[0].astype(str).str.strip()

    def num(s):
        return pd.to_numeric(s.astype(str).str.strip().replace({"_": "0", "-": "0", "": "0"}), errors="coerce").fillna(0.0)
    p1["dw"] = num(p1[2])
    keep = p1[0].isin(set(CR) - TCR)
    assert not p1.loc[keep, 0].str.startswith("1511").any()
    tang_urban = sorted(c for c in TCR if c in set(p1[0]) and float(p1.loc[p1[0] == c, "dw"].iloc[0]) > 0)
    skip = [k + 5 for k in p1.index[~keep]] + list(range(5))
    COLS = [0, 2, 7, 8, 9, 10] + list(range(19, 31))
    C = pd.read_excel(xl, sheet_name=0, header=None, skiprows=skip, usecols=COLS, dtype=str)
    C[0] = C[0].astype(str).str.strip()
    assert len(C) == int(keep.sum()) and not C[0].str.startswith("1511").any() and C[0].isin(set(CR) - TCR).all()
    assert C[0].is_unique
    for j in COLS[1:]:
        C[j] = num(C[j])

    def yshare(j):
        a = C[[j, j + 1, j + 2]].values; s = a.sum(1)
        return np.where(s > 0, a[:, 0] / np.where(s > 0, s, 1), np.nan)

    def pool(ja, jb, wa, wb):
        ya, yb = yshare(ja), yshare(jb); xa = np.where(np.isfinite(ya), C[wa].values, 0.0); xb = np.where(np.isfinite(yb), C[wb].values, 0.0)
        s = xa + xb
        return np.where(s > 0, (xa * np.nan_to_num(ya) + xb * np.nan_to_num(yb)) / np.where(s > 0, s, 1), np.nan), ya, yb, xa, xb
    yav, yv, ya, xv, xa = pool(19, 22, 7, 8)
    ych, ytr, ymo, xtr, xmo = pool(25, 28, 9, 10)
    urb = C[2].values > 0
    Y = pd.DataFrame({"crow": C[0].values, "iso": C[0].map(CR).values, "urban_dw": C[2].values,
                      "y_av": np.where(urb, np.nan_to_num(yav), 0.0), "y_ch": np.where(urb, np.nan_to_num(ych), 0.0),
                      "y_villa": np.where(urb, np.nan_to_num(yv), 0.0), "y_apt": np.where(urb, np.nan_to_num(ya), 0.0),
                      "av_no_ages": urb & ~np.isfinite(yav), "ch_no_ages": urb & ~np.isfinite(ych), "source": "own census row"})

    def nat(y, xa_, xb_):
        wgt = C[2].values * (xa_ + xb_) / 100.0; m = urb & np.isfinite(y)
        return float((wgt[m] * y[m]).sum() / wgt[m].sum())
    NAV, NCH = nat(yav, xv, xa), nat(ych, xtr, xmo)
    NV = nat(yv, xv, 0 * xv); NA = nat(ya, 0 * xa, xa)
    T = pd.DataFrame({"crow": tang_urban, "iso": [CR[c] for c in tang_urban], "urban_dw": np.nan, "y_av": NAV, "y_ch": NCH,
                      "y_villa": NV, "y_apt": NA, "av_no_ages": False, "ch_no_ages": False, "source": "Tanger-Assilah: national share"})
    Y = pd.concat([Y, T], ignore_index=True)
    assert Y.crow.is_unique
    return Y


def villa_prob(iso, p3, villa_fit):
    """villa probability pi of an apartment-or-villa building in an urban cell (Section 3.1.5): f (1 - P3) where the commune's census
    villa share is matched by scaling (regime f), (1 - P3) + g P3 where it is matched by raising (regime g), 1 - P3 without a census
    target (regime h); P3 = probability of three or more storeys; f, g from the villa fit table (pandas' default csv parser)"""
    T = pd.read_csv(villa_fit)
    RE, FF, GG = dict(zip(T.iso, T.regime)), dict(zip(T.iso, T.f.astype(float))), dict(zip(T.iso, T.g.astype(float)))
    p3 = np.asarray(p3, float); iso = pd.Series(np.asarray(iso))
    reg = iso.map(RE).fillna("h").values; f = iso.map(FF).fillna(1.0).values.astype(float); g = iso.map(GG).fillna(0.0).values.astype(float)
    pi0 = 1.0 - p3
    return np.where(reg == "f", f * pi0, np.where(reg == "g", pi0 + g * p3, pi0))


def dwelling_mult(iso, smod, st, p3, area, villa_fit, enl=False):
    """dwellings per building by class (ES, house, villa / apartment, makeshift): house max(1, storeys) in urban cells (SMOD >= 21);
    villa / apartment in urban cells: villa with probability pi (1 dwelling), else an apartment block max(1, storeys x area / 80);
    outside urban cells one dwelling per storey. enl (sensitivity): ENL 2012 dwelling sizes in urban cells, apartment blocks
    storeys x area / 85 and houses max(1, storeys x area / 101)"""
    st, p3, area = (np.asarray(x, float) for x in (st, p3, area))
    urb = np.nan_to_num(np.asarray(smod, float), nan=-1.0) >= 21
    pi = villa_prob(iso, p3, villa_fit); k = np.maximum(1.0, st * area / (85.0 if enl else 80.0))
    M = np.ones((len(st), 4)); M[:, 1] = np.where(urb, np.maximum(1.0, st * area / 101.0) if enl else np.maximum(1.0, st), 1.0); M[:, 2] = np.where(urb, pi + (1.0 - pi) * k, np.maximum(1.0, st))
    return M


def dwellings(A, villa_fit, enl=False):
    """dwellings per building of each share row (Section 3.1.5): qPS + qCH dCH + qAV dAV + qMK with the class multipliers of
    dwelling_mult; returns the dwellings and the multipliers"""
    M = dwelling_mult(A.iso.values, A.smod.values, A.storeys.values, A.p_3plus.values, A.area_piece.values, villa_fit, enl=enl)
    return A.qPS.values + A.qCH.values * M[:, 1] + A.qAV.values * M[:, 2] + A.qMK.values, M


def commune_weights(A, CM):
    """weight of each share row: N_c / n_c of its commune (N_c footprints >= 10 m2 of the commune, n_c its sampled GBA polygons);
    returns the row weights and N_c, n_c by commune"""
    Nc = CM.set_index("iso").N_c
    nc = A[A.kind.values == "gba"].drop_duplicates(key).groupby("iso").size(); Ncs = Nc.reindex(nc.index)
    assert Ncs.notna().all() and (Ncs >= nc).all()
    return A.iso.map(Ncs / nc).values.astype(float), Ncs, nc


def region_sums(X, reg, R_):
    """sums of the rows of X by region (rows sorted by region), regions without rows give 0"""
    S = np.zeros((len(R_), X.shape[1]))
    have = [i for i, x in enumerate(R_) if (reg == x).any()]
    if have:
        st = np.array([np.searchsorted(reg, R_[i]) for i in have])
        S[have] = np.add.reduceat(X, st, axis=0)
    return S


def shares(A, CM, villa_fit, rule, Y, n_slots, class4=False, enl=False, intervals=True):
    """A = share rows, CM = commune table, Y = young shares (as read back from young_shares.csv), n_slots = clusters in the draw
    order; class4: also the four census dwelling classes (ES, CH, AV, MK) as shares of buildings and of dwellings. Returns the share
    table, the totals table and the model's own dwellings of the zone communes before the census two counts. enl: ENL 2012 dwelling sizes;
    intervals False: point estimates only (Table 8 cases)."""
    qPS, qCH, qAV, qMK = (A[c].values for c in ("qPS", "qCH", "qAV", "qMK"))
    w, med = A.city_weight.values, A.medina.values.astype(bool)
    r = A.residential_weight.values
    # storey bins (GEM H:1 / H:2 / H:3 / H:4-7 / H:>7) by kind: ES, city-type concrete, self-built concrete, makeshift
    h = A.gba_height_m.values.astype(float)
    K = storeys.kinds(h, A.smod.values, med, rule)
    ch = dict(Hs=K['s']['H5'], Hc=K['c']['H5'], He=K['e']['H5'])
    ch["Hm"] = w[:, None] * ch["Hc"] + (1 - w[:, None]) * ch["Hs"]
    con = qCH + qAV; city, self_ = con * w, con * (1 - w)
    dw, M = dwellings(A, villa_fit, enl=enl); dCH, dAV = M[:, 1], M[:, 2]
    cols, names = [], []

    def add(name, v):
        names.append(name); cols.append(r * v)
    add("D:residential", np.ones(len(A))); add("D:ES", qPS); add("D:concrete", con); add("D:dwellings", dw)
    for nm, v in (("ES", qPS), ("concrete and block", con), ("other", qMK)):
        add(f"material|{nm}", v)
    for nm, v in (("ES", qPS), ("concrete and block", qCH * dCH + qAV * dAV), ("other", qMK)):
        add(f"material_dw|{nm}", v)
    if class4:
        for nm, v in (("ES", qPS), ("CH", qCH), ("AV", qAV), ("MK", qMK)):
            add(f"class4|{nm}", v)
        for nm, v in (("ES", qPS), ("CH", qCH * dCH), ("AV", qAV * dAV), ("MK", qMK)):
            add(f"class4_dw|{nm}", v)
    for nm, v in (("city-type", city), ("self-built", self_)):
        add(f"concrete_kind|{nm}", v)
    Hall = qPS[:, None] * ch["He"] + city[:, None] * ch["Hc"] + self_[:, None] * ch["Hs"] + qMK[:, None] * ch["Hm"]
    Hes, Hcon = qPS[:, None] * ch["He"], city[:, None] * ch["Hc"] + self_[:, None] * ch["Hs"]
    for j, b in enumerate(HB):
        add(f"height_all|{b}", Hall[:, j])
    for j, b in enumerate(HB):
        add(f"height_ES|{b}", Hes[:, j])
    for j, b in enumerate(HB):
        add(f"height_concrete|{b}", Hcon[:, j])
    # code level (adopted rule): young villa / apartment -> CDM; old villa / apartment in a commune with urban census dwellings -> CDL;
    # young Moroccan houses -> CDL; the rest CDN (sensitivity: young houses -> CDM); young = census under-20 share of the commune
    _crow = (A.iso.str.split("-").str[1].astype(int).astype(str) + A.iso.str.split("-").str[2] + A.iso.str.split("-").str[3]).values
    _yav = pd.Series(_crow).map(Y.y_av).fillna(0.0).values.astype(float); _ych = pd.Series(_crow).map(Y.y_ch).fillna(0.0).values.astype(float)
    _H = w[:, None] * ch["Hc"] + (1 - w[:, None]) * ch["Hs"]
    _c3 = lambda y: np.stack([1 - y, np.zeros_like(y), y], 1)   # noqa: E731
    _JCHs = qCH[:, None, None] * _H[:, :, None] * _c3(_ych)[:, None, :]
    _insS = (Y.urban_dw.fillna(0) > 0) | Y.source.astype(str).str.startswith("Tanger")
    _ins = pd.Series(_crow).map(_insS).fillna(False).values.astype(bool); _insf = _ins.astype(float)
    assert not ((_yav > 0) & ~_ins).any() and not ((_ych > 0) & ~_ins).any()
    _JAVQ = qAV[:, None, None] * _H[:, :, None] * np.stack([(1 - _yav) * (1 - _insf), (1 - _yav) * _insf, _yav], 1)[:, None, :]
    _JCHQ = qCH[:, None, None] * _H[:, :, None] * np.stack([1 - _ych, _ych, np.zeros_like(_ych)], 1)[:, None, :]
    Jm = _JAVQ + _JCHQ; Jsn = _JAVQ + _JCHs
    for j, c in enumerate(CD):
        add(f"code_concrete_main|{c}", Jm.sum(1)[:, j])
    for j, c in enumerate(CD):
        add(f"code_concrete_sens|{c}", Jsn.sum(1)[:, j])
    for kn, J in (("house", _JCHQ), ("villa / apartment", _JAVQ)):
        for i, b in enumerate(HB):
            for j, c in enumerate(CD):
                add(f"joint_main|CR/LFINF/{c}/{b} [{kn}]", J[:, i, j])
    for i, b in enumerate(HB):
        add(f"joint_main|ES/LWAL/CDN/{b}", Hes[:, i])
    for i, b in enumerate(HB):
        add(f"joint_main|other/{b}", (qMK[:, None] * ch["Hm"])[:, i])
    Q = np.column_stack(cols); ix = {n: i for i, n in enumerate(names)}
    DEN = {"class4": "D:residential", "class4_dw": "D:dwellings", "material": "D:residential", "material_dw": "D:dwellings", "concrete_kind": "D:concrete", "height_all": "D:residential",
           "height_ES": "D:ES", "height_concrete": "D:concrete", "code_concrete_main": "D:concrete", "code_concrete_sens": "D:concrete",
           "joint_main": "D:residential"}
    num_names = [n for n in names if not n.startswith("D:")]; num_i = np.array([ix[n] for n in num_names])
    den_i = np.array([ix[DEN[n.split("|")[0]]] for n in num_names])
    # weights: N_c / n_c per commune (n_c = sampled GBA polygons)
    wt, Ncs, nc = commune_weights(A, CM)
    # two counts: dwellings of each commune = census dwellings, spread by the model's dwellings
    _T = CM.set_index("iso"); _U = _T.n_rural.fillna(0) + _T.n_urban.fillna(0)
    _D = pd.Series(wt * Q[:, ix['D:dwellings']]).groupby(A.iso.values).sum(); _f = _U.reindex(_D.index) / _D
    assert np.isfinite(_f.values).all() and (_D > 0).all(); _fr = A.iso.map(_f).values.astype(float)
    for _n in names:
        if _n == 'D:dwellings' or _n.startswith(('material_dw|', 'class4_dw|')):
            Q[:, ix[_n]] = Q[:, ix[_n]] * _fr
    # study zone
    _zone = set(CM.iso[CM.zone].astype(str))
    _ZM = A.iso.isin(_zone).values
    wt = np.where(_ZM, wt, 0.0); Q[~_ZM] = 0.0
    _ZC = [c for c in nc.index if c in _zone]
    before = float(_D.reindex(_ZC).sum())
    # ---- estimation by region (ratio estimator), linearised variance and cluster bootstrap ----
    R_ = sorted(set(CM.iso.str[:5]))
    reg = A.iso.str[:5].values; o = np.lexsort((A.iso.values, reg)); Q, wt, reg, iso = Q[o], wt[o], reg[o], A.iso.values[o]
    cu, cst = np.unique(iso, return_index=True)
    cst = np.sort(cst); cend = np.r_[cst[1:], len(iso)]
    Qw = wt[:, None] * Q

    def ratios(Qw_):
        Sr = region_sums(Qw_, reg, R_); Sr = np.vstack([Sr, Qw_.sum(0)])
        with np.errstate(invalid="ignore", divide="ignore"):
            return Sr[:, num_i] / Sr[:, den_i], Sr
    Rhat, Shat = ratios(Qw)
    if not intervals:
        rows = [dict(region=g, dimension=num_names[j].split("|", 1)[0], category=num_names[j].split("|", 1)[1], share=Rhat[gi, j], est_count=Shat[gi, num_i[j]],
                     denominator=Shat[gi, den_i[j]]) for gi, g in enumerate(R_ + ["ALL"]) for j in _order(num_names, DEN, class4)]
        return pd.DataFrame(rows), _totals(Shat, ix, R_, Ncs, _ZC), before
    have = np.array([(reg == x).any() for x in R_] + [True])
    rid = np.searchsorted(np.array(R_), reg)
    U = Q[:, num_i] - Rhat[rid] * Q[:, den_i]
    Ua = Q[:, num_i] - Rhat[-1][None, :] * Q[:, den_i]

    def linvar(Uu):
        s1 = np.add.reduceat(Uu, cst, axis=0); s2 = np.add.reduceat(Uu * Uu, cst, axis=0); n = (cend - cst).astype(float)[:, None]
        s2c = np.where(n > 1, (s2 - s1 * s1 / n) / np.maximum(n - 1, 1), 0.0); N = Ncs.reindex(iso[cst]).values.astype(float)[:, None]
        return N * N * (1 - n / N) * s2c / n
    vr = linvar(U); va = linvar(Ua); creg = reg[cst]
    Vr = np.vstack([vr[creg == x].sum(0) if have[i] else np.full(len(num_i), np.nan) for i, x in enumerate(R_)] + [va.sum(0)])
    with np.errstate(invalid="ignore", divide="ignore"):
        SE = np.sqrt(Vr) / Shat[:, den_i]
    # bootstrap: clusters = sampled GBA polygons (all pieces together) and single Google-only / window rows, drawn with replacement
    # within commune x part strata; one uniform draw per cluster slot of the full draw order (n_slots), so the zone rows get the draws
    # of their own slots
    rng = np.random.default_rng(SEED); BS = np.full((NB, len(R_) + 1, len(num_i)), np.nan)
    _k = A.kind.values[o].astype(str); _src = A.source.values[o].astype(str); _id = A.id.astype(str).values[o]
    _cl = np.where(_k == 'gba', _src + '|' + _id, np.char.add('row', np.arange(len(o)).astype(str)))
    _stc = pd.factorize(pd.Series(iso).astype(str) + '|' + _k)[0]
    _cc, _cu = pd.factorize(pd.Series(_stc).astype(str) + '#' + pd.Series(_cl)); _ncl = len(_cu)
    _cs = np.zeros(_ncl, dtype=np.int64); _cs[_cc] = _stc
    _oc = np.argsort(_cs, kind='stable'); _css = _cs[_oc]; _hst = np.searchsorted(_css, _css, side='left')
    _hsz = np.searchsorted(_css, _css, side='right') - _hst
    slot_of_cluster = np.zeros(_ncl, np.int64); slot_of_cluster[_cc] = A.boot_slot.values[o]
    _sl = slot_of_cluster[_oc]
    assert (np.diff(_sl) > 0).all() and _sl[-1] < n_slots, "bootstrap slots not in draw order"
    rb = [(i, np.searchsorted(reg, x, 'left'), np.searchsorted(reg, x, 'right')) for i, x in enumerate(R_) if have[i]]
    for b in range(NB):
        u = rng.random(n_slots)[_sl]
        _d = _oc[_hst + np.floor(u * _hsz).astype(np.int64)]
        _cnt = np.bincount(_d, minlength=_ncl).astype(float)[_cc]
        _Sr = np.zeros((len(R_), Qw.shape[1]))
        for i, a0, a1 in rb:
            _Sr[i] = _cnt[a0:a1] @ Qw[a0:a1]
        _Sr = np.vstack([_Sr, _Sr.sum(0)])
        with np.errstate(invalid="ignore", divide="ignore"):
            BS[b] = _Sr[:, num_i] / _Sr[:, den_i]
    lo_b, hi_b = np.percentile(BS, 2.5, axis=0), np.percentile(BS, 97.5, axis=0)
    lo_l, hi_l = Rhat - 1.96 * SE, Rhat + 1.96 * SE
    rows = []
    for gi, g in enumerate(R_ + ["ALL"]):
        for j in _order(num_names, DEN, class4):
            n = num_names[j]; d, c = n.split("|", 1)
            rows.append(dict(region=g, dimension=d, category=c, share=Rhat[gi, j], se_lin=SE[gi, j], lo_lin=lo_l[gi, j], hi_lin=hi_l[gi, j],
                             lo_boot=lo_b[gi, j], hi_boot=hi_b[gi, j], est_count=Shat[gi, num_i[j]], denominator=Shat[gi, den_i[j]]))
    return pd.DataFrame(rows), _totals(Shat, ix, R_, Ncs, _ZC), before


def _order(num_names, DEN, class4):
    """output order of the share rows: class rows first (with class4), then the dimensions in DEN order"""
    DIMS = (["class4", "class4_dw"] if class4 else []) + [d for d in DEN if d not in ("class4", "class4_dw")]
    return [j for d in DIMS for j, n in enumerate(num_names) if n.split("|", 1)[0] == d]


def _totals(Shat, ix, R_, Ncs, _ZC):
    return pd.DataFrame({"region": R_ + ["ALL"], "residential_buildings": Shat[:, ix["D:residential"]], "dwellings": Shat[:, ix["D:dwellings"]],
                         "all_footprints": [Ncs[[c for c in _ZC if c[:5] == x]].sum() for x in R_] + [Ncs[_ZC].sum()],
                         "communes": [sum(c[:5] == x for c in _ZC) for x in R_] + [len(_ZC)]})


def run(od, class4=False, case=None):
    os.makedirs(od, exist_ok=True)
    A = pd.read_parquet(data_path("zone_rows")); A["id"] = A.id.astype(str)
    CM = pd.read_parquet(data_path("zone_communes"))
    rule = json.load(open(data_path("storey_params"), encoding="utf-8"))
    spec = CASES[case] if case else {}
    if spec.get("rows"):
        R = pd.read_parquet(data_path("case_rows", case=case)); R["id"] = R.id.astype(str)
        assert len(R) == len(A) and all((R[c].values == A[c].values).all() for c in ("iso", "source", "id")), "case rows not in zone-row order"
        for c in R.columns.drop(["iso", "source", "id"]):
            A[c] = R[c].values
    if spec.get("storey"):
        rule = json.load(open(data_path("case_storey_params"), encoding="utf-8"))[case]
    Y = young_shares(data_path("census_urban"), list(pd.read_csv(data_path("frame_communes"), dtype=str).iso))
    yf = os.path.join(od, "young_shares.csv"); Y.to_csv(yf, index=False, float_format="%.10g")
    Y = pd.read_csv(yf, dtype={"crow": str}).set_index("crow")
    n_slots = int(json.load(open(data_path("zone_meta"), encoding="utf-8"))["boot_slots"])
    T, Tot, before = shares(A, CM, data_path(spec.get("villa", "zone_villa_fit")), rule, Y, n_slots, class4=class4,
                            enl=spec.get("enl", False), intervals=case is None)
    T.to_csv(os.path.join(od, "shares.csv"), index=False, float_format="%.6g")
    Tot.to_csv(os.path.join(od, "totals.csv"), index=False, float_format="%.6g")
    pd.DataFrame({"communes": [int(Tot.communes.iloc[-1])], "model_dwellings_before_census": [before]}).to_csv(
        os.path.join(od, "model_dwellings.csv"), index=False, float_format="%.17g")


def gem_compare(od):
    """our shares (od/shares.csv, od/totals.csv) beside the GEM residential model in the study-zone communes: GEM cells are placed in
    a commune by the cell centre and kept only in the zone communes; GEM taxonomy strings are grouped by a fixed crosswalk (wall group:
    adobe, earth and stone masonry -> ES; concrete frames and walls, confined and block masonry -> concrete and block; rest other;
    storeys from H:, code level from CD*). Descriptive only. Checks: G5 1 km totals vs the public summary; G4 GEM region code vs the
    commune code."""
    import geopandas as gpd
    from scipy.stats import spearmanr
    GEM1, GSUM = data_path("gem_1km"), data_path("gem_summary")
    OUTF = open(os.path.join(od, "gem_compare.txt"), "w", encoding="utf-8")

    def say(t=""):
        print(t, flush=True); OUTF.write(str(t) + "\n")
    G = pd.read_csv(GEM1, usecols=["LONGITUDE", "LATITUDE", "OCCUPANCY", "SETTLEMENT", "TAXONOMY", "ID_1", "NAME_1", "BUILDINGS", "DWELLINGS"])
    say(f"GEM 1 km file {os.path.basename(GEM1)} ({os.path.getsize(GEM1):,} bytes): {len(G):,} rows, "
        f"{G[['LONGITUDE', 'LATITUDE']].drop_duplicates().shape[0]:,} cells, "
        f"occupancy {sorted(G.OCCUPANCY.unique())}, buildings {G.BUILDINGS.sum():,.0f}, dwellings {G.DWELLINGS.sum():,.0f}")
    S = pd.read_csv(GSUM); S = S[S.OCCUPANCY == "RES"]
    a = G.groupby(["TAXONOMY", "SETTLEMENT"])[["BUILDINGS", "DWELLINGS"]].sum(); b = S.groupby(["TAXONOMY", "SETTLEMENT"])[["BUILDINGS", "DWELLINGS"]].sum()
    j = a.join(b, lsuffix="_1km", rsuffix="_sum", how="outer").fillna(0)
    say(f"G5 totals: buildings 1 km {a.BUILDINGS.sum():,.0f} vs summary {b.BUILDINGS.sum():,.0f} (diff {a.BUILDINGS.sum() - b.BUILDINGS.sum():+,.0f}); "
        f"dwellings {a.DWELLINGS.sum():,.0f} vs {b.DWELLINGS.sum():,.0f} (diff {a.DWELLINGS.sum() - b.DWELLINGS.sum():+,.0f}); "
        f"per taxonomy x settlement ({len(j)} rows): max |diff| buildings {np.abs(j.BUILDINGS_1km - j.BUILDINGS_sum).max():,.1f}, "
        f"max relative {(np.abs(j.BUILDINGS_1km - j.BUILDINGS_sum) / j.BUILDINGS_sum.clip(lower=1)).max():.2e}")
    C = G[["LONGITUDE", "LATITUDE"]].drop_duplicates().reset_index(drop=True)
    com = gpd.read_file(data_path("communes"))[["ISO", "geometry"]].to_crs(4326)
    pts = gpd.GeoDataFrame(C, geometry=gpd.points_from_xy(C.LONGITUDE, C.LATITUDE), crs=4326)
    jn = gpd.sjoin(pts, com, predicate="within", how="left"); jn = jn[~jn.index.duplicated(keep="first")]
    C["iso"] = jn.ISO.reindex(C.index).values
    G = G.merge(C, on=["LONGITUDE", "LATITUDE"], how="left")
    Tot = pd.read_csv(os.path.join(od, "totals.csv")); OUR = pd.read_csv(os.path.join(od, "shares.csv"))
    ZC = pd.read_parquet(data_path("zone_communes"), columns=["iso", "zone"]); cov = set(ZC.iso[ZC.zone])
    say(f"study zone: communes kept {len(cov)} (sample communes in the zone)")
    assert len(cov) == int(Tot.set_index("region").loc["ALL", "communes"]), "zone communes != communes of the shares"
    # (p) marker: zone regions of which only part of the communes are in the zone
    allc = pd.Series(com.ISO.unique()).str[:5].value_counts(); zc = pd.Series(sorted(cov)).str[:5].value_counts()
    PART = {r for r in zc.index if zc[r] < allc[r]}
    nb = G.BUILDINGS.sum()
    say(f"cells with no commune (centre outside the commune boundaries): "
        f"{G.iso.isna().groupby(G.LONGITUDE.astype(str) + G.LATITUDE.astype(str)).first().sum():,} cells, "
        f"{G.BUILDINGS[G.iso.isna()].sum():,.0f} buildings ({G.BUILDINGS[G.iso.isna()].sum() / nb:.3%}), by GEM region: "
        + ", ".join(f"{k} {v:,.0f}" for k, v in G[G.iso.isna()].groupby("ID_1").BUILDINGS.sum().items()))
    m = G.iso.notna(); mis = m & (G.ID_1 != G.iso.str[:5])
    say(f"G4 region codes: GEM ID_1 vs commune ISO[:5] on assigned cells: mismatch {G.BUILDINGS[mis].sum():,.0f} buildings "
        f"({G.BUILDINGS[mis].sum() / G.BUILDINGS[m].sum():.3%}); names: " + "; ".join(f"{k} {v}" for k, v in G.groupby("ID_1").NAME_1.first().items()))
    if mis.any():
        say("  mismatches by (GEM ID_1 -> our region): "
            + ", ".join(f"{a}->{b} {v:,.0f}" for (a, b), v in G[mis].groupby(["ID_1", G.iso[mis].str[:5]]).BUILDINGS.sum().items()))
    G["covered"] = G.iso.isin(cov)
    say(f"GEM buildings in our covered communes: {G.BUILDINGS[G.covered].sum():,.0f} of {nb:,.0f} ({G.BUILDINGS[G.covered].sum() / nb:.1%}); "
        f"outside the study zone: {G.BUILDINGS[~G.covered].sum():,.0f}")
    say("  GEM share of each region's buildings inside the covered communes: "
        + ", ".join(f"{k} {v:.1%}" for k, v in (G[G.covered].groupby("ID_1").BUILDINGS.sum() / G.groupby("ID_1").BUILDINGS.sum()).fillna(0).items()))
    G = G[G.covered].copy(); G["region"] = G.iso.str[:5]
    fam = G.TAXONOMY.str.split("/").str[0]
    G["material"] = np.select([fam.str.startswith("MUR+ADO") | fam.str.startswith("E+ETO") | fam.str.startswith("MUR+ST"),
                               fam.str.startswith("CR") | fam.str.startswith("MCF") | fam.str.startswith("MUR+CB") | fam.str.startswith("MUR+CL")],
                              ["ES", "concrete and block"], "other")
    G["height"] = "H:" + G.TAXONOMY.str.extract(r"/H:([^/]+)")[0].fillna("unknown")
    G["code"] = G.TAXONOMY.str.extract(r"(CD[A-Z])")[0].fillna("unknown")
    say("crosswalk families -> group (buildings in covered communes): "
        + "; ".join(f"{f} -> {g} {v:,.0f}" for (f, g), v in G.groupby([fam[G.index], "material"]).BUILDINGS.sum().items()))
    say(f"heights found: {sorted(G.height.unique())}; code levels found: {sorted(G.code.unique())}")

    def gshares(df, by, val="BUILDINGS"):
        t = df.groupby(["region", by])[val].sum().unstack(fill_value=0); t.loc["ALL"] = t.sum(); return t.div(t.sum(1), axis=0)
    cb = G[G.material == "concrete and block"]
    GS = {"material": gshares(G, "material"), "material_dw": gshares(G, "material", "DWELLINGS"), "height_all": gshares(G, "height"),
          "height_ES": gshares(G[G.material == "ES"], "height"), "height_concrete": gshares(cb, "height"),
          "code_concrete_main": gshares(cb, "code"), "code_concrete_sens": gshares(cb, "code")}
    rows = []
    for dim, t in GS.items():
        o = OUR[OUR.dimension == dim]
        cats = sorted(set(t.columns) | set(o.category))
        for g in t.index:
            for c in cats:
                oo = o[(o.region == g) & (o.category == c)]; sh = float(oo.share.iloc[0]) if len(oo) else 0.0
                lo_b, hi_b = (float(oo.lo_boot.iloc[0]), float(oo.hi_boot.iloc[0])) if len(oo) else (0.0, 0.0)
                lo_l, hi_l = (float(oo.lo_lin.iloc[0]), float(oo.hi_lin.iloc[0])) if len(oo) else (0.0, 0.0)
                gv = float(t.loc[g, c]) if c in t.columns else 0.0
                rows.append(dict(region=g, dimension=dim, category=c, ours=sh, ours_lo_boot=lo_b, ours_hi_boot=hi_b, ours_lo_lin=lo_l,
                                 ours_hi_lin=hi_l, gem=gv, diff=sh - gv, gem_in_ci_boot=lo_b <= gv <= hi_b, gem_in_ci_lin=lo_l <= gv <= hi_l))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(od, "gem_compare.csv"), index=False, float_format="%.6g")
    for dim in GS:
        say(f"\n{dim}: ours [95 % bootstrap] vs GEM (share %), difference; * = GEM outside our interval; regions marked (p) partial")
        for g, t in R[R.dimension == dim].groupby("region", sort=True):
            say(f"  {g}{' (p)' if g in PART else ''}: " + " | ".join(
                f"{c} {a * 100:.1f} [{lo * 100:.1f}-{hi * 100:.1f}] vs {b * 100:.1f}{'' if ok else '*'}"
                for c, a, lo, hi, b, ok in zip(t.category, t.ours, t.ours_lo_boot, t.ours_hi_boot, t.gem, t.gem_in_ci_boot)))
        tv = R[R.dimension == dim].groupby("region").apply(lambda t: 0.5 * np.abs(t["diff"]).sum())
        say("  total variation distance: " + ", ".join(f"{k} {v:.3f}" for k, v in tv.items()))
        rr = R[(R.dimension == dim) & (R.region != "ALL")]
        sp = [f"{c} rho {spearmanr(t.ours, t.gem).statistic:.2f}" for c, t in rr.groupby("category") if t.gem.nunique() > 1 and t.ours.nunique() > 1]
        say(f"  Spearman rank correlation across the {rr.region.nunique()} regions: " + ("; ".join(sp) if sp else "n/a"))
    gb = G.groupby("region")[["BUILDINGS", "DWELLINGS"]].sum(); gb.loc["ALL"] = gb.sum()
    Tot = Tot.set_index("region")
    cr = pd.DataFrame({"our_residential_footprints": Tot.residential_buildings, "gem_buildings": gb.BUILDINGS,
                       "ratio_buildings": Tot.residential_buildings / gb.BUILDINGS, "our_dwellings": Tot.dwellings,
                       "gem_dwellings": gb.DWELLINGS, "ratio_dwellings": Tot.dwellings / gb.DWELLINGS})
    cr.to_csv(os.path.join(od, "gem_compare_counts.csv"), float_format="%.6g")
    say("\ncount check (definitions differ: footprints include annexes, GEM reference year 2025), per region:")
    say(cr.to_string(float_format=lambda v: f"{v:,.3f}" if v < 10 else f"{v:,.0f}"))
    OUTF.close()
    # GEM code level by wall family in the concrete-and-block group (kept communes)
    fam = cb.TAXONOMY.str.split("/").str[0]
    grp = pd.Series(np.select([fam.str.startswith("CR"), fam.str.startswith("MCF"), fam.str.startswith("MUR+CB") | fam.str.startswith("MUR+CL")],
                              ["CR", "MCF", "MUR+CB/CL"], "other"), index=cb.index)
    tot = float(cb.BUILDINGS.sum()); by = cb.groupby([grp, cb.code]).BUILDINGS.sum() / tot
    fr = grp.isin(["CR", "MCF"]); frt = float(cb.BUILDINGS[fr].sum())
    N2 = {"masonry": float(cb.BUILDINGS[grp == "MUR+CB/CL"].sum()) / tot, "frames": frt / tot,
          "frames_CDL": float(cb.BUILDINGS[fr & (cb.code == "CDL")].sum()) / tot, "frames_CDM": float(cb.BUILDINGS[fr & (cb.code == "CDM")].sum()) / tot,
          "CDM_of_frames": float(cb.BUILDINGS[fr & (cb.code == "CDM")].sum()) / frt,
          "masonry_CDN": float(cb.BUILDINGS[(grp == "MUR+CB/CL") & (cb.code == "CDN")].sum()) / tot}
    L2 = [f"GEM code level by wall family (study zone): GEM concrete-and-block group, buildings {tot:,.0f} in {cb.iso.nunique()} communes",
          f"  masonry MUR+CB/CL {100 * N2['masonry']:.1f} % of the group (of which CDN {100 * N2['masonry_CDN']:.1f} %); frames CR + MCF "
          f"{100 * N2['frames']:.1f} % = CDL {100 * N2['frames_CDL']:.1f} + CDM {100 * N2['frames_CDM']:.1f}; CDM = {100 * N2['CDM_of_frames']:.1f} % of frames",
          "  family x code (share of the group): " + " | ".join(f"{a} {b} {100 * v:.2f}" for (a, b), v in by.items())]
    print("\n".join(L2), flush=True)
    open(os.path.join(od, "gem_code_by_wall.txt"), "w", encoding="utf-8").write("\n".join(L2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--class4", action="store_true", help="add the four census dwelling classes (buildings and dwellings)")
    ap.add_argument("--case", choices=sorted(CASES), help="one Table 8 sensitivity case (point estimates only)")
    ap.add_argument("--gem", action="store_true", help="then compare the shares with the GEM residential model (Table 7)")
    a = ap.parse_args()
    assert not (a.gem and (a.class4 or a.case)), "--gem goes with the main run (no --class4, no --case)"
    set_data(a.data)
    run(a.out, class4=a.class4, case=a.case)
    if a.gem:
        gem_compare(a.out)
