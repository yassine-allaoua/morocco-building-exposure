"""storey_rule_v2.py - the storey rule as one function, per building and kind (s = self-built, c = city-type, e = earthen /
stone): expected storeys E, P(3 storeys or more) P3, P(1 storey) P1 and the five GEM height bins H5, from the GBA height, the GHS-SMOD
class and the medina flag. Parameters R (storey_params): P1 (rural self-built fallback P(H1)), HS1 / HC1 (SMOD >= 21 fallbacks, 4-bin
1 / 2 / 3 / 4+), PC2 (city-type outside the medina, 3 <= GBA < 5 m: P(H1), rest H2), BR / BS (3 <= GBA < 4.5 m, rural / SMOD >= 21
4-bin mixes), B3S / B3R (band H3, 7.5 < GBA <= 10.5 m: 6-bin mixes), H8E (storeys counted for GBA > 22 m), MEDH2 (medina,
4.5 < GBA <= 7.5 m: H2 / H3). 4+ = GEM H:4-7, counted as 4 storeys; GBA bands keep their own storeys (5, 8)."""
import numpy as np
from scipy.special import expit
EV = np.array([1.0, 2.0, 3.0, 4.0])
ADOPTED57 = {"P1": 0.825, "HS1": [0.572816, 0.291262, 0.097087, 0.038835], "HC1": [0.572816, 0.291262, 0.097087, 0.038835], "PC2": 0.366242}
RULE462 = {"P1": 0.825, "HS1": [0.0, 0.5, 0.5, 0.0], "HC1": [0.0, 0.0, 0.5, 0.5], "HC2": [0.0, 0.0, 0.5, 0.5], "SUB_ALL": True}
def hclass(h): return np.select([h <= 4.5, h <= 7.5, h <= 10.5, h <= 13.5, h <= 22], [1, 2, 3, 4, 5], 8).astype(float)
def load(path, variant):
    import json
    return dict(ADOPTED57) if variant == "adopted57" else json.load(open(path))[variant]
def _t(v, n): return np.tile(np.asarray(v, float), (n, 1))
def _cal(R, h, sub):
    """option 2 storey mixes (n, 4) on GBA height h"""
    a, b = R["CALR"]; pr = expit(a + b * h); rur = np.c_[pr, 1 - pr, 0 * h, 0 * h]
    t1, t2, t3, s = R["CALS"]; c = expit(np.c_[t1 - s * h, t2 - s * h, t3 - s * h]); su = np.c_[c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 1], 1 - c[:, 2]]
    return np.where(sub[:, None], su, rur)
def _cap2(H): o = H.copy(); o[:, 2:] = 0.0; return o / o.sum(1, keepdims=True)
def kinds(h, smod, med, R):
    """per kind: E (expected storeys), P3, P1, H5 (n, 5 GEM bins H:1, H:2, H:3, H:4-7, H:>7)"""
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
    if "B3S" in R:   # band H3 (7.5 < GBA <= 10.5 m) -> OSM 6-bin mix 1 / 2 / 3 / 4 / 5-7 / 8+ (5-7 counted 5, 8+ counted 8)
        m3 = ok3 & (k == 3); M6 = np.where(sub[:, None], _t(R["B3S"], n), _t(R["B3R"], n)); E6 = np.array([1.0, 2, 3, 4, 5, 8])
        for nm, where_ in (("s", m3), ("c", m3 & ~med), ("e", m3)):
            X = M6 if nm != "e" else np.c_[M6[:, :2] / M6[:, :2].sum(1, keepdims=True), np.zeros((n, 4))]
            H5 = np.c_[X[:, 0], X[:, 1], X[:, 2], X[:, 3] + X[:, 4], X[:, 5]]; o = out[nm]
            o["E"] = np.where(where_, X @ E6, o["E"]); o["P3"] = np.where(where_, X[:, 2:].sum(1), o["P3"])
            o["P1"] = np.where(where_, X[:, 0], o["P1"]); o["H5"] = np.where(where_[:, None], H5, o["H5"])
    if "H8E" in R:   # band H8 (GBA > 22 m) counted H8E storeys (GEM bin H:4-7 when H8E <= 7); ES capped at 2 is unaffected
        m8 = ok3 & (k == 8); b8 = np.zeros(5); b8[3 if R["H8E"] <= 7 else 4] = 1.0
        for nm in ("s", "c"):
            o = out[nm]; o["E"] = np.where(m8, float(R["H8E"]), o["E"]); o["H5"] = np.where(m8[:, None], b8[None, :], o["H5"])
    if "MEDH2" in R:   # medina, 4.5 < GBA <= 7.5 m, self-built and city-type -> H2 / H3 = MEDH2; ES unchanged
        mm = med & ok3 & (k == 2); p2, p3 = R["MEDH2"]; b = np.array([0.0, p2, p3, 0.0, 0.0])
        for nm in ("s", "c"):
            o = out[nm]; o["E"] = np.where(mm, 2 * p2 + 3 * p3, o["E"]); o["P3"] = np.where(mm, p3, o["P3"])
            o["P1"] = np.where(mm, 0.0, o["P1"]); o["H5"] = np.where(mm[:, None], b[None, :], o["H5"])
    return out
