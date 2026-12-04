"""dwelling_rule_v4.py - dwelling multiplier d_ik of a building of class k (dwellings per building), used in the commune
matching of the model fit:
  ES, MK: 1.
  CH: max(1, E[storeys]) in urban cells (GHS-SMOD >= 21), else 1.
  AV outside urban cells: max(1, E[storeys]) (one dwelling per storey).
  AV in urban cells: villa with probability pi_i (1 dwelling), else apartment building k_i = max(1, E[storeys] x area / 80):
      d = pi + (1 - pi) k;  pi = f_c (1 - P3) (regime f) or (1 - P3) + g_c P3 (regime g) or 1 - P3 (regime h: no census target),
  f_c / g_c from the villa fit table (census villa share matched exactly, height decides which buildings).
patch_train / patch_tail replace the multiplier line of the training code / of the event step; CHECK D asserts that the replaced
line gave the old multiplier first. Side file: source, id, iso, urban, d_CH, d_AV, villa probability (urban cells)."""
import numpy as np, pandas as pd
def mult_old(st, area):
    M = np.ones((len(st), 4)); M[:, 2] = np.maximum(1.0, np.asarray(st, float) * np.asarray(area, float) / 80.0); return M
def load(path):
    T = pd.read_csv(path); return dict(zip(T.iso, T.regime)), dict(zip(T.iso, T.f.astype(float))), dict(zip(T.iso, T.g.astype(float)))
def parts(iso, smod, st, p3, area, path):
    RE, FF, GG = load(path); st, p3, area = (np.asarray(x, float) for x in (st, p3, area)); iso = pd.Series(np.asarray(iso))
    urb = np.nan_to_num(np.asarray(smod, float), nan=-1.0) >= 21
    reg = iso.map(RE).fillna("h").values; f = iso.map(FF).fillna(1.0).values.astype(float); g = iso.map(GG).fillna(0.0).values.astype(float)
    pi0 = 1.0 - p3; pi = np.where(reg == "f", f * pi0, np.where(reg == "g", pi0 + g * p3, pi0)); k = np.maximum(1.0, st * area / 80.0)
    M = np.ones((len(st), 4)); M[:, 1] = np.where(urb, np.maximum(1.0, st), 1.0); M[:, 2] = np.where(urb, pi + (1.0 - pi) * k, np.maximum(1.0, st))
    return M, urb, pi
def build(a, st, p3, path, side=None):
    M, urb, pi = parts(a.iso.values, a.smod.values, st, p3, a.area_m2.values, path)
    if side is not None:
        pd.DataFrame({"source": a.source.values, "id": a.id.astype(str).values, "iso": a.iso.values, "urban": urb, "d_CH": M[:, 1], "d_AV": M[:, 2],
                      "villa_prob": np.where(urb, pi, np.nan)}).to_parquet(side, index=False)
    return M
OLD_TRAIN = "MULT = np.ones((len(A), 4)); MULT[:, 2] = DW"
def patch_train(src, path, side):
    new = (OLD_TRAIN + "; _DR = __import__('dwelling_rule_v4'); assert np.array_equal(_DR.mult_old(stB, A.area_m2.values), MULT), 'CHECK D (bags) failed'; "
           f"MULT = _DR.build(A, stB, p3B, {path!r}, {side!r}); "
           "print(f'CHECK D (bags) passed; dwelling rule: mean d_CH {MULT[:, 1].mean():.3f}, mean d_AV {MULT[:, 2].mean():.3f} (old {DW.mean():.3f})', flush=True)")
    assert src.count(OLD_TRAIN) == 1, "MULT line not found exactly once"; return src.replace(OLD_TRAIN, new)
OLD_TAIL = "MULTE = np.ones((len(EA), 4)); MULTE[:, 2] = np.maximum(1.0, stE * EA.area_m2.values / 80.0)"
def patch_tail(src, path, side):
    new = (OLD_TAIL + "; _DR = __import__('dwelling_rule_v4'); assert np.array_equal(_DR.mult_old(stE, EA.area_m2.values), MULTE), 'CHECK D (event) failed'; "
           f"MULTE = _DR.build(EA, stE, p3E, {path!r}, {side!r}); "
           "say(f'CHECK D (event zone) passed; dwelling rule: mean d_CH {MULTE[:, 1].mean():.3f}, mean d_AV {MULTE[:, 2].mean():.3f}')")
    assert src.count(OLD_TAIL) == 1, "MULTE line not found exactly once"; return src.replace(OLD_TAIL, new)
