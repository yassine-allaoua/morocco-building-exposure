"""Apartment floor-area cap (paper 3.6): at least one home per 150 m2 of apartment floor."""
import numpy as np


def _largest_remainder(x, total, order):
    f = np.floor(x + 1e-12).astype(int); r = int(total - f.sum()); assert 0 <= r <= len(x), r
    if r:
        f[np.lexsort((order, -(x - f)))[:r]] += 1
    return f


def apartment_cap(types, homes, storeys, shops, area_m2, smax=150.0):
    """Per commune, apartment buildings with homes only; the commune's apartment homes stay the same.
    floor F_i = area_m2 x (round(storeys) - shop floors) (a shop ground floor holds no homes); lowest allowed homes
    lo_i = max(3, ceil(F_i / smax)); buildings below lo_i are raised to lo_i, the homes needed come from the other apartment buildings
    in proportion to their homes, none pushed below its own lo_i (iterated); whole numbers by largest remainder, ties by row order.
    Where the census flats are too few for smax m2 each, the commune limit is the smallest the census allows (0.1 m2 steps, flagged).
    Returns (new homes per building, info dict)."""
    U = np.asarray(homes).astype(int); Un = U.copy()
    idx = np.flatnonzero((np.asarray(types) == "apt") & (U > 0))
    D = int(U[idx].sum()); info = dict(apt_buildings=len(idx), apt_homes=D, limit_m2=smax, flagged=False, raised=0, moved=0)
    if len(idx):
        fl = np.asarray(area_m2, float)[idx] * (np.round(np.asarray(storeys, float)[idx]) - np.nan_to_num(np.asarray(shops, float)[idx], nan=0.0))
        assert (fl > 0).all()
        need = lambda x: np.maximum(3, np.ceil(fl / x - 1e-9)).astype(int)
        x = smax
        if need(smax).sum() > D:
            a, b = smax, smax
            while need(b).sum() > D:
                b *= 2
            while b - a > 0.1:
                m = (a + b) / 2; a, b = (m, b) if need(m).sum() > D else (a, m)
            x = round(b + 0.05, 1)
        lo = need(x); assert lo.sum() <= D
        raised = U[idx] < lo; fixed = raised.copy()
        for _ in range(10000):
            Rm = D - lo[fixed].sum(); w = U[idx][~fixed].astype(float)
            e = np.where(fixed, lo, 0.0).astype(float); e[~fixed] = Rm * w / w.sum()
            low = (~fixed) & (e < lo - 1e-12)
            if not low.any():
                break
            fixed |= low
        hn = _largest_remainder(e, D, np.arange(len(idx)))
        for _ in range(100000):
            under = np.flatnonzero(hn < lo)
            if not len(under):
                break
            i = under[0]; spare = np.flatnonzero(hn > lo); j = spare[np.argmax(hn[spare] - lo[spare])]; hn[i] += 1; hn[j] -= 1
        assert hn.sum() == D and (hn >= lo).all()
        Un[idx] = hn
        info.update(limit_m2=x, flagged=x > smax, raised=int(raised.sum()), held=int((fixed & ~raised).sum()), moved=int(np.abs(hn - U[idx]).sum() // 2))
    ch = Un != U
    assert int(Un.sum()) == int(U.sum()) and int(Un[idx].sum()) == D and not ch[np.setdiff1d(np.arange(len(U)), idx)].any() \
        and int((Un > 0).sum()) == int((U > 0).sum())
    return Un, info


def apartment_min_size(types, homes, storeys, shops, area_m2, smax=150.0, smin=50.0):
    """at most one home per smin m2 of apartment floor (the settled minimum flat size), applied the way
    apartment_cap applies the 150 m2 limit; runs on the apartment_cap output. Per commune, apartment buildings with homes only; the
    commune's apartment homes stay the same. Floor F_i as apartment_cap; most homes allowed hi_i = max(3, floor(F_i / smin)); buildings
    above hi_i are lowered to hi_i, the homes freed go to the other apartment buildings in proportion to their homes, none pushed above
    its own hi_i (iterated); whole numbers by largest remainder, ties by row order. Where the apartment floor is too small for smin m2
    each, the commune limit is the largest the floor allows (0.1 m2 steps, rounded down, flagged). No building ends below the cap's
    lowest allowed homes max(3, ceil(F_i / smax)) unless it was already below it in the input (asserted). Returns the input array
    itself (exact no-op) when no building is above hi_i at smin; else (new homes per building, info dict)."""
    U = np.asarray(homes).astype(int)
    idx = np.flatnonzero((np.asarray(types) == "apt") & (U > 0))
    D = int(U[idx].sum()); info = dict(apt_buildings=int(len(idx)), apt_homes=D, limit_m2=float(smin), flagged=False, lowered=0, held=0, moved=0)
    if not len(idx):
        return homes, info
    fl = np.asarray(area_m2, float)[idx] * (np.round(np.asarray(storeys, float)[idx]) - np.nan_to_num(np.asarray(shops, float)[idx], nan=0.0))
    assert (fl > 0).all()
    most = lambda x: np.maximum(3, np.floor(fl / x + 1e-9)).astype(int)
    if not (U[idx] > most(smin)).any():
        return homes, info
    x = smin
    if most(smin).sum() < D:
        lo_x, hi_x = smin / 2.0, smin
        while most(lo_x).sum() < D:
            lo_x /= 2.0
            assert lo_x > 1e-6, "apartment floor cannot take the flats at any size"
        while hi_x - lo_x > 0.1:
            m = (lo_x + hi_x) / 2; lo_x, hi_x = (m, hi_x) if most(m).sum() >= D else (lo_x, m)
        x = float(np.floor(lo_x * 10 + 1e-9) / 10)
        assert x >= 0.1 and most(x).sum() >= D, (x, int(most(x).sum()), D)
    hi = most(x); u0 = U[idx]
    lowered = u0 > hi; fixed = lowered.copy()
    for _ in range(10000):
        Rm = D - hi[fixed].sum(); w = u0[~fixed].astype(float)
        e = np.where(fixed, hi, 0.0).astype(float); e[~fixed] = Rm * w / w.sum()
        high = (~fixed) & (e > hi + 1e-12)
        if not high.any():
            break
        fixed |= high
    else:
        raise AssertionError("apartment_min_size did not converge")
    hn = _largest_remainder(e, D, np.arange(len(idx)))
    for _ in range(100000):
        over = np.flatnonzero(hn > hi)
        if not len(over):
            break
        i = over[0]; spare = np.flatnonzero(hn < hi); j = spare[np.argmax(hi[spare] - hn[spare])]; hn[i] -= 1; hn[j] += 1
    lo = np.maximum(3, np.ceil(fl / smax - 1e-9)).astype(int)
    assert hn.sum() == D and (hn <= hi).all() and (hn >= np.minimum(lo, u0)).all() and (hn > 0).all()
    Un = U.copy(); Un[idx] = hn
    ch = Un != U
    assert int(Un.sum()) == int(U.sum()) and not ch[np.setdiff1d(np.arange(len(U)), idx)].any() and int((Un > 0).sum()) == int((U > 0).sum())
    info.update(limit_m2=x, flagged=bool(x < smin), lowered=int(lowered.sum()), held=int((fixed & ~lowered).sum()), moved=int(np.abs(hn - u0).sum() // 2),
                min_m2_per_home=float((fl / hn).min()), m2_per_home=float(fl.sum() / D))
    return Un, info


def apartment_min_hard(types, homes, storeys, shops, area_m2, houses, smin=50.0):
    """hard minimum of smin m2 of apartment floor per flat. Runs on the
    apartment_min_size output. Per commune: most homes of an apartment building hi_i = max(3, floor(F_i / smin)), F_i as apartment_cap.
    Where the apartment buildings with homes can hold their flats (sum hi >= flats) nothing changes (the input array itself is
    returned). Else every such building is set to hi_i; the flats left over go to the concrete houses (type CH) of the commune with
    room, room = max(houses x round(storeys) - shop floors, 0) - homes, in proportion to the room, whole numbers by largest
    remainder, ties by row order, none above its room; what the houses cannot take is not placed and is returned per apartment
    building, in proportion to the homes each gave up. Returns (homes per building, homes not placed per building, info dict)."""
    U = np.asarray(homes).astype(int); T = np.asarray(types); n = len(U); off = np.zeros(n, int)
    st = np.round(np.asarray(storeys, float)); sh = np.nan_to_num(np.asarray(shops, float), nan=0.0); kh = np.asarray(houses, float)
    idx = np.flatnonzero((T == "apt") & (U > 0)); D = int(U[idx].sum())
    info = dict(apt_buildings=int(len(idx)), apt_homes=D, limit_m2=float(smin), applied=False, excess=0, to_houses=0, not_placed=0, house_room=0,
                blocks_under_3_flats_room=0)
    if not len(idx):
        return homes, off, info
    fl = np.asarray(area_m2, float)[idx] * (st[idx] - sh[idx])
    assert (fl > 0).all()
    hi = np.maximum(3, np.floor(fl / smin + 1e-9)).astype(int)
    info["blocks_under_3_flats_room"] = int((fl < 3 * smin - 1e-9).sum())
    if hi.sum() >= D:
        assert (U[idx] <= hi).all(), "apartment_min_size left a block above its 50 m2 maximum"
        return homes, off, info
    E = D - int(hi.sum())
    ich = np.flatnonzero(T == "CH"); cap = np.maximum(kh[ich] * st[ich] - sh[ich], 0).astype(int)
    assert (U[ich] <= cap).all(), "a concrete house holds more homes than houses x storeys - shop floors"
    room = cap - U[ich]; RT = int(room.sum()); H = min(E, RT); add = np.zeros(len(ich), int)
    if H > 0:
        add = _largest_remainder(H * room.astype(float) / RT, H, np.arange(len(ich)))
        assert add.sum() == H and (add <= room).all() and (add >= 0).all()
    Rn = E - H; gave = np.maximum(U[idx] - hi, 0)
    if Rn > 0:
        off[idx] = _largest_remainder(Rn * gave.astype(float) / gave.sum(), Rn, np.arange(len(idx)))
        assert (off[idx] <= gave).all()
    Un = U.copy(); Un[idx] = hi; Un[ich] = U[ich] + add
    ch = Un != U
    assert int(Un.sum()) == int(U.sum()) - Rn and int(off.sum()) == Rn and not ch[np.setdiff1d(np.arange(n), np.concatenate([idx, ich]))].any() \
        and (Un[ich] >= U[ich]).all() and (Un[ich] <= cap).all() and (Un[idx] > 0).all()
    info.update(applied=True, excess=int(E), to_houses=int(H), not_placed=int(Rn), house_room=RT, houses_given_homes=int((add > 0).sum()),
                houses_newly_occupied=int(((add > 0) & (U[ich] == 0)).sum()), blocks_lowered=int((U[idx] > hi).sum()), blocks_raised=int((U[idx] < hi).sum()),
                min_m2_per_home=float((fl / hi).min()), m2_per_home=float(fl.sum() / hi.sum()))
    return Un, off, info
