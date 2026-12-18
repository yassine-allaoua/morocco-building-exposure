"""age_code.py - building ages (young / older) and code levels of one commune's placed dwellings (paper Sections 3.2.4, 5.5).

Inputs: the placement of the commune (placement.py: placement_<iso>.parquet, _pieces.parquet, _summary.json); the outline frame (points);
the RGPH 2024 urban housing row of the commune (young shares of villas, apartments and traditional houses); the young-house share of the
commune (shares step); the medina layer; the land layers GHS-BUILT-S (1975-2020) and WSF evolution.
Young = built from about 2004. Villas: the census young share of villa homes, whole land cells newest first. Apartment buildings and
houses: buildings on new land first (WSF first year >= 2005), then the same rate inside every older cell, a fixed number inside a cell.
Medina houses take the census traditional-house young share, the rest of the commune's young houses go outside the medina.
Code level (adopted rule): young villa / apartment buildings CDM; older villa / apartment buildings in towns (commune with an urban
census row) and young houses CDL; the rest CDN; an apartment building on exactly 4 storeys with one flat per floor (small project) is
CDL when young, else CDN. Sensitivity column: young houses and young small projects CDM. Rural communes (no urban census row) get no age
group. Writes age_<iso>.parquet: one row per outline of the commune."""
import os, sys, warnings
os.environ['NUMEXPR_MAX_THREADS'] = '1'
warnings.filterwarnings('ignore')
import json
import numpy as np, pandas as pd
import rasterio
from pyproj import Transformer
pd.set_option('compute.use_numexpr', False)
pd.set_option('compute.use_bottleneck', False)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storeys as SH
from common import set_data, data_path, HASH_MUL

EPOCHS = [1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020]
GHS_TILES = [f'R{r}_C{c}' for r in (5, 6, 7) for c in (17, 18)]   # GHS-BUILT-S 100 m tiles covering Morocco
NOAGE = 'no age group (rural)'
COLUMNS = dict(piece='joined_piece', code_level_sens='code_level_sensitivity')


def land_layers(lon, lat):
    """per outline point: GHS-BUILT-S built share by epoch (first built epoch, share built by 2005 and by 1975 of 2020, 1975 surface) and
    the WSF evolution first year (1985-2015, else 2016); 100 m cells (Mollweide) with the cell mean WSF year and the cell rank
    (oldest land first)"""
    n = len(lon)
    x, y = Transformer.from_crs('EPSG:4326', 'ESRI:54009', always_xy=True).transform(lon, lat)
    x = np.asarray(x); y = np.asarray(y)
    S = np.full((n, len(EPOCHS)), np.nan); hit = np.zeros(n, bool)

    def tif(e, t):
        nm = f'GHS_BUILT_S_E{e}_GLOBE_R2023A_54009_100_V1_0_{t}'
        return data_path('ghs_built_s_2020' if e == 2020 else 'ghs_built_s', name=nm)
    for t in GHS_TILES:
        with rasterio.open(tif(2020, t)) as r0:
            ref = (r0.crs.to_string(), tuple(r0.transform), r0.width, r0.height, r0.nodata, r0.dtypes[0]); b = r0.bounds
        m = (x >= b.left) & (x < b.right) & (y > b.bottom) & (y <= b.top)
        if not m.any():
            continue
        hit |= m; ii = np.floor((ref[1][5] - y[m]) / 100.0).astype(int); jj = np.floor((x[m] - ref[1][2]) / 100.0).astype(int)
        for k, e in enumerate(EPOCHS):
            with rasterio.open(tif(e, t)) as rr:
                got = (rr.crs.to_string(), tuple(rr.transform), rr.width, rr.height, rr.nodata, rr.dtypes[0]); assert got == ref, (e, t)
                a = rr.read(1, window=rasterio.windows.Window(int(jj.min()), int(ii.min()), int(jj.max() - jj.min() + 1), int(ii.max() - ii.min() + 1)))
            v = a[ii - ii.min(), jj - jj.min()].astype(float); v[v == ref[4]] = np.nan; S[m, k] = v; del a
    assert hit.all(), 'outlines outside the GHS tiles'
    cell = np.floor(y / 100.0).astype(np.int64) * 1_000_000 + np.floor(x / 100.0).astype(np.int64)
    ix = {e: k for k, e in enumerate(EPOCHS)}; s20 = S[:, ix[2020]]; fin = np.isfinite(S).all(1); ok = fin & (s20 > 0)
    first = np.where(fin & (S > 0).any(1), np.array(EPOCHS)[np.argmax(S > 0, axis=1)], 2025)
    old05 = np.where(ok, np.clip(S[:, ix[2005]] / np.where(ok, s20, 1), 0, 1), 0.0)
    s75 = np.where(ok, np.clip(S[:, ix[1975]] / np.where(ok, s20, 1), 0, 1), 0.0); S75 = np.nan_to_num(S[:, ix[1975]], nan=0.0)
    wsf = np.full(n, np.nan)
    tl = (np.floor(lon / 2) * 2).astype(int), (np.floor(lat / 2) * 2).astype(int)
    for (tx, ty) in sorted(set(zip(*tl))):
        m = (tl[0] == tx) & (tl[1] == ty); fn = data_path('wsf_evolution', tx=tx, ty=ty); assert os.path.exists(fn), ('WSF tile', fn)
        with rasterio.open(fn) as w:
            rr_, cc_ = rasterio.transform.rowcol(w.transform, lon[m], lat[m]); rr_, cc_ = np.asarray(rr_), np.asarray(cc_)
            assert rr_.min() >= 0 and cc_.min() >= 0 and rr_.max() < w.height and cc_.max() < w.width, 'WSF tile bounds'
            r0_, c0_ = rr_.min(), cc_.min(); a = w.read(1, window=rasterio.windows.Window(c0_, r0_, cc_.max() - c0_ + 1, rr_.max() - r0_ + 1))
            wsf[m] = a[rr_ - r0_, cc_ - c0_].astype(float); del a
    assert np.isfinite(wsf).all()
    wy = np.where((wsf >= 1985) & (wsf <= 2015), wsf, 2016.0)
    wsfm = pd.Series(wy).groupby(cell).transform('mean').values
    CO = pd.DataFrame({'cell': cell, 'first': first, 'old05': old05, 'wsfm': wsfm, 's75': s75, 'S75': S75}).drop_duplicates('cell')
    CO = CO.sort_values(['first', 'old05', 'wsfm', 's75', 'S75'], ascending=[True, False, True, False, False], kind='mergesort')
    CO['ck'] = CO.groupby(['first', 'old05', 'wsfm', 's75', 'S75'], sort=False).ngroup()
    crank = pd.Series(CO.ck.values, index=CO.cell.values).loc[cell].values
    return dict(first=first, old05=old05, s75=s75, S75=S75, wy=wy, new_land=wy >= 2005, cell=cell, wsfm=wsfm, crank=crank)


def census_row(iso):
    """the commune's RGPH 2024 urban housing row (columns 0, 2, 19-27: code, urban dwellings, ages of villas, apartments, traditional houses)"""
    p = iso.split('-'); crow = str(int(p[1])) + p[2] + p[3]
    C = pd.read_excel(data_path('census_urban'), sheet_name=0, header=None, skiprows=5, dtype={0: str}, usecols=[0, 2, 19, 20, 21, 22, 23, 24, 25, 26, 27])
    c = C[C[0] == crow]
    assert len(c) == 1, 'census row'
    return crow, c.iloc[0]


def ages(iso, pdir):
    """ages and code levels of one commune; returns the per-outline table"""
    R = pd.read_parquet(os.path.join(pdir, f'placement_{iso}.parquet'), columns=['iso', 'source', 'id', 'type', 'homes', 'storeys', 'height_m', 'shop_floor', 'flag_list'])
    assert (R.iso == iso).all(); R['id'] = R.id.astype(str); R['source'] = R.source.astype(str)
    PCS = pd.read_parquet(os.path.join(pdir, f'placement_{iso}_pieces.parquet'), columns=['source', 'id'])
    SM = json.load(open(os.path.join(pdir, f'placement_{iso}_summary.json'), encoding='utf-8'))
    G = pd.read_parquet(data_path('frame'), columns=['source', 'id', 'iso', 'lon', 'lat'], filters=[('iso', '==', iso)])
    G['id'] = G.id.astype(str); G['source'] = G.source.astype(str)
    E = G.merge(R.drop(columns='iso'), on=['source', 'id'], how='left', validate='1:1', indicator=True)
    inplan = (E._merge == 'both').values; assert int(inplan.sum()) == len(R), 'frame join'
    piece = (E.source + '|' + E.id).isin(set(PCS.source.astype(str) + '|' + PCS.id.astype(str))).values
    E['type'] = E['type'].where(inplan, 'NR_removed')
    n = len(E); T_ = E['type'].astype(str).values; U = E.homes.fillna(0).astype(int).values
    ST = np.round(E.storeys.astype(float).values); HM = E.height_m.astype(float).values
    CEN = {'villa': int(SM['census_villa_homes']), 'apt': int(SM['census_apartment_homes']) - int(SM['census_flats_moved_to_houses'])}
    # census house homes moved to the apartment count by the shop-step transfer count as flats
    XZ_ = int((SM.get('zone_shop_step_houses_to_apartments') or {}).get('X', 0))
    assert XZ_ >= 0
    CEN['apt'] += XZ_
    # the flats over the 50 m2 room left the apartment blocks (house room, or not placed):
    # first the house homes that the transfer had sent to the blocks (XZ_), then census flats; homes now in houses are aged as house homes
    H50_ = SM.get('zone_apartment_min_50m2_hard') or {}
    E50_ = int(H50_.get('excess', 0)) if H50_.get('applied') else 0
    assert 0 <= E50_ <= CEN['apt']
    CEN['apt'] -= E50_
    XZ_ = max(XZ_ - E50_, 0)
    for k in ('villa', 'apt'):
        assert int(U[(T_ == k) & ~piece].sum()) == CEN[k] and int(U[(T_ == k) & piece].sum()) == 0, ('census homes by type', k)
    AV = np.isin(T_, ['villa', 'apt']) & (U > 0) & ~piece
    LON, LAT = E.lon.values.astype(float), E.lat.values.astype(float)
    with np.errstate(over='ignore'):
        KB = SH.hilbert_index(LON, LAT).astype(np.uint64) * HASH_MUL
    # census: young shares
    crow, c = census_row(iso)

    def young(j):
        a = np.array([0.0 if str(c[q]).strip() in ('_', '-', '') else float(c[q]) for q in (j, j + 1, j + 2)]); return (a[0] / a.sum()) if a.sum() > 0 else np.nan
    YS = {'villa': young(19), 'apt': young(22)}
    Y = {k: (int(round(YS[k] * CEN[k])) if np.isfinite(YS[k]) else 0) for k in YS}
    NOSPLIT = [k for k in YS if not np.isfinite(YS[k]) and CEN[k] > 0]
    YC = pd.read_csv(data_path('house_young_shares'), dtype={'crow': str}, usecols=['crow', 'iso', 'urban_dw', 'y_ch', 'source']).set_index('crow')
    assert crow in YC.index and YC.loc[crow, 'iso'] == iso and YC.loc[crow, 'source'] == 'own census row', 'young-house share row'
    UDW = float(YC.loc[crow, 'urban_dw']); _c2 = str(c[2]).strip()
    assert abs(UDW - (0.0 if _c2 in ('_', '-', '', 'nan') else float(_c2))) < 1e-9, 'urban dwellings'
    INS = UDW > 0; YCH = float(YC.loc[crow, 'y_ch']) if INS else 0.0; assert 0.0 <= YCH <= 1.0 and (INS or YCH == 0.0)
    if XZ_ > 0:  # the moved homes keep the census house young share
        assert INS and np.isfinite(YS['apt']), ('zone: moved house homes need an urban census row with a flat age split', INS, YS['apt'])
        Y['apt'] = int(round(YS['apt'] * (CEN['apt'] - XZ_))) + int(round(YCH * XZ_))
    TY = young(25); MED = SH.medina(LON, LAT, data_path('medina'))
    # land
    LD = land_layers(LON, LAT)
    first, old05, s75, S75, wy, NEWL, cell, wsfm, crank = (LD[k] for k in ('first', 'old05', 's75', 'S75', 'wy', 'new_land', 'cell', 'wsfm', 'crank'))

    def take_last(i, Yk):
        u = U[i]; cs = np.cumsum(u); mid = cs - u / 2.0; return i[mid >= cs[-1] - Yk]

    def take_first(i, Yk):
        u = U[i]; cs = np.cumsum(u); mid = cs - u / 2.0; return i[mid < Yk]

    def m1(k, key):   # villas: whole land cells, newest last-taken
        i = np.flatnonzero(AV & (T_ == k)); g = np.zeros(n, np.int8)
        if len(i) and Y[k] > 0:
            o = np.lexsort((key[i], wy[i], -S75[i], -s75[i], wsfm[i], -old05[i], first[i])); g[take_last(i[o], Y[k])] = 1
        return g

    def m2(k, key):   # apartment buildings: new land first, then the tallest of every older cell at one rate
        i = np.flatnonzero(AV & (T_ == k)); g = np.zeros(n, np.int8)
        if not len(i) or Y[k] <= 0:
            return g
        nl = i[NEWL[i]]; yn = np.zeros(0, int)
        if len(nl):
            o = np.lexsort((key[nl], -crank[nl], -wy[nl])); yn = take_first(nl[o], Y[k]); g[yn] = 1
        Rb = max(Y[k] - int(U[yn].sum()), 0); ol = i[~NEWL[i]]
        if Rb > 0 and len(ol):
            hm = np.where(np.isfinite(HM[ol]), HM[ol], -1.0)
            d = pd.DataFrame({'i': ol, 'cell': cell[ol], 'st': ST[ol], 'hm': hm, 'u': U[ol], 'kb': key[ol], 'cr': crank[ol]})
            d = d.sort_values(['cell', 'st', 'hm', 'u', 'kb'], ascending=[True, False, False, False, True], kind='mergesort')
            cu = d.groupby('cell').u.cumsum().values; ct = d.groupby('cell').u.transform('sum').values; d['s'] = (cu - d.u.values / 2.0) / ct
            d = d.sort_values(['s', 'cr', 'kb'], kind='mergesort'); g[take_first(d.i.values, Rb)] = 1
        return g
    GY = np.maximum(m1('villa', KB), m2('apt', KB))
    for k in ('villa', 'apt'):
        mk = AV & (T_ == k)
        if mk.any():
            assert abs(int(U[(GY == 1) & mk].sum()) - Y[k]) <= U[mk].max() / 2.0, ('young count', k)
    # houses: new land first, then the same rate in every older cell, fixed number only inside a cell
    assert int(U[(T_ == 'CH') & piece].sum()) == 0, 'house homes on joined pieces'
    CHM = (T_ == 'CH') & (U > 0) & ~piece; YCHN = int(round(YCH * int(U[CHM].sum())))

    def m2n(mk, Yk, key):
        i = np.flatnonzero(mk); g = np.zeros(n, np.int8)
        if not len(i) or Yk <= 0:
            return g
        nl = i[NEWL[i]]; yn = np.zeros(0, int)
        if len(nl):
            o = np.lexsort((key[nl], -crank[nl], -wy[nl])); yn = take_first(nl[o], Yk); g[yn] = 1
        Rb = max(Yk - int(U[yn].sum()), 0); ol = i[~NEWL[i]]
        if Rb > 0 and len(ol):
            d = pd.DataFrame({'i': ol, 'cell': cell[ol], 'u': U[ol], 'kb': key[ol], 'cr': crank[ol]}).sort_values(['cell', 'kb'], kind='mergesort')
            cu = d.groupby('cell').u.cumsum().values; ct = d.groupby('cell').u.transform('sum').values; d['s'] = (cu - d.u.values / 2.0) / ct
            d = d.sort_values(['s', 'cr', 'kb'], kind='mergesort'); g[take_first(d.i.values, Rb)] = 1
        return g
    MEDH = CHM & MED; TYM = TY if np.isfinite(TY) else YCH; YMED = int(round(TYM * int(U[MEDH].sum()))) if (INS and MEDH.any()) else 0
    gm = m2n(MEDH, YMED, KB); go = m2n(CHM & ~MED, max(YCHN - int(U[gm == 1].sum()), 0), KB); GH = np.maximum(gm, go)
    # only where the commune young-house total would be missed
    # (the houses outside the medina cannot take the rest, or the medina share exceeds the commune total): medina young homes =
    # the medina share clipped to [YCHN - house homes outside the medina, YCHN]; the rest outside, same functions.
    MZ_ = False
    if CHM.any() and MEDH.any() and abs(int(U[CHM & (GH == 1)].sum()) - YCHN) > U[CHM].max() / 2.0:
        YMED = int(min(max(YMED, YCHN - int(U[CHM & ~MED].sum())), YCHN)); MZ_ = True
        gm = m2n(MEDH, YMED, KB); go = m2n(CHM & ~MED, max(YCHN - int(U[gm == 1].sum()), 0), KB); GH = np.maximum(gm, go)
    if MEDH.any():
        assert abs(int(U[MEDH & (GH == 1)].sum()) - YMED) <= U[MEDH].max() / 2.0, 'medina young houses'
    if CHM.any():
        assert abs(int(U[CHM & (GH == 1)].sum()) - YCHN) <= U[CHM].max() / 2.0, 'young houses'
    # code levels
    SHOPF = E.shop_floor.fillna(0).astype(float).values
    SPJ = AV & (T_ == 'apt') & (ST == 4) & (U <= ST - SHOPF)
    CODE = np.where(U == 0, '', 'CDN').astype(object)
    CODE[AV & (GY == 0) & INS] = 'CDL'; CODE[AV & (GY == 1)] = 'CDM'
    CODE[SPJ] = np.where(GY[SPJ] == 1, 'CDL', 'CDN'); CODE[CHM & (GH == 1)] = 'CDL'
    CODES = CODE.copy(); CODES[SPJ & (GY == 1)] = 'CDM'; CODES[CHM & (GH == 1)] = 'CDM'
    FLAG = np.full(n, '', dtype=object)
    FLAG[AV & (GY == 1) & NEWL] = 'young_dated_by_land'; FLAG[AV & (GY == 1) & ~NEWL] = 'young_assigned_older_land'
    FLAG[AV & (GY == 0) & ~NEWL] = 'older_older_land'; FLAG[AV & (GY == 0) & NEWL] = 'older_on_new_land_flag'
    for k in NOSPLIT:
        FLAG[AV & (T_ == k)] = 'older_no_census_age_row'
    FLAGH = np.full(n, '', dtype=object)
    FLAGH[CHM & (GH == 1) & NEWL] = 'young_dated_by_land'; FLAGH[CHM & (GH == 1) & ~NEWL] = 'young_assigned_older_land'
    FLAGH[CHM & (GH == 0) & ~NEWL] = 'older_older_land'; FLAGH[CHM & (GH == 0) & NEWL] = 'older_on_new_land_flag'
    if not INS:
        FLAGH[CHM] = 'outside_no_urban_census_row'
    if INS and MEDH.any() and not np.isfinite(TY):
        FLAGH[MEDH] = FLAGH[MEDH] + '|medina_no_traditional_age_row'
    # per-outline table
    A = pd.DataFrame({'iso': iso, 'source': E.source.values, 'id': E.id.values, 'type': T_, 'homes': U, 'storeys': ST, 'piece': piece,
                      'code_level': CODE, 'code_level_sens': CODES, 'age_flag': FLAG, 'house_age_flag': FLAGH, 'small_project': SPJ,
                      'inside': INS, 'medina': MED})
    assert int(A.homes.sum()) == int(SM['homes_placed'])
    assert SM['homes_placed'] + SM['homes_without_place'] + SM['homes_without_place_pieces'] + int((SM.get('zone_shanty_rule') or {}).get('shanty_homes_not_placed', 0)) == SM['census_homes']  # census shanty homes not placed under the shanty rule
    h = A.homes.values > 0; s = np.round(A.storeys.values.astype(float))
    assert not (h & np.isin(A.type.values, ['CH', 'PS', 'MK']) & (s >= 4)).any(), 'house / ES / makeshift on 4+ storeys'
    assert not (h & (A.type.values == 'apt') & (s < 4)).any(), 'apartment building under 4 storeys'
    yv = np.where(A.type.values == 'CH', np.where(CHM, GH, -1), np.where(AV, GY, -1))
    A['age_group'] = np.where(np.isin(A.type.values, ['villa', 'apt', 'CH']) & h, np.where(yv > 0, 'young', 'older'), np.where(h, 'no age split', ''))
    A['flag_list'] = E.flag_list.where(inplan, None).values
    if XZ_ > 0:  # every apartment building with homes in the commune holds part of the moved homes
        fl_ = A['flag_list'].values.astype(object).copy()
        for j_ in np.flatnonzero(AV & (T_ == 'apt')):
            fl_[j_] = ';'.join(sorted(([] if pd.isna(fl_[j_]) else str(fl_[j_]).split(';')) + ['flats_include_moved_house_homes']))
        A['flag_list'] = fl_
    if MZ_:  # medina houses flagged where A4 fired
        fl_ = A['flag_list'].values.astype(object).copy()
        for j_ in np.flatnonzero(MEDH):
            fl_[j_] = ';'.join(sorted(([] if pd.isna(fl_[j_]) else str(fl_[j_]).split(';')) + ['medina_young_at_commune_total']))
        A['flag_list'] = fl_
    if not INS:   # rural commune (no urban census row): no age group
        ch = h & np.isin(A.type.values, ['CH', 'villa', 'apt'])
        assert (A.code_level.values[h] == 'CDN').all() and (A.code_level_sens.values[h] == 'CDN').all() and (A.age_group.values[ch] == 'older').all()
        A.loc[ch, 'age_group'] = NOAGE
    return A


def run(iso, pdir, od):
    os.makedirs(od, exist_ok=True)
    A = ages(iso, pdir)
    A.rename(columns=COLUMNS).to_parquet(os.path.join(od, f'age_{iso}.parquet'), index=False)
    return A


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Building ages and code levels of one commune (after placement.py).')
    ap.add_argument('iso', help='commune code, e.g. MA-10-261-0719')
    ap.add_argument('--data', required=True, help='data folder (default file names) or a json of input key -> path')
    ap.add_argument('--placement', required=True, help='folder with the placement.py outputs of the commune')
    ap.add_argument('--out', required=True, help='output folder')
    a = ap.parse_args()
    set_data(a.data)
    run(a.iso, a.placement, a.out)
