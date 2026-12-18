"""placement.py - places the census dwellings of one commune in its building outlines (paper Sections 3.2.2-3.2.3).

Inputs (one commune): the outline frame with the model's class shares, storeys and home scores; the whole-number occupancy fill; the
census targets per type; the non-residential mask; the GBA heights per outline (heights step); the apartment size S and the shop-floor
pool N; the medina layer.
Two passes: pass A picks the villa districts (villa share among the kept outlines within 100 m); pass B places every type on pass A's
pick: apartment buildings, villas, houses, ES and makeshift by the commune's census counts, whole storeys dealt along a fixed map order,
shop floors at a fixed number of buildings, tall pieces joined to their block, houses held to 3 storeys. After pass B the 150 m2
apartment cap.
Study-zone rules: census shanty homes are not placed and one-storey makeshift outlines get no home; census 'other' makeshift homes go
to ordinary houses; a building with no home typed makeshift on 2+ storeys takes its next most likely class; in rural communes the shop
floors are weighted by the outlines within 100 m; house homes that do not fit under the 3-storey hold go to apartment buildings in
urban and mixed communes; at most one flat per 50 m2 of apartment floor. Switches (environment variables): ZONE_MIN_AREA (outlines
under this frame area in m2 are not buildings; 20 in urban communes), ZONE_MIN50_HARD=1 (flats that do not fit at 50 m2 go to house
room, the rest are not placed), ZONE_TALL_OVERRIDE (table of listed tall buildings), ZONE_OSM_STOREYS (OpenStreetMap storeys table;
not used for the paper). Writes the placement per outline and a sidecar of commune numbers."""
import os, sys, warnings
os.environ['NUMEXPR_MAX_THREADS'] = '1'
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import shapely
pd.set_option('compute.use_numexpr', False)
pd.set_option('compute.use_bottleneck', False)
HOLD = [False]
TYPES = ['villa', 'apt', 'CH', 'PS', 'MK']
# state of the
# shanty rule while run() places one commune under it (iso -> dict(r, k, SH, AU, eligible, shk)); cleared after the commune.
SHANTY = {}
TALL_OV = None  # tall-buildings list, read only when env ZONE_TALL_OVERRIDE names a file
TALLI = {}
# outlines with frame area_m2 under
# ZONE_MIN_AREA (m2, unrounded) are removed at load like the non-residential mask (unset: no cut). SIZEI: iso -> the cut
MIN_AREA = float(os.environ['ZONE_MIN_AREA']) if os.environ.get('ZONE_MIN_AREA') else None
SIZEI = {}
# env ZONE_MIN50_HARD=1 ->
# where a commune's apartment blocks cannot hold their flats at 50 m2 each, blocks at their 50 m2 maximum, the rest to house room, then not placed
MIN50_HARD = os.environ.get('ZONE_MIN50_HARD') == '1'
if os.environ.get('ZONE_TALL_OVERRIDE'):
    _f, _c = os.environ['ZONE_TALL_OVERRIDE'], ['iso', 'source', 'id', 'action', 'height_m', 'storeys']  # data/tall_buildings.csv of this repository
    _t = (pd.read_csv(_f, usecols=_c, dtype={k: str for k in _c[:4]})[_c] if _f.endswith('.csv') else pd.read_parquet(_f, columns=_c))
    assert not _t.duplicated(['iso', 'source', 'id']).any() and _t.action.isin(['nonres', 'tower']).all()
    assert (_t.height_m[_t.action == 'tower'] > 22.0).all() and (_t.storeys[_t.action == 'tower'] == 6.0).all()  # over 22 m = storey band H8E (6 storeys)
    TALL_OV = {i: g.reset_index(drop=True) for i, g in _t.groupby('iso')}
    del _t
OSM_ST = None  # OSM storey table, read only when env ZONE_OSM_STOREYS names a file
if os.environ.get('ZONE_OSM_STOREYS'):
    _t = pd.read_parquet(os.environ['ZONE_OSM_STOREYS'], columns=['iso', 'source', 'id', 'tag_band'])
    assert not _t.duplicated(['iso', 'source', 'id']).any() and _t.tag_band.between(1, 6).all() and (_t.tag_band % 1 == 0).all()
    OSM_ST = {i: dict(zip(g.source.astype(str) + '|' + g.id.astype(str), g.tag_band.astype(float))) for i, g in _t.groupby('iso')}
    del _t


class PickShort(AssertionError):
    """the release's joint villa / ES / makeshift pick cannot reach its counts (the only trigger of the shanty rule)"""


class ShackShort(AssertionError):
    """under the shanty rule: house room short (plan or shop step) -> fewer shacks"""


def shanty_share(iso):
    """share of 'construction sommaire ou bidonville' in the census makeshift class (sommaire + autres types) of
    one commune, from the census tables (douars: cols 14 / 17 x households after the same normalisation;
    urban: cols 12 / 14 of the dwelling-type shares x dwellings after the same normalisation)"""
    import geopandas as gpd_
    isos_ = set(gpd_.read_file(data_path('communes'), ignore_geometry=True).ISO)
    key = {'-'.join(i.split('-')[2:]): i for i in isos_}
    so = mk = 0.0
    R = pd.read_excel(data_path('census_douars'), sheet_name=1, header=None, skiprows=4, dtype={0: str})
    R = R[R[0].astype(str).str.fullmatch(r'\d{11,13}')].copy()
    R[0] = R[0].str.zfill(13)
    for c in [8] + list(range(10, 18)):
        R[c] = pd.to_numeric(R[c], errors='coerce')
    R['iso'] = (R[0].str[:3] + '-' + R[0].str[3:7]).map(key)
    R = R[(R.iso == iso) & (R[8] > 0)]
    if len(R):
        sh = R[list(range(10, 18))].fillna(0)
        tot = sh[15] + (sh[12] + sh[13] + sh[16]) + (sh[10] + sh[11]) + (sh[14] + sh[17])
        ok = tot > 0
        so += float((sh[14] / tot * R[8])[ok].sum())
        mk += float(((sh[14] + sh[17]) / tot * R[8])[ok].sum())
    Uc = pd.read_excel(data_path('census_urban'), sheet_name=0, header=None, skiprows=5, dtype={0: str})
    Uc = Uc[Uc[0].notna()].copy()

    def uiso(code):
        for r in (1, 2):
            b = code[r:]
            if len(b) in (7, 8) and b[:3] + '-' + b[3:7] in key:
                return key[b[:3] + '-' + b[3:7]]
        return None
    Uc = Uc[Uc[1].astype(str).str.match(r'(Commune|Arrondissement) ')].copy()
    Uc['iso'] = Uc[0].map(uiso)
    Uc = Uc[Uc.iso == iso]
    num = lambda x: pd.to_numeric(x, errors='coerce')
    nn, villa, apt, somm, aut, wo = (num(Uc[c]) for c in (2, 7, 8, 12, 14, 48))
    ok = nn.notna() & villa.notna() & apt.notna() & somm.notna() & aut.notna() & wo.notna()
    if ok.any():
        PSu, AVu, MKu = wo[ok], villa[ok] + apt[ok], somm[ok] + aut[ok]
        tot = PSu + (100 - PSu - AVu - MKu).clip(lower=0) + AVu + MKu
        so += float((somm[ok] / tot * nn[ok]).sum())
        mk += float((MKu / tot * nn[ok]).sum())
    assert mk > 0, ('shanty rule: no census makeshift for', iso)
    return so / mk


SHOP_TOL_PCT = 1  # shop-floor tolerance for the all-shacks trial


def shanty_run(iso, I):
    """both passes under the shanty rule; shack count = the smallest of the shanty homes, the eligible 1-storey
    outlines and the largest count (bisection) whose run raises no ShackShort and keeps the shop floors of the no-shack run (shop-count
    N1 and final shop floors after the tall-piece step)"""
    r = shanty_share(iso)
    TR = []

    def trial(k):
        SHANTY[iso] = dict(r=r, k=int(k))
        try:
            A_, _ = place(iso, I, False)
            B_, s_ = place(iso, I, True, A_)
        except ShackShort as e:
            TR.append((int(k), 'house room short', str(e.args[0][0])))
            return None
        n1 = (None if s_.get('z_shop_count') is None else int(s_['z_shop_count']['N1']), int((B_.shop_neutral.fillna(0).values > 0).sum()),
              int(s_['homes_off']) + int(s_['homes_off_pieces']))  # fix 3: shop-count N1, final shop floors, homes without a place
        TR.append((int(k), 'placed', n1))
        return (A_, B_, s_, n1, dict(SHANTY[iso]))
    try:
        r0 = trial(0)
        assert r0 is not None, ('shanty rule: house room short even with no shack', iso)
        N10, Z0 = r0[3], r0[4]
        hi = min(int(Z0['SH']), int(Z0['eligible']))
        okf = lambda x: x is not None and x[3][0] == N10[0] and x[3][1] >= N10[1]  # fix 3 + fix 4: same N1, final shop floors not fewer
        rh = trial(hi) if hi > 0 else r0
        tolf = lambda x: x is not None and 100 * (N10[1] - x[3][1]) <= SHOP_TOL_PCT * N10[1]  # final shop floors
        if okf(rh):
            best, bound = rh, ('shanty homes' if int(Z0['SH']) <= int(Z0['eligible']) else 'eligible 1-storey outlines')
        elif tolf(rh):  # all the shacks when they cost at most SHOP_TOL_PCT % of the 0-shack run's final shop floors
            best, bound = rh, ('shanty homes' if int(Z0['SH']) <= int(Z0['eligible']) else 'eligible 1-storey outlines') + ' (within the shop-floor tolerance)'
        else:
            lo, best = 0, r0
            while hi - lo > 1:
                m = (lo + hi) // 2
                rm = trial(m)
                if okf(rm):
                    lo, best = m, rm
                else:
                    hi = m
            bound = 'shop floors (no plan- or shop-step house shortfall; shop-count N1 and final shop floors as in the 0-shack run)'
        A_, B_, s_, n1, Z = best
    finally:
        SHANTY.pop(iso, None)
    s_['z_shanty'] = dict(rule="every commune with census makeshift homes: census shanty homes not placed; shacks = 1-storey outlines in makeshift order, no home; 'autres' homes in the house fill",
                          shanty_share=float(r), shanty_homes_not_placed=int(Z['SH']), autres_homes=int(Z['AU']), autres_homes_to_house_fill=int(Z['AU']), shacks=int(Z['k']),
                          eligible_one_storey=int(Z['eligible']), bound=bound, shop_floors_N1=N10[0], shop_floors_final=N10[1],
                          homes_without_place_no_shack=N10[2], trials=TR, shop_floor_tolerance_pct=SHOP_TOL_PCT)
    s_['_shk'] = list(Z['shk'])
    return A_, B_, s_
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storeys as SH
import placement_inputs as PI
from apartment_cap import apartment_cap, apartment_min_size, apartment_min_hard
from common import set_data, data_path, HASH_MUL
import json
assert SH.hilbert_selftest(4) and SH.hilbert_selftest(6)

def share_rows(iso):
    """one commune's share rows of the final-fit shares step: W, class shares, storeys, area, SMOD, p_3plus"""
    F = pd.read_parquet(data_path('share_keys'), columns=['iso', 'kind', 'source', 'id', 'area', 'smod'])
    R = pd.read_parquet(data_path('share_rows'), columns=['iso', 'W', 'qPS', 'qCH', 'qAV', 'qMK', 'st'])
    assert len(F) == len(R) and (F.iso.values == R.iso.values).all()
    m = (F.iso == iso).values
    F = F[m].reset_index(drop=True)
    R = R[m].reset_index(drop=True)
    P = pd.read_parquet(data_path('predictions'), columns=['source', 'id', 'kind', 'p_3plus'])
    P['id'] = P.id.astype(str)
    P['source'] = P.source.astype(str)
    src = np.where(F.kind.values == 'win', 'win', F.source.astype(str).values)
    key = pd.MultiIndex.from_arrays([F.kind.values, src, F.id.astype(str).values])
    pk = pd.MultiIndex.from_arrays([P.kind.values, np.where(P.kind.values == 'win', 'win', P.source.values), P.id.values])
    pos = pk.get_indexer(key)
    assert (pos >= 0).all()
    return R.assign(area=F.area.values, smod=F.smod.values, p_3plus=P.p_3plus.values[pos])


def load(iso):
    """inputs of one commune"""
    COMS = {iso: ''}
    HGT = None
    X = pd.read_parquet(data_path('frame'), columns=['source', 'id', 'iso', 'lon', 'lat', 'area_m2', 'smod', 'qPS', 'qCH', 'qAV', 'qMK', 'storeys_mean', 'p_3plus', 'gba_height_m', 'n_res_bld', 'home_score', 'units', 'commune_census_units'])
    X = X[X.iso.isin(list(COMS))].copy()
    X['id'] = X.id.astype(str)
    X['source'] = X.source.astype(str)
    O = pd.read_parquet(data_path('occupancy'), columns=['source', 'id', 'iso', 'band7', 'isolated10', 'dispersed', 'score', 'units_sys', 'e'])
    O = O[O.iso.isin(list(COMS))].copy()
    O['id'] = O.id.astype(str)
    O['source'] = O.source.astype(str)
    A = pd.read_parquet(data_path('attributes'), columns=['source', 'id', 'iso', 'road_dist_m'])
    A = A[A.iso.isin(list(COMS))].copy()
    A['id'] = A.id.astype(str)
    A['source'] = A.source.astype(str)
    X = X.merge(O.drop(columns='iso'), on=['source', 'id'], how='left', validate='1:1')
    X = X.merge(A.drop(columns='iso').drop_duplicates(['source', 'id']), on=['source', 'id'], how='left', validate='1:1')
    assert X.band7.notna().all() and (X.units_sys == X.units).all() and np.allclose(X.score, X.home_score), "occupancy fill columns do not agree"
    MASKU = {}
    MASKN = {}
    MASKK = {}
    MASKT = {}
    MASKE = {}
    keep_ = np.ones(len(X), bool)
    kx_ = (X.source + '|' + X.id).values
    import geopandas as gpd
    PG = gpd.read_parquet(data_path('frame'), columns=['source', 'id', 'iso', 'area_m2', 'smod', 'geometry'], filters=[('iso', '==', iso)]).reset_index(drop=True)
    PG['id'] = PG.id.astype(str)
    PG['source'] = PG.source.astype(str)
    c15 = pd.read_json(data_path('product_communes')).T
    VA = gpd.read_parquet(data_path('product'), columns=['ci', 'k', 'rs', 'geometry'])
    VA = VA[VA.ci == int(c15.loc[iso, 'ci'])]
    for iso_ in COMS:
        M_ = PI.nonres_mask(PG[['source', 'id', 'geometry']], VA)
        km_ = (M_.source + '|' + M_.id).values
        xi_ = (X.iso == iso_).values
        assert len(km_) == int(xi_.sum()) and set(km_) == set(kx_[xi_]), iso_
        mk_ = set(km_[M_['mask'].values == 1])
        if TALL_OV is not None and iso_ in TALL_OV:  # listed non-residential towers join the mask
            g_ = TALL_OV[iso_]
            tn_ = set((g_.source.astype(str) + '|' + g_.id.astype(str))[g_.action.eq('nonres').values].tolist())
            assert tn_ <= set(km_), (iso_, sorted(tn_ - set(km_)))
            TALLI[iso_] = dict(nonres_listed=len(tn_), nonres_already_masked=len(tn_ & mk_), nonres_units=int(X.units.values[xi_ & np.isin(kx_, list(tn_))].sum()),
                               nonres_keys=sorted(tn_))
            mk_ = mk_ | tn_
        if MIN_AREA is not None:  # every outline under the area joins the removed set (after the mask)
            s25_ = set(kx_[xi_ & (X.area_m2.values.astype(float) < MIN_AREA)].tolist())
            n25_ = xi_ & np.isin(kx_, list(s25_ - mk_))
            SIZEI[iso_] = dict(min_area_m2=MIN_AREA, under=len(s25_), already_removed=len(s25_ & mk_), cut_new=int(n25_.sum()),
                               units_cut_new=int(X.units.values[n25_].sum()), e_cut_new=round(float(X.e.values[n25_].sum()), 3),
                               keys=sorted(s25_ - mk_))
            mk_ = mk_ | s25_
        rm_ = xi_ & np.isin(kx_, list(mk_))
        assert int(rm_.sum()) == len(mk_), iso_
        keep_ &= ~rm_
        MASKU[iso_] = int(X.units.values[rm_].sum())
        MASKE[iso_] = float(X.e.values[rm_].sum())
        MASKN[iso_] = int(rm_.sum())
        MASKK[iso_] = mk_
        MASKT[iso_] = len(km_)
    X = X[keep_].reset_index(drop=True)
    assert len(COMS) == 1, COMS
    HV_ = pd.read_parquet(data_path('heights', iso=list(COMS)[0]))
    HV_.index = HV_.source.astype(str) + '|' + HV_.id.astype(str)
    HV_ = HV_.reindex((X.source + '|' + X.id).values)
    assert HV_.swapped.notna().all()
    sw_ = HV_.swapped.values.astype(bool)
    assert not np.isfinite(X.gba_height_m.values.astype(float)[sw_]).any()
    assert np.allclose(HV_.storeys_mean.values[~sw_], X.storeys_mean.values[~sw_], rtol=0, atol=1e-12) and np.allclose(HV_.p_3plus.values[~sw_], X.p_3plus.values[~sw_], rtol=0, atol=1e-12)
    X['gba_height_m'] = np.where(sw_, HV_.height_m.values, X.gba_height_m.values)
    X['storeys_mean'] = np.where(sw_, HV_.storeys_mean.values, X.storeys_mean.values)
    X['p_3plus'] = np.where(sw_, HV_.p_3plus.values, X.p_3plus.values)
    TW_ = np.zeros(len(X), bool)
    if TALL_OV is not None and iso in TALL_OV:  # listed residential towers: sourced height replaces the GBA height
        g_ = TALL_OV[iso]
        g_ = g_[g_.action.eq('tower').values]
        th_ = dict(zip(g_.source.astype(str) + '|' + g_.id.astype(str), g_.height_m.astype(float)))
        kx2_ = (X.source + '|' + X.id).values
        TW_ = np.isin(kx2_, list(th_))
        assert int(TW_.sum()) == len(th_), (iso, len(th_), int(TW_.sum()))
        if len(th_):
            TALLI.setdefault(iso, {})['tower_gba_height_before'] = {str(k): (round(float(v), 1) if np.isfinite(v) else None) for k, v in zip(kx2_[TW_], X.gba_height_m.values.astype(float)[TW_])}
            X['gba_height_m'] = np.where(TW_, np.array([th_.get(k, np.nan) for k in kx2_], float), X.gba_height_m.values.astype(float))
    HGT = dict(sw=sw_ & True, dist=HV_.dist_gba_m.values.astype(float), key=(X.source + '|' + X.id).values)
    HGT['tower'] = TW_
    TG = pd.read_csv(data_path('census_targets')).set_index('iso')
    TI = PI.commune_census_types(data_path('communes'), data_path('census_urban'), data_path('census_douars'))
    SZ = PI.apartment_size_limit(share_rows(iso), TG, pd.read_csv(data_path('villa_fit')).set_index('iso'), TI).set_index('iso')
    NP = PI.shop_floor_pool(data_path('cee_communes'), data_path('cee_tabulations')).rename('N').to_frame()
    MEDX = SH.medina(X.lon.values, X.lat.values, data_path('medina'))
    RST = json.load(open(data_path('storey_params'), encoding='utf-8'))
    if TW_.any():  # storey inputs of the listed towers follow their sourced height
        Hs_t, Hc_t, _ = SH.storey_mixes(X.gba_height_m.values.astype(float)[TW_], X.smod.values.astype(float)[TW_], np.asarray(MEDX, bool)[TW_], RST)
        assert np.array_equal(Hs_t, Hc_t), iso  # over 22 m both building kinds have the H8E band: no kind choice
        kt_ = (X.source + '|' + X.id).values[TW_]
        TALLI.setdefault(iso, {})['tower_storey_inputs_before'] = {str(k): [round(float(a), 4), round(float(b), 4)] for k, a, b in
                                                                  zip(kt_, X.storeys_mean.values.astype(float)[TW_], X.p_3plus.values.astype(float)[TW_])}
        sm_ = X.storeys_mean.values.astype(float).copy()
        sm_[TW_] = Hs_t @ SH.V
        p3_ = X.p_3plus.values.astype(float).copy()
        p3_[TW_] = Hs_t[:, 2:].sum(1)
        X['storeys_mean'] = sm_
        X['p_3plus'] = p3_
        TALLI[iso]['tower_storey_inputs_after'] = sorted(set(zip(sm_[TW_].round(4).tolist(), p3_[TW_].round(4).tolist())))
    return dict(X=X, MASKU=MASKU, MASKE=MASKE, FR=PG, HGT=HGT, TG=TG, TI=TI, SZ=SZ, NP=NP, MEDX=MEDX, RST=RST)

def largest_remainder(x, tot):
    f = np.floor(x).astype(int)
    r = int(round(tot)) - f.sum()
    o = np.argsort(-(x - f), kind='stable')
    f[o[:r]] += 1
    return f

def sys_round(e, idx):
    """systematic whole numbers (fixed start 0.5) along the order idx"""
    C = np.cumsum(e[idx])
    return (np.floor(C + 0.5) - np.floor(np.concatenate([[0.0], C[:-1]]) + 0.5)).astype(int)

def fl_move(Tt, Dl):
    """census flats of a commune where no apartment building could be picked become house homes of that commune (one number per
    commune); returns Dl itself when nothing moves"""
    if Dl['apt'] > 0 and (not (Tt == 'apt').any()):
        Dm = dict(Dl)
        Dm['CH'] += Dm['apt']
        Dm['apt'] = 0
        return Dm
    return Dl

def expected(U, s, cap, fa):
    """expected homes e_i: U x s cap / sum(s cap) when the room suffices, else s cap plus a floor-area top-up"""
    if U <= 0 or len(s) == 0:
        return (np.zeros(len(s)), False)
    SC = (s * cap).sum()
    if SC >= U:
        return (U * s * cap / SC, False)
    return (s * cap + (U - SC) * s * fa / (s * fa).sum(), True)

def expected_capped(U, s, cap, fa):
    """the floor-area top-up with every house held at its capacity, the excess re-shared among the others by the same weights
    (s x floor area); None if the total capacity is below U"""
    if cap.sum() < U - 1e-09:
        return None
    e, top = expected(U, s, cap, fa)
    if not top:
        return e
    fx = np.zeros(len(s), bool)
    for _ in range(10000):
        nw = (e > cap + 1e-12) & ~fx
        if not nw.any():
            break
        fx |= nw
        R = U - cap[fx].sum() - (s * cap)[~fx].sum()
        w = (s * fa)[~fx]
        if R < -1e-09 or w.sum() <= 0:
            return None
        e = np.where(fx, cap, s * cap + R * s * fa / w.sum())
    assert abs(e.sum() - U) < 1e-06 and (e <= cap + 1e-09).all()
    return e
def place(iso, I, PASS_B, pick_a=None):
    """one commune, one pass (A: villa-district pick; B: final placement on pass A's pick_a); returns (frame, sidecar)"""
    X, MASKU, MASKE, FR, HGT, TG, TI, SZ, NP, MEDX, RST = (I[k] for k in ('X', 'MASKU', 'MASKE', 'FR', 'HGT', 'TG', 'TI', 'SZ', 'NP', 'MEDX', 'RST'))
    PCS = {}
    SHP = {}
    FLM = {}
    HOLD[0] = False
    d = X[X.iso == iso].reset_index(drop=True)
    n = len(d)
    U = float(d.commune_census_units.iloc[0])
    UTG = float(TG.loc[iso, 'n_rural'] + TG.loc[iso, 'n_urban'])
    assert U >= UTG - 0.5 and int(d.units.sum()) + MASKU.get(iso, 0) == int(U), (U, UTG, d.units.sum(), MASKU.get(iso))
    vil = TI.loc[iso, 'u_villa'] + TI.loc[iso, 'r_villa']
    ap_ = TI.loc[iso, 'u_apt'] + TI.loc[iso, 'r_apt']
    vsh = vil / (vil + ap_) if vil + ap_ > 0 else 0.0
    t4 = TG.loc[iso, ['PS', 'CH', 'AV', 'MK']].values.astype(float)
    Dfl = np.array([t4[2] * vsh, t4[2] * (1 - vsh), t4[1], t4[0], t4[3]]) * U
    Dint = dict(zip(TYPES, largest_remainder(Dfl, U)))
    S = float(np.clip(SZ.loc[iso, 'S'], 50.0, 150.0))
    Ns = int(round(NP.loc[iso, 'N']))
    s = d.score.values.astype(float)
    st = d.storeys_mean.values.astype(float)
    ar = d.area_m2.values.astype(float)
    p3 = d.p_3plus.values.astype(float)
    qPS, qCH, qAV, qMK = (d[c].values.astype(float) for c in ('qPS', 'qCH', 'qAV', 'qMK'))
    urbc = np.nan_to_num(d.smod.values.astype(float), nan=-1) >= 21
    tie = np.lexsort((d.id.values, d.source.values))
    tierank = np.empty(n, int)
    tierank[tie] = np.arange(n)
    spread = np.zeros(n, bool)
    HCUT = np.zeros(n, bool)
    HC11 = np.zeros(n, bool)
    VCUT = np.zeros(n, bool)
    VDIST = np.zeros(n, bool)
    mk = (X.iso == iso).values
    assert (X.id.values[mk] == d.id.values).all()
    gh = d.gba_height_m.values.astype(float)
    med_ = MEDX[mk]
    Hm, w_, cell_ = SH.blend(st, gh, d.smod.values, med_, RST, p3)
    Hs_, Hc_, _ = SH.storey_mixes(gh, d.smod.values, med_, RST)
    kd = np.abs(Hs_ - Hc_).max(1) > 1e-09
    cellk = np.where(np.char.startswith(cell_.astype(str), 'town|med|') & np.isin(np.char.rpartition(cell_.astype(str), '|')[:, 2], ['4.5-5', '5-7.5']), 'town|med|4.5-7.5', cell_)
    grp = np.char.add(np.char.add(cellk.astype(str), '|w'), SH.wbin(w_, kd).astype(str))
    HPOS = SH.hilbert_index(d.lon.values, d.lat.values)
    st_w, spread = SH.hand_out_even(Hm, grp, HPOS, tierank.astype(float))
    assert np.abs(st_w[~spread] - st[~spread]).max() < 1e-09 if (~spread).any() else True
    for g_ in np.unique(grp[spread]):
        j_ = np.where(spread & (grp == g_))[0]
        cw = np.array([(st_w[j_] == v).sum() for v in SH.V])
        assert (np.abs(cw - Hm[j_].sum(0)) < 1.0).all(), g_
    ghm = np.isfinite(gh) & (gh >= 3.0)
    LIM = np.maximum(1.0, np.floor(np.where(ghm, gh, 0.0) / 3.0 + 0.5))
    LIM = np.where(ghm & (gh < 11.0), np.minimum(LIM, 3.0), LIM)
    HCUT = ghm & (st_w > LIM)
    c1_ = HCUT & ~spread
    assert (st_w[c1_] == 4).all() and (LIM[c1_] == 3).all() and ((gh[c1_] >= 10.5) & (gh[c1_] < 11.0)).all(), 'one-value cut outside the 11 m rule'
    HC11 = HCUT & (gh >= 10.5) & (gh < 11.0)
    st_w = np.where(HCUT, LIM, st_w)
    if PASS_B:
        from scipy.spatial import cKDTree as KDv_
        rv_ = pick_a[['source', 'id', 'type_plan', 'annex']]
        assert (rv_.source.astype(str).values == d.source.values).all() and (rv_.id.astype(str).values == d.id.values).all()
        iv_ = rv_.type_plan.values == 'villa'
        nx_ = ~rv_.annex.values.astype(bool)
        mxv_ = 111320.0 * np.cos(np.radians(float(np.mean(d.lat.values))))
        XYd_ = np.c_[d.lon.values.astype(float) * mxv_, d.lat.values.astype(float) * 110540.0]
        VSH = np.array([iv_[j].sum() / max(int(nx_[j].sum()), 1) for j in KDv_(XYd_).query_ball_point(XYd_, 100.0)])
        VDIST = VSH >= 0.5
        sd_ = VDIST & (ar < 80.0) & (np.round(st_w) > 2)
        VCUT = sd_ & PASS_B
        st_w = np.where(VCUT, 2.0, st_w)
    OSMI_ = None
    if OSM_ST is not None:  # OSM building:levels as storeys where
        kk_ = d.source.astype(str).values + '|' + d.id.astype(str).values  # the tag fits the GBA height (table made outside); both passes,
        tb_ = OSM_ST.get(iso, {})  # after the deal and the height / villa cuts; the height rule (LIM) still holds
        hit_ = np.array([k in tb_ for k in kk_], bool)
        band_ = np.array([tb_.get(k, np.nan) for k in kk_], float)
        new_ = np.where(hit_, np.where(ghm, np.minimum(band_, LIM), band_), st_w).astype(float)
        ch_ = hit_ & (np.round(new_) != np.round(st_w))
        mv_ = pd.Series([f'{a:g}->{b:g}' for a, b in zip(np.round(st_w[ch_]), new_[ch_])]).value_counts().to_dict() if ch_.any() else {}
        OSMI_ = dict(listed=len(tb_), found=int(hit_.sum()), value_changed=int((hit_ & (new_ != st_w)).sum()), changed=int(ch_.sum()),
                     held_by_height_rule=int((hit_ & ghm & (band_ > LIM)).sum()), from_mix_changed=int((ch_ & spread).sum()),
                     villa_cut_undone=int((ch_ & VCUT).sum()), height_cut_rows=int((hit_ & HCUT).sum()), moves=mv_, keys=[str(k) for k in kk_[ch_]])
        st_w = new_
    TALLP_ = None
    if HGT is not None and HGT.get('tower') is not None and HGT['tower'].any():  # listed residential towers:
        tw_ = HGT['tower']  # storeys 6 (band maximum), given storeys (not from the mix); after the deal and the height / villa cuts, both passes
        assert ((d.source + '|' + d.id).values == HGT['key']).all()
        TALLP_ = dict(towers=int(tw_.sum()), dealt_before={f'{k:g}': int(v) for k, v in pd.Series(np.round(st_w[tw_])).value_counts().items()},
                      from_mix=int((tw_ & spread).sum()), over_height_limit=int((tw_ & ghm & (6.0 > LIM)).sum()), height_cut_rows=int((tw_ & HCUT).sum()),
                      villa_cut_rows=int((tw_ & VCUT).sum()))
        st_w = np.where(tw_, 6.0, st_w).astype(float)
        spread = spread & ~tw_
    st = st_w.astype(float)
    order_fill = np.lexsort((d.id.values, d.source.values, -s, d.isolated10.values.astype(int), d.dispersed.values.astype(int), d.band7.astype(str).values))
    KH = np.ones(n)
    fr_ = np.where(ar >= 150.0, np.maximum(d.n_res_bld.values.astype(float), 1.0) - 1.0, 0.0)
    oh_ = np.lexsort((d.id.values, HPOS))
    KH[oh_] = 1.0 + sys_round(fr_, oh_)
    assert (KH >= 1).all() and abs(KH.sum() - (1.0 + fr_).sum()) <= 1.0 and (not (KH[ar < 150.0] > 1).any()), (KH.sum(), (1.0 + fr_).sum())
    KH_pos = KH.copy()
    KH[:] = 1.0
    nrr = np.round(d.n_res_bld.values.astype(float), 6)
    KHG = {}
    for gv in np.unique(nrr[fr_ > 0]):
        g = (fr_ > 0) & (nrr == gv)
        pe = np.zeros(n)
        pe[g] = fr_[g].sum() * ar[g] / ar[g].sum()
        ig = oh_[g[oh_]]
        KH[ig] = 1.0 + sys_round(pe, ig)
        assert abs((KH[g] - 1).sum() - fr_[g].sum()) <= 1.0, (gv, (KH[g] - 1).sum(), fr_[g].sum())
        KHG[float(gv)] = (int(g.sum()), float(fr_[g].sum()), int((KH[g] - 1).sum()), int((KH_pos[g] - 1).sum()))
    assert (KH >= 1).all() and (not (KH[ar < 150.0] > 1).any())
    rank_apt = qAV * p3 * s
    cand = urbc & (np.round(st) >= 4) & (st * ar >= 3 * S)
    hgt = np.nan_to_num(d.gba_height_m.values.astype(float), nan=0.0) >= 3.0
    hm = np.nan_to_num(d.gba_height_m.values.astype(float), nan=0.0)
    tall = hm >= 12.0
    tall_city = tall & urbc

    def lim(Tt):
        """storey limits after typing: ES at most 2 storeys; a building with dealt storeys not above the tallest measured building of its
        type in the commune; a house with dealt storeys held to 3; with HOLD, every house under 12 m held to 3"""
        out = st.copy()
        info = {}
        ps = Tt == 'PS'
        info['es_cut'] = (int((ps & (out > 2) & ~spread).sum()), int((ps & (out > 2) & spread).sum()))
        out[ps] = np.minimum(out[ps], 2.0)
        h3 = spread & (Tt == 'CH') & (out > 3)
        info['held3'] = {int(v): int((h3 & (out == v)).sum()) for v in np.unique(out[h3])}
        out[h3] = 3.0
        if HOLD[0]:
            h3m = ~spread & (Tt == 'CH') & ~tall & (out > 3)
            info['held3_measured'] = (int((h3m & (hm >= 10.5)).sum()), int((h3m & (hm < 10.5)).sum()))
            out[h3m] = 3.0
        ceil = {}
        for t in np.unique(Tt.astype(str)):
            mm = (Tt == t) & hgt & ~spread
            ceil[t] = (float(out[mm].max()), int(mm.sum())) if mm.any() else (np.nan, 0)
            if mm.any():
                c_ = spread & (Tt == t) & (out > ceil[t][0])
                info[f'ceil_cut_{t}'] = int(c_.sum())
                out[c_] = ceil[t][0]
        assert not (spread & (Tt == 'CH') & (out >= 4)).any()
        if HOLD[0]:
            assert not ((Tt == 'CH') & ~tall & (np.round(out) >= 4)).any()
        info['ceil'] = ceil
        info['sum'] = (float(st.sum()), float(out.sum()))
        return (out, info)

    def need_h(Fl, m):
        return float(np.maximum(3.0, Fl[m] / 150.0).sum())

    def tall_room(Fl):
        return urbc & (np.round(st) >= 4) & (Fl >= 150.0)
    PK = {}

    def pick_apt(T, shop, need, D=None):
        """apartment buildings: tall city-cell houses first (in rank order, each kept only if the census flats can still take it, at
        max(3, floor / 150) flats), then free candidates by rank until floor area (storeys - shop) x area reaches need, with the same census
        guard; a tall house the census refuses may release the lowest-ranked picks under 12 m"""
        T = T.copy()
        Fl = np.maximum(st - shop, 0) * ar
        D = Dint['apt'] if D is None else D
        kt = [0]
        kr = 0
        krel = [0]

        def tall_pass():
            cur = need_h(Fl, T == 'apt')
            tc = np.where(tall_room(Fl) & tall & (T == 'CH'))[0]
            tc = tc[np.lexsort((tierank[tc], -rank_apt[tc]))]
            for i in tc:
                h_i = max(3.0, Fl[i] / 150.0)
                if cur + h_i <= D + 1e-09:
                    T[i] = 'apt'
                    cur += h_i
                    kt[0] += 1
                else:
                    rp = np.where((T == 'apt') & ~tall)[0]
                    rp = rp[np.lexsort((-tierank[rp], rank_apt[rp]))]
                    if len(rp):
                        hc = np.cumsum(np.maximum(3.0, Fl[rp] / 150.0))
                        kk_ = int(np.searchsorted(hc, cur + h_i - D - 1e-09, side='left'))
                        if kk_ < len(rp):
                            T[rp[:kk_ + 1]] = 'CH'
                            cur -= hc[kk_]
                            T[i] = 'apt'
                            cur += h_i
                            kt[0] += 1
                            krel[0] += kk_ + 1
        cur = need_h(Fl, T == 'apt')
        fa_now = Fl[T == 'apt'].sum()
        if fa_now < need:
            fr = np.where(cand & (T == 'CH') & (shop == 0))[0]
            fr = fr[np.lexsort((tierank[fr], -rank_apt[fr]))]
            if len(fr):
                cum = fa_now + np.cumsum(st[fr] * ar[fr])
                kr = min(int(np.searchsorted(cum, need)) + 1, len(fr))
                hh = cur + np.cumsum(np.maximum(3.0, st[fr] * ar[fr] / 150.0))
                kr = min(kr, int(np.searchsorted(hh, D + 1e-09, side='right')))
                T[fr[:kr]] = 'apt'
        tall_pass()
        PK.clear()
        PK.update(rank=kr, tall=kt[0], released=krel[0])
        return (T, kr + kt[0])

    def tall_check(T, shop, tag, D=None):
        """check: every city-cell house >= 12 m has no room for 3 flats (after any shop floor) or the census flats cannot take it"""
        Fl = np.maximum(st - shop, 0) * ar
        D = Dint['apt'] if D is None else D
        cur = need_h(Fl, (T == 'apt') & tall)
        th = np.where(tall_city & (T == 'CH'))[0]
        room = tall_room(Fl)[th]
        cens = room & (cur + np.maximum(3.0, Fl[th] / 150.0) > D + 1e-09)
        assert (room <= cens).all(), (tag, int((room & ~cens).sum()))
        return dict(tall_city_house=len(th), no_room=int((~room).sum()), no_room_ge150=int((~room & (Fl[th] >= 150)).sum()), census_cannot=int(cens.sum()), tall_not_city_house=int((tall & ~urbc & (T == 'CH')).sum()), tall_apt=int((tall & (T == 'apt')).sum()))
    zero = np.zeros(n)
    T = np.array(['CH'] * n, dtype=object)
    T, k0 = pick_apt(T, zero, S * Dint['apt'])
    DintC = dict(Dint)
    Dint = fl_move(T, Dint)
    FLM['plan'] = DintC['apt'] - Dint['apt']
    keys = {'villa': qAV * (1 - p3) * s, 'PS': qPS * s, 'MK': qMK * s}
    VNB = None
    from scipy.spatial import cKDTree
    mx_ = 111320.0 * np.cos(np.radians(float(np.mean(d.lat.values))))
    my_ = 110540.0
    XYv = np.c_[d.lon.values.astype(float) * mx_, d.lat.values.astype(float) * my_]
    v3_ = qAV * (np.round(st) <= 3)
    nbl_ = cKDTree(XYv).query_ball_point(XYv, 100.0)
    VNB = np.array([v3_[j].mean() for j in nbl_])
    keys['villa'] = VNB * s
    ii = np.concatenate([np.arange(n)] * 3)
    tt = np.repeat(np.array(['villa', 'PS', 'MK']), n)
    kk = np.concatenate([keys['villa'], keys['PS'], keys['MK']])
    assert True, 1.2
    NBV = dict(villa=(5 * int(Dint['villa']) + 3) // 6, PS=Dint['PS'], MK=Dint['MK'])
    # under the shanty rule the census shanty homes are not placed (U and the makeshift homes lowered by them),
    # the shacks (1-storey house-typed outlines, release makeshift order) are typed makeshift before the villa pass and get no home,
    # the 'autres' homes go one each to makeshift-class buildings outside the shacks (the joint pick below); pass B = pass A's shacks
    Z6 = SHANTY.get(iso)
    SHK_ = np.zeros(n, bool)
    if Z6 is not None:
        Z6['SH'] = int(round(int(DintC['MK']) * Z6['r']))
        Z6['AU'] = int(DintC['MK']) - Z6['SH']
        Dint = dict(Dint)
        # the census 'autres' makeshift homes join
        # the commune's house homes (usual house fill); no makeshift-class pick, so no building holding homes is typed makeshift
        Dint['CH'] = int(Dint['CH']) + Z6['AU']
        Dint['MK'] = 0
        NBV['MK'] = 0
        U = U - Z6['SH']
        k6_ = np.flatnonzero((T == 'CH') & (np.round(st) <= 1))
        k6_ = k6_[np.lexsort((tierank[k6_], -keys['MK'][k6_]))]
        assert 0 <= Z6['k'] <= len(k6_), (Z6['k'], len(k6_))
        kk6_ = (d.source.astype(str) + '|' + d.id.astype(str)).values[k6_[:Z6['k']]].tolist()
        if 'shk' in Z6:
            assert kk6_ == Z6['shk'], 'shanty rule: pass B shacks differ from pass A'
        Z6['shk'] = kk6_
        Z6['eligible'] = int(len(k6_))
        SHK_[k6_[:Z6['k']]] = True
        T[SHK_] = 'MK'
    T_pv = T.copy()
    while True:
        T[:] = T_pv
        o = np.lexsort((np.tile(tierank, 3), -kk))
        cnt = dict(villa=0, PS=0, MK=0)
        free = T == 'CH'
        ANX = np.zeros(n, bool)
        BAR = np.zeros(n, bool)
        VO_ = np.lexsort((tierank, -keys['villa']))

        def villa_pass():
            for i in VO_:
                if cnt['villa'] >= NBV['villa']:
                    break
                if free[i] and np.round(st[i]) <= 3 and (not BAR[i]):
                    T[i] = 'villa'
                    free[i] = False
                    cnt['villa'] += 1
        villa_pass()
        assert cnt['villa'] == NBV['villa'], (cnt, NBV)
        import geopandas as gpdx
        GG_ = gpdx.read_parquet(data_path('frame'), columns=['source', 'id', 'iso', 'geometry'])
        GG_ = GG_[GG_.iso == iso]
        GG_ = (GG_.set_crs(4326, allow_override=True) if GG_.crs is None else GG_).to_crs(32630)
        gpos_ = pd.Series(np.arange(len(GG_)), index=(GG_.source.astype(str) + '|' + GG_.id.astype(str)).values)
        gi_ = gpos_.reindex((d.source.astype(str) + '|' + d.id.astype(str)).values)
        assert gi_.notna().all()
        gk_ = GG_.geometry.values[gi_.values.astype(int)]
        ga_ = shapely.area(gk_)
        sm_ = np.where((ga_ < 100.0) & (np.round(np.asarray(st, float)) <= 2))[0]
        pr_ = shapely.STRtree(gk_).query(gk_[sm_], predicate='dwithin', distance=3.0)
        pi_ = sm_[pr_[0]]
        pj_ = pr_[1]
        ok_ = (pj_ != pi_) & (ga_[pj_] >= 2.0 * ga_[pi_])
        pi_ = pi_[ok_]
        pj_ = pj_[ok_]
        sb_ = np.where(ga_ < 100.0)[0]
        pb_ = shapely.STRtree(gk_).query(gk_[sb_], predicate='dwithin', distance=3.0)
        bi_ = sb_[pb_[0]]
        bj_ = pb_[1]
        okb_ = (bj_ != bi_) & (ga_[bj_] >= 2.0 * ga_[bi_])
        bi_ = bi_[okb_]
        bj_ = bj_[okb_]
        it_ = 0
        hist_ = []
        bh_ = []
        while True:
            hv_ = T[pj_] == 'villa'
            nw_ = np.unique(pi_[hv_])
            nw_ = nw_[~ANX[nw_] & np.isin(T[nw_], ['CH', 'villa'])]
            if len(nw_):
                assert np.isin(nw_, pi_[hv_]).all() and (ga_[nw_] < 100.0).all()
                assert (np.round(np.asarray(st, float)[nw_]) <= 2).all()
                wv_ = int((T[nw_] == 'villa').sum())
                hist_.append((int(len(nw_)), wv_))
                T[nw_] = 'ANX'
                free[nw_] = False
                ANX[nw_] = True
                cnt['villa'] -= wv_
            nb_ = np.zeros(0, int)
            hb_ = T[bj_] == 'villa'
            nb_ = np.unique(bi_[hb_])
            nb_ = nb_[(T[nb_] == 'villa') & (np.round(np.asarray(st, float)[nb_]) > 2)]
            if len(nb_):
                assert np.isin(nb_, bi_[hb_]).all() and (ga_[nb_] < 100.0).all() and (not BAR[nb_].any()) and (not ANX[nb_].any())
                T[nb_] = 'CH'
                free[nb_] = True
                BAR[nb_] = True
                cnt['villa'] -= int(len(nb_))
                bh_.append(int(len(nb_)))
            if len(nw_) == 0 and len(nb_) == 0:
                break
            it_ += 1
            assert it_ < 200, 'annex loop did not converge'
            villa_pass()
            assert cnt['villa'] == NBV['villa'], (cnt, NBV)
        for j in o:
            i, t = (ii[j], tt[j])
            if free[i] and cnt[t] < NBV[t]:
                T[i] = t
                free[i] = False
                cnt[t] += 1
        if not all((cnt[t] == NBV[t] for t in cnt)):  # the shanty rule's trigger
            raise (PickShort if Z6 is None else AssertionError)(cnt)
        xv_ = int(Dint['villa']) - cnt['villa']
        ev_ = int(((T == 'villa') & (np.round(st) >= 2)).sum())
        if ev_ >= xv_:
            break
        NBV['villa'] += 1
        assert NBV['villa'] <= int(Dint['villa']), (NBV, Dint['villa'])

    def fill(T, shop, sx=None, Dl=None):
        """whole homes per building by type (villas 1-2, ES and makeshift 1, apartments >= 3 by floor share, houses by capacity); sx =
        storeys after the limits"""
        stx = st if sx is None else sx
        Dl = Dint if Dl is None else Dl
        u = np.zeros(n, int)
        top = {}
        E_ = np.zeros(n)
        for t in ('villa', 'MK'):
            u[T == t] = 1
            E_[T == t] = 1.0
        if SHK_.any():  # shacks get no home
            assert (T[SHK_] == 'MK').all()
            u[SHK_] = 0
            E_[SHK_] = 0.0
        mv = T == 'villa'
        xv = int(Dl['villa']) - int(mv.sum())
        assert xv >= 0, xv
        el_ = mv & (np.round(stx) >= 2) & ~(np.asarray(shop) > 0)
        if xv > 0:
            assert el_.sum() >= xv, (int(el_.sum()), xv)
            w_ = s[el_]
            eav = xv * w_ / w_.sum()
            fx = np.zeros(len(w_), bool)
            for _ in range(10000):
                hi_ = (eav > 1 + 1e-12) & ~fx
                if not hi_.any():
                    break
                fx |= hi_
                eav = np.where(fx, 1.0, (xv - fx.sum()) * w_ / w_[~fx].sum())
            ev = np.zeros(n)
            ev[el_] = eav
            idx = order_fill[el_[order_fill]]
            u[idx] += sys_round(ev, idx)
            E_[el_] += eav
        assert ((u[mv] >= 1) & (u[mv] <= 2)).all() and int(u[mv].sum()) == int(Dl['villa']), (int(u[mv].sum()), Dl['villa'])
        top['villa2'] = dict(buildings=int(mv.sum()), two_home=int((u[mv] == 2).sum()), eligible=int(el_.sum()))
        ps_home = (T == 'PS') & ~((shop > 0) & (np.round(stx) <= 1))
        u[ps_home] = 1
        E_[ps_home] = 1.0
        m_ = T == 'apt'
        if m_.any() and Dl['apt'] > 0:
            k = np.maximum(stx - shop, 0) * ar / S
            e = np.zeros(n)
            w_ = s[m_] * k[m_]
            ea = Dl['apt'] * w_ / w_.sum()
            assert Dl['apt'] >= 3 * m_.sum(), (Dl['apt'], m_.sum())
            fx = np.zeros(len(w_), bool)
            for _ in range(1000):
                low = (ea < 3 - 1e-12) & ~fx
                if not low.any():
                    break
                fx |= low
                ea = np.where(fx, 3.0, (Dl['apt'] - 3.0 * fx.sum()) * w_ / w_[~fx].sum())
            top['apt_floored'] = int(fx.sum())
            e[m_] = ea
            idx = order_fill[m_[order_fill]]
            u[idx] = sys_round(e, idx)
            E_[m_] = e[m_]
            assert (u[m_] >= 3).all(), int((u[m_] < 3).sum())
        m_ = T == 'CH'
        e = np.zeros(n)
        capf = np.maximum(KH * stx - shop, 0)
        capw = np.maximum(KH * np.round(stx) - shop, 0)
        cap = capw
        e[m_], top['CH'] = expected(Dl['CH'], s[m_], cap[m_], cap[m_] * ar[m_] / KH[m_] + 1e-09)
        idx = order_fill[m_[order_fill]]
        u[idx] = sys_round(e, idx)
        E_[m_] = e[m_]
        if top['CH']:
            ov_ = m_ & (u > cap)
            top['adopted_over'] = (int(ov_.sum()), int((u - cap)[ov_].sum()))
            e_ad = e.copy()
            u_ad = u.copy()
            top['u_adopted'] = u_ad
            ec = expected_capped(Dl['CH'], s[m_], cap[m_], cap[m_] * ar[m_] / KH[m_] + 1e-09)
            assert ec is not None, 'house capacity < census houses (what yields = parked)'
            e[m_] = ec
            u[idx] = sys_round(e, idx)
            E_[m_] = e[m_]
            top['vs_adopted'] = dict(moved_e=float(np.abs(e - e_ad)[m_].sum() / 2), moved_u=int(np.abs(u - u_ad)[m_].sum() // 2), no_home_adopted=int((m_ & (u_ad == 0)).sum()))
        assert (u[m_] <= cap[m_]).all(), int((u[m_] > cap[m_]).sum())
        ov = m_ & (u > cap)
        top['over'] = (int(ov.sum()), int((u - cap)[ov].sum()), int((m_ & (u == cap) & (u > 0)).sum()))
        top['room'] = float((s[m_] * cap[m_]).sum())
        top['room_unw'] = float(cap[m_].sum())
        top['room_split'] = {lab: (float((s * capf)[m_ & hm].sum()), float((s * capw)[m_ & hm].sum())) for lab, hm in (('measured', hgt), ('no height', ~hgt))}
        return (u, top, E_)

    def transfer(Tpre, shop, T1, ST1):
        """last resort when house capacity stays below the census houses with no shop floors left: X census house homes go to the
        apartment count and apartment buildings are re-picked for flats + X (X = smallest whole number that gives room)"""

        def capof(Tt, stx):
            return int(np.maximum(KH * np.round(stx) - shop, 0)[Tt == 'CH'].sum())
        c0 = capof(T1, ST1)
        info = dict(cap0=c0, short0=Dint['CH'] - c0, X=0, it=0, apt0=int((T1 == 'apt').sum()))
        if info['short0'] <= 0:
            return (T1, ST1, Dint, info)
        X = info['short0']
        caps = []
        for it in range(1, 500):
            Tt, _ = pick_apt(Tpre, shop, S * (Dint['apt'] + X), D=Dint['apt'] + X)
            stx, _ = lim(Tt)
            c_ = capof(Tt, stx)
            caps.append(c_)
            short = Dint['CH'] - X - c_
            if short <= 0:
                break
            X += short
        else:
            raise AssertionError('transfer did not converge')
        Dl = dict(Dint)
        Dl['CH'] -= X
        Dl['apt'] += X
        assert sum(Dl.values()) == sum(Dint.values())
        info.update(X=X, it=it, cap1=c_, apt1=int((Tt == 'apt').sum()), caps=caps, pk=dict(PK))
        return (Tt, stx, Dl, info)
    # plan step house room under the 3-storey hold below the census house homes
    T_keep_, Dint_keep_ = T, Dint
    XP_ = None
    HOLD[0] = True
    STh_, _ = lim(T)
    HOLD[0] = False
    capH_ = int((KH * np.round(STh_))[T == 'CH'].sum())
    if capH_ < Dint['CH']:
        if Z6 is not None and Z6['k'] > 0:  # under the shanty rule no transfer -> fewer shacks; with no shack, the house-short rule
            raise ShackShort(('plan step', capH_, Dint['CH']))
        if float(TG.loc[iso, 'n_urban']) == 0:
            raise AssertionError(('zone: rural house room short in the plan step (rural rule: homes without a place, flagged; not coded)', capH_, Dint['CH']))
        pk_ = dict(PK)
        HOLD[0] = True
        T, _stx_, Dint, XP_ = transfer(T, zero, T, STh_)
        HOLD[0] = False
        PK.clear()
        PK.update(pk_)
    u_plan, top0, e_plan = fill(T, zero)
    assert u_plan.sum() == int(U), (u_plan.sum(), U)
    LI0 = LIp = None
    STL0 = None
    STL0, LI0 = lim(T)
    u_plan, top0, e_plan = fill(T, zero, STL0)
    assert u_plan.sum() == int(U), (u_plan.sum(), U)
    CL4 = np.array(['PS', 'CH', 'AV0', 'MK'])
    Q4 = np.column_stack([qPS, qCH, qAV, qMK])
    Q4b = np.column_stack([qPS, qCH, qAV * (1 - p3), qMK])
    Q4b = Q4b / Q4b.sum(1, keepdims=True)
    lik4 = CL4[Q4.argmax(1)]

    def type_nohome(Tt, u, shf=None):
        """buildings with no home keep a class of the model: whole counts by largest remainder of the summed class shares, greedy by
        share (ties source, id); a building >= 12 m cannot be a house; a shop building cannot be AV or makeshift"""
        Tt = Tt.copy()
        z = np.where((u == 0) & (Tt == 'CH'))[0]
        assert not ((u == 0) & ~np.isin(Tt, ['CH', 'PS', 'ANX']) & ~SHK_).any()  # shacks keep makeshift
        info = dict(n=len(z), ps_shop_only=int(((u == 0) & (Tt == 'PS')).sum()))
        if len(z) == 0:
            return (Tt, info)
        tgt = largest_remainder(Q4[z].sum(0), len(z))
        alt = largest_remainder(Q4b[z].sum(0), len(z))
        cnt = np.zeros(4, int)
        lab = np.full(len(z), -1)
        shr = shf[z] & ~tall[z] if shf is not None else np.zeros(len(z), bool)
        kk = Q4[z].ravel()
        ii = np.repeat(np.arange(len(z)), 4)
        cc = np.tile(np.arange(4), len(z))
        for j in np.lexsort((np.repeat(tierank[z], 4), -kk)):
            a, c = (ii[j], cc[j])
            if lab[a] < 0 and cnt[c] < tgt[c] and (not (c == 1 and tall[z[a]])) and (not (shr[a] and c in (2, 3))):
                lab[a] = c
                cnt[c] += 1
        left = np.where(lab < 0)[0]
        for a in left:
            qa = Q4[z[a]].copy()
            if tall[z[a]]:
                qa[1] = -1.0
            if shr[a]:
                qa[2] = qa[3] = -1.0
            c = int(qa.argmax())
            lab[a] = c
            cnt[c] += 1
        Tt[z] = CL4[lab]
        info.update(target=dict(zip(CL4.tolist(), tgt.tolist())), final=dict(zip(CL4.tolist(), cnt.tolist())), shift_12m=len(left), left_tall=int(tall[z[left]].sum()), alt_apt_excluded=dict(zip(CL4.tolist(), alt.tolist())), against_likely=int((CL4[lab] != lik4[z]).sum()), tall=int(tall[z].sum()), tall_by_type={k: int((tall[z] & (CL4[lab] == k)).sum()) for k in CL4.tolist()})
        if shf is not None:
            info.update(shop_restricted=int(shr.sum()), shop_12m_collision=int((shf[z] & tall[z]).sum()), shop_12m_collision_av0mk=int((shf[z] & tall[z] & np.isin(CL4[lab], ['AV0', 'MK'])).sum()))
        return (Tt, info)
    T_fin, nh0 = type_nohome(T, u_plan)
    tall_check(T_fin, zero, 'PLAN')
    ST_plan, LIp = lim(T_fin)
    HOLD[0] = True
    STL0, LI0 = lim(T)
    cap0_ = int((KH * np.round(STL0))[T == 'CH'].sum())
    assert cap0_ >= Dint['CH'], ('plan needs a transfer', cap0_, Dint['CH'])
    u_plan, top0, e_plan = fill(T, zero, STL0)
    assert u_plan.sum() == int(U), (u_plan.sum(), U)
    T_fin, nh0 = type_nohome(T, u_plan)
    tall_check(T_fin, zero, 'PLAN')
    ST_plan, LIp = lim(T_fin)
    assert not ((T_fin == 'CH') & ~tall & (np.round(ST_plan) >= 4)).any()
    T, Dint = T_keep_, Dint_keep_  # the shop step starts from the untransferred types and census split
    e_today = d.e.values.astype(float)
    assert abs(e_today.sum() + MASKE.get(iso, 0.0) - (U + (0 if Z6 is None else Z6['SH']))) < 1.0, (e_today.sum(), MASKE.get(iso))
    elig = np.isin(T, ['CH', 'apt', 'PS'])
    skip_tall = elig & tall & (np.maximum(st - 1, 0) * ar < 150.0)
    elig = elig & ~skip_tall
    Ns_ = min(Ns, int(elig.sum()))
    if PASS_B:
        with np.errstate(over='ignore'):
            KBS = HPOS.astype(np.uint64) * HASH_MUL
    RW_ = None
    if PASS_B and float(TG.loc[iso, 'n_urban']) == 0:
        from scipy.spatial import cKDTree as KDw_
        KBS0_ = KBS.copy()
        nbw_ = np.asarray(T != 'ANX', bool)
        cw_ = np.zeros(n)
        if nbw_.any():
            cw_ = KDw_(XYd_[nbw_]).query_ball_point(XYd_, 100.0, return_length=True).astype(float) - nbw_
        assert (cw_ >= 0).all()
        uw_ = ((KBS0_ >> np.uint64(12)).astype(np.float64) + 0.5) / 2.0 ** 52
        assert ((uw_ > 0) & (uw_ < 1)).all()
        ow_ = np.lexsort((tierank, KBS0_, uw_ / (cw_ + 1.0)))
        KBS = np.empty(n, np.uint64)
        KBS[ow_] = np.arange(n, dtype=np.uint64)
        RW_ = dict(rule="rural shop floors by the fixed number weighted by outlines within 100 m (key u / (outlines + 1); sequential Poisson sampling)",
                   radius_m=100.0, outlines_counted=int(nbw_.sum()), eligible=int(elig.sum()))

    def place_neutral(Nx=None):
        Nx = Ns_ if Nx is None else Nx
        if PASS_B:
            ix = np.where(elig)[0]
            ix = ix[np.lexsort((tierank[ix], KBS[ix]))]
            sh = np.zeros(n)
            sh[ix[:Nx]] = 1
            assert int(sh.sum()) == Nx, (sh.sum(), Nx)
            return sh
        ix = np.where(elig)[0]
        ix = ix[np.lexsort((tierank[ix], HPOS[ix]))]
        M = len(ix)
        j = np.arange(M)
        pick = np.floor(Nx * (j + 1) / M + 0.5) - np.floor(Nx * j / M + 0.5) > 0
        sh = np.zeros(n)
        sh[ix[pick]] = 1
        assert int(sh.sum()) == Nx, (sh.sum(), Nx)
        return sh
    res = {}
    bname = 'neutral'
    HOLD[0] = True

    def prefill(sh):
        T2 = T.copy()
        ps_only = (T2 == 'PS') & (sh > 0) & (np.round(st) <= 1)
        r = int(ps_only.sum())
        if r:
            fr = np.where((T2 == 'CH') & (sh == 0))[0]
            fr = fr[np.lexsort((tierank[fr], -keys['PS'][fr]))]
            T2[fr[:r]] = 'PS'
        retyped = 0
        bad = (T2 == 'apt') & (np.maximum(st - sh, 0) * ar / S < 3)
        bad &= ~(tall & (np.maximum(st - sh, 0) * ar >= 150.0))
        retyped = int(bad.sum())
        T2[bad] = 'CH'
        assert not (bad & tall).any(), int((bad & tall).sum())
        T2pre = T2.copy()
        T2, kadd = pick_apt(T2, sh, S * Dint['apt'])
        STL2, LI2 = lim(T2)
        return (T2, T2pre, kadd, STL2, LI2, r, retyped)
    sh = place_neutral()
    T2, T2pre, kadd, STL2, LI2, r, retyped = prefill(sh)
    Dl2, XF2, NS2 = (Dint, None, None)
    if HOLD[0]:

        def capof(Tt, stx, shx, kh=None):
            return int(np.maximum((KH if kh is None else kh) * np.round(stx) - shx, 0)[Tt == 'CH'].sum())
        Nx = Ns_
        trail = []
        for it in range(1, 200):
            shx = place_neutral(Nx)
            px = prefill(shx)
            c_ = capof(px[0], px[3], shx)
            short = fl_move(px[0], Dint)['CH'] - c_
            trail.append((Nx, c_, short))
            if it == 1:
                c1_ = capof(px[0], px[3], shx, np.ones(n))
            if short <= 0 or Nx == 0:
                break
            Nx = max(Nx - short, 0)
        else:
            raise AssertionError('shop-count search did not converge')
        sh = shx
        T2, T2pre, kadd, STL2, LI2, r, retyped = px
        NS2 = dict(N=Ns_, N1=Nx, it=it, trail=trail, slack=-short, cap=c_, cap1_at_N=c1_)
        if short > 0:
            if Z6 is not None and Z6['k'] > 0:  # under the shanty rule no transfer -> fewer shacks; with no shack, the house-short rule
                raise ShackShort(('shop step', NS2))
            assert Nx == 0, NS2
            if float(TG.loc[iso, 'n_urban']) == 0:
                raise AssertionError(('zone: rural house room short after the shop count reached 0 (rural rule: homes without a place, flagged; not coded)', NS2))
            T2, STL2, Dl2, XF2 = transfer(T2pre, sh, T2, STL2)
            LI2 = lim(T2)[1]
    if PASS_B and bname == 'neutral':
        sN_ = place_neutral(Ns_) > 0
        s1_ = sh > 0
        assert (s1_ <= sN_).all() and (s1_ <= elig).all()
        if 0 < int(s1_.sum()) < int(elig.sum()):
            assert KBS[s1_].max() <= KBS[elig & ~s1_].min()
        SHP[iso] = dict(sh0=s1_.copy(), N=int(Ns_), N1=int(s1_.sum()), elig=elig.copy())
        if RW_ is not None:  # how far the weighted pick moved from the unweighted one (same N1)
            ie_ = np.where(elig)[0]
            p0_ = ie_[np.lexsort((tierank[ie_], KBS0_[ie_]))][:int(s1_.sum())]
            RW_.update(N=int(Ns_), N1=int(s1_.sum()), same_as_unweighted=int(s1_[p0_].sum()),
                       median_outlines_100m_shop=float(np.median(cw_[s1_])) if s1_.any() else None,
                       median_outlines_100m_eligible=float(np.median(cw_[elig])) if elig.any() else None)
    Dm_ = fl_move(T2, Dl2)
    FLM[bname] = Dl2['apt'] - Dm_['apt']
    Dl2 = Dm_
    u2, top2, e2 = fill(T2, sh, STL2, Dl2)
    assert u2.sum() == int(U), (u2.sum(), U)
    T2f, nh2 = type_nohome(T2, u2, sh > 0)
    tc2 = tall_check(T2f, sh, bname, Dl2['apt'])
    shop_bad = int(((sh > 0) & (u2 == 0) & np.isin(T2f, ['AV0', 'MK'])).sum())
    assert int(((sh > 0) & ~np.isin(T2f, ['CH', 'apt', 'PS'])).sum()) == nh2.get('shop_12m_collision_av0mk', 0), (int(((sh > 0) & ~np.isin(T2f, ['CH', 'apt', 'PS'])).sum()), nh2)
    ST2, LI2f = lim(T2f)
    assert XF2 is None and (Dl2 is Dint or FLM.get(bname, 0) > 0) or NS2['N1'] == 0
    assert not ((T2f == 'CH') & ~tall & (np.round(ST2) >= 4)).any()
    res[bname] = dict(ns=NS2, xf=XF2, Dl=Dl2, T=T2f, u=u2, e=e2, sh=sh, ps_only=r, kadd=kadd, retyped=retyped, top=top2, on_empty=int(((sh > 0) & (u_plan == 0)).sum()), st=ST2, li=LI2, lif=LI2f, Tfill=T2.copy(), stfill=STL2, nh=nh2, tc=tc2, shop_bad=shop_bad, released=PK.get('released', 0))

    likely = np.array(['PS', 'CH', 'AV', 'MK'])[d[['qPS', 'qCH', 'qAV', 'qMK']].values.argmax(1)]
    Ttoday = np.where(likely == 'AV', np.where(p3 >= 0.5, 'apt', 'villa'), likely).astype(object)

    sv = pd.DataFrame(dict(iso=iso, source=d.source.values, id=d.id.values, type_today_ref=Ttoday, u_today=d.units.values, e_today=e_today, type_plan=T_fin, u_plan=u_plan, e_plan=e_plan))
    sv['storeys_used'] = st
    sv['storeys_spread'] = spread
    sv['storeys_height_cut'] = HCUT
    sv['storeys_cut_11m'] = HC11
    sv['villa_district_key'] = VNB
    sv['annex'] = ANX
    sv['villa_barred'] = BAR
    sv['storeys_plan'] = ST_plan
    sv['houses_per_shape'] = KH.astype(int)
    for bname, R_ in res.items():
        tag = bname.split()[0]
        sv[f'type_shops_{tag}'] = R_['T']
        sv[f'shop_{tag}'] = R_['sh'].astype(int)
        sv[f'u_shops_{tag}'] = R_['u']
        sv[f'e_shops_{tag}'] = R_['e']
        sv[f'storeys_shops_{tag}'] = R_['st']
    if PASS_B:
        for c_ in [c for c in sv.columns if c.startswith('type_') and c != 'type_today_ref']:
            sv[c_] = sv[c_].where(sv[c_] != 'ANX', 'NR')
        sv['nr_reason'] = np.where(ANX, 3, 0).astype(int)
        if PASS_B:
            sv['storeys_villa_district_cut'] = VCUT
            sv['villa_district'] = VDIST
    if HGT is not None:
        assert ((d.source + '|' + d.id).values == HGT['key']).all()
        hu_ = d.gba_height_m.values.astype(float)
        sv['height_used_m'] = hu_
        sv['height_raster_swapped'] = HGT['sw']
        TWS_ = HGT.get('tower')  # label of the sourced tower heights, set below
        sv['height_source'] = np.where(HGT['sw'], 'GBA height raster (no GBA outline)', np.where(np.isfinite(hu_) & (hu_ >= 3.0), 'GBA outline', np.where(np.isfinite(hu_), 'GBA outline under 3 m (storey rule)', 'none (storey rule)')))
        if TWS_ is not None and TWS_.any():
            sv['height_source'] = np.where(TWS_, 'tall-buildings list (sourced height)', sv['height_source'].values.astype(object))
    if PASS_B:
        import io as iox_
        fx_ = pd.Series(np.arange(n), index=(d.source + '|' + d.id).values).reindex((FR.source + '|' + FR.id).values).values
        kf_ = ~np.isnan(fx_)
        fi_ = fx_[kf_].astype(int)
        su_ = np.full(len(FR), np.nan)
        hup_ = np.full(len(FR), np.nan)
        su_[kf_] = sv.storeys_used.values.astype(float)[fi_]
        hup_[kf_] = sv.height_used_m.values.astype(float)[fi_]
        PC_ = PI.tall_pieces(FR[['source', 'id', 'area_m2', 'smod', 'geometry']], kf_, su_, hup_)
        jn_ = PC_[PC_['join'].astype(int).values == 1]
        kpc_ = (d.source + '|' + d.id).values
        ip = np.isin(kpc_, (jn_.source + '|' + jn_.id).values)
        ih = np.isin(kpc_, (jn_.host_source + '|' + jn_.host_id).values)
        assert int(ip.sum()) == len(jn_) and (not (ip & ih).any())
        nrrp = sv.nr_reason.values.astype(int)
        recp = np.zeros(n, bool)
        PINFO = {}
        ZPC_ = {}  # joined tall pieces and their homes by type, both steps
        for tg_, ct_, cu_ in (('plan', 'type_plan', 'u_plan'), ('shop case', 'type_shops_neutral', 'u_shops_neutral')):
            t_ = sv[ct_].values.astype(str)
            u_ = sv[cu_].values.astype(int)
            ZPC_[tg_] = {str(k): [int((ip & (t_ == k)).sum()), int(u_[ip & (t_ == k)].sum())] for k in np.unique(t_[ip])}
        # a joined tall piece holding villa / earthen-stone / other non-house, non-makeshift homes in either step
        # (= the release stop at the piece step) is un-joined: it stays its own building with its homes, flagged 'tall_piece_kept';
        # house and makeshift pieces go through the release piece step unchanged
        kept_ = np.zeros(n, bool)
        for ct_, cu_ in (('type_plan', 'u_plan'), ('type_shops_neutral', 'u_shops_neutral')):
            kept_ |= ip & ~np.isin(sv[ct_].values.astype(str), ['CH', 'MK']) & (sv[cu_].values.astype(int) > 0)
        KEPT_ = sorted(set(kpc_[kept_].tolist()))
        ZKP_ = {}
        for tg_, ct_, cu_ in (('plan', 'type_plan', 'u_plan'), ('shop case', 'type_shops_neutral', 'u_shops_neutral')):
            t_ = sv[ct_].values.astype(str)
            u_ = sv[cu_].values.astype(int)
            ZKP_[tg_] = {str(k): [int((kept_ & (t_ == k)).sum()), int(u_[kept_ & (t_ == k)].sum())] for k in np.unique(t_[kept_])}
        if kept_.any():
            jn_ = jn_[~np.isin((jn_.source + '|' + jn_.id).values, kpc_[kept_])]
            ip = np.isin(kpc_, (jn_.source + '|' + jn_.id).values)
            ih = np.isin(kpc_, (jn_.host_source + '|' + jn_.host_id).values)
            assert int(ip.sum()) == len(jn_) and (not (ip & ih).any()) and (not (ip & kept_).any()) and int(kept_.sum()) == len(KEPT_)
        for tag, ct, cu, ce, cs, csh, Tint in (('plan', 'type_plan', 'u_plan', 'e_plan', 'storeys_plan', None, T_fin), ('shop case', 'type_shops_neutral', 'u_shops_neutral', 'e_shops_neutral', 'storeys_shops_neutral', 'shop_neutral', res['neutral']['T'])):
            Tt = sv[ct].values.astype(object).copy()
            u = sv[cu].values.astype(int).copy()
            u0 = u.copy()
            e = sv[ce].values.astype(float).copy()
            stv = sv[cs].values.astype(float).copy()
            shv = sv[csh].values.astype(int).copy() if csh else np.zeros(n, int)
            lo_, li_ = lim(Tint)
            assert np.array_equal(lo_, stv), tag
            tp = set(Tt[ip & (u > 0)])
            assert tp <= {'CH', 'MK'}, (tag, tp)
            HC = int(u[ip & (Tt == 'CH')].sum())
            HM = int(u[ip & (Tt == 'MK')].sum())
            u[ip] = 0
            rc = (Tt == 'CH') & ~ip & ~ih
            cap = np.maximum(KH * np.round(stv) - shv, 0).astype(int)
            assert (u[rc] <= cap[rc]).all(), tag
            room = np.where(rc, cap - u, 0)
            room0 = int(room.sum())
            short = HC - room0
            thin = np.zeros(n, bool)
            pool = 0
            unp = 0
            if short > 0 and csh is not None:
                cand = np.where(rc & (shv > 0) & (KH * np.round(stv) >= 1))[0]
                cand = cand[np.lexsort((tierank[cand], KBS[cand] if PASS_B else HPOS[cand]))]
                pool = len(cand)
                jj = np.arange(pool)
                kpc = min(short, pool)
                if kpc > 0:
                    pick = jj >= pool - kpc if PASS_B else np.floor(kpc * (jj + 1) / pool + 0.5) - np.floor(kpc * jj / pool + 0.5) > 0
                    assert int(pick.sum()) == kpc
                    thin[cand[pick]] = True
                    shv[thin] = 0
                    cap = np.maximum(KH * np.round(stv) - shv, 0).astype(int)
                    room = np.where(rc, cap - u, 0)
                    assert int(room.sum()) == room0 + kpc
            unp = max(HC - int(room.sum()), 0)
            HCp = HC - unp
            add = np.zeros(n, int)
            ea = np.zeros(n)
            if HCp > 0:
                el = room > 0
                w = np.where(el, s * cap + 1e-12 * room, 0.0)
                fx = np.zeros(n, bool)
                for _ in range(100000):
                    fr_ = el & ~fx
                    R_ = HCp - room[fx].sum()
                    ws = w[fr_].sum()
                    ea = np.where(fx, room, np.where(fr_, R_ * w / ws, 0.0)).astype(float)
                    nw = fr_ & (ea > room + 1e-12)
                    if not nw.any():
                        break
                    fx |= nw
                else:
                    raise AssertionError('placement loop')
                assert abs(ea.sum() - HCp) < 1e-06 and (ea <= room + 1e-09).all()
                ixp = order_fill[el[order_fill]]
                add[ixp] = sys_round(ea, ixp)
                assert int(add.sum()) == HCp and (add >= 0).all() and (add <= room).all()
            u = u + add
            e = e + add
            newmk = np.zeros(n, bool)
            unpm = 0
            if HM > 0:
                cm = np.where((u == 0) & (shv == 0) & np.isin(Tt, ['CH', 'AV0', 'PS']) & ~ip & ~ih & (nrrp == 0) & ~thin)[0]
                cm = cm[np.lexsort((tierank[cm], -(qMK[cm] * s[cm])))]
                unpm = max(HM - len(cm), 0)
                nm = cm[:HM]
                newmk[nm] = True
                c_ = li_['ceil'].get('MK', (np.nan, 0))[0]
                v_ = st[nm].copy()
                v_ = np.where(spread[nm] & np.isfinite(c_) & (v_ > c_), c_, v_)
                PINFO.setdefault('newmk_' + tag, []).extend([(str(Tt[i]), float(stv[i]), float(v_[k])) for k, i in enumerate(nm)])
                stv[nm] = v_
                Tt[nm] = 'MK'
                u[nm] = 1
                e[nm] = e[nm] + 1.0
            recp |= (add > 0) | newmk | thin
            PINFO[tag] = dict(HC=HC, HM=HM, unp_house=unp, unp_mk=unpm, room0=room0, short=max(short, 0), thin=int(thin.sum()), thin_pool=pool, thin_shoponly=int((thin & (u0 == 0)).sum()), thin_lived=int((thin & (u0 > 0)).sum()), recv=int((add > 0).sum()), add1=int((add == 1).sum()), add2=int((add >= 2).sum()), newmk=[f'{a} -> MK (storeys {b:.0f} -> {c:.0f})' for a, b, c in PINFO.get('newmk_' + tag, [])])
            dt_ = {c: sv[c].dtype for c in (ct, cu, ce, cs) + ((csh,) if csh else ())}
            sv[ct] = Tt
            sv[cu] = u
            sv[ce] = e
            sv[cs] = stv
            if csh:
                sv[csh] = shv
            for c, t_ in dt_.items():
                sv[c] = sv[c].astype(t_)
            if csh:
                Rnp = res['neutral']
                Tpc = np.array(Rnp['T'], dtype=object).copy()
                Tpc[newmk] = 'MK'
                Tpc[ip] = 'PC'
                Rnp['T'] = Tpc
                Rnp['u'] = u.copy()
                Rnp['sh'] = shv.astype(float)
                Rnp['st'] = stv.copy()
                Rnp['tc'] = dict(Rnp['tc'])
                Rnp['tc']['tall_city_house'] = int((tall_city & (Tpc == 'CH')).sum())
        PCS[iso] = dict(kp=set(kpc_[ip]), kh=set(kpc_[ih]), krec=set(kpc_[recp]), info=PINFO, ip=ip,
                        join=jn_[['source', 'id', 'host_source', 'host_id']].astype(str).reset_index(drop=True))
        sv = sv[~ip].reset_index(drop=True)
        if PASS_B:
            sv = pd.read_parquet(iox_.BytesIO(sv.to_parquet(index=False)))
            A0_h = sv.copy(deep=True)
            nh_ = len(sv)
            KHD = sv.houses_per_shape.fillna(1).values.astype(int)
            HLDP = ['CH', 'PS', 'MK', 'villa']
            SETSH = {}
            OFFH = {}
            for caseh, tch, uch, ech, sch, shch, hch, och in (('plan step', 'type_plan', 'u_plan', 'e_plan', 'storeys_plan', None, 'held3_plan', 'homes_off_plan'), ('shop case', 'type_shops_neutral', 'u_shops_neutral', 'e_shops_neutral', 'storeys_shops_neutral', 'shop_neutral', 'held3_shops', 'homes_off_shops')):
                assert sv[uch].notna().all() and sv[ech].notna().all()
                sth = sv[sch].values.astype(float).copy()
                tyh = sv[tch].values
                mh = np.isin(tyh, HLDP) & (np.round(sth) >= 4)
                SETSH[caseh] = mh
                uh = sv[uch].values.astype(int)
                if shch:
                    shoph0 = sv[shch].fillna(0).values.astype(int)
                    needh = np.where(mh, np.maximum(uh - (KHD * 3 - shoph0), 0), 0)
                    gaveh = np.minimum(needh, shoph0)
                    shoph = shoph0 - gaveh
                    sv[shch] = np.where(mh, shoph, sv[shch].values) if sv[shch].isna().any() else shoph.astype(sv[shch].dtype)
                    sv['shop_gave_way'] = gaveh
                else:
                    shoph = np.zeros(nh_, int)
                sv.loc[mh, sch] = 3.0
                roomh = KHD * 3 - shoph
                offh = np.where(mh, np.maximum(uh - roomh, 0), 0)
                sv[uch] = (uh - offh).astype(A0_h[uch].dtype)
                sv[ech] = sv[ech].values.astype(float) - offh
                sv[hch] = mh
                sv[och] = offh
                OFFH[caseh] = int(offh.sum())
                assert not (np.isin(sv[tch].values, HLDP) & (np.round(sv[sch].values.astype(float)) >= 4)).any(), (iso, caseh, 'house on 4+ storeys left')
                assert not (mh & (sv[uch].values > roomh)).any(), (iso, caseh, 'held building over its room')
            if 'shop_gave_way' not in sv.columns:
                sv['shop_gave_way'] = 0
            anyh = SETSH['plan step'] | SETSH['shop case']
            for chd in A0_h.columns:
                ah, bh = (A0_h[chd].values[~anyh], sv[chd].values[~anyh])
                assert bool(np.all(pd.isna(ah) & pd.isna(bh) | (ah == bh))), (iso, chd)
            chgh = [chd for chd in A0_h.columns if not (pd.isna(A0_h[chd].values[anyh]) & pd.isna(sv[chd].values[anyh]) | (A0_h[chd].values[anyh] == sv[chd].values[anyh])).all()]
            assert set(chgh) <= {'storeys_plan', 'storeys_shops_neutral', 'u_plan', 'e_plan', 'u_shops_neutral', 'e_shops_neutral', 'shop_neutral'}, (iso, chgh)
            for caseh, tch, uch in (('plan step', 'type_plan', 'u_plan'), ('shop case', 'type_shops_neutral', 'u_shops_neutral')):
                bh0 = A0_h.groupby(tch)[uch].sum()
                bh1 = sv.groupby(tch)[uch].sum()
                dh = (bh0 - bh1).astype(int)
                assert int(dh.sum()) == OFFH[caseh] and (dh.drop(HLDP, errors='ignore') == 0).all() and (int(bh0.get('apt', 0)) == int(bh1.get('apt', 0))), (iso, caseh, dh.to_dict())
            kph = np.where(~ip)[0]
            Rnp = res['neutral']
            stp_ = np.array(Rnp['st'], dtype=float).copy()
            stp_[kph] = sv.storeys_shops_neutral.values.astype(float)
            Rnp['st'] = stp_
            up_ = np.array(Rnp['u']).copy()
            up_[kph] = sv.u_shops_neutral.values
            Rnp['u'] = up_
            shp_ = np.array(Rnp['sh'], dtype=float).copy()
            shp_[kph] = sv.shop_neutral.fillna(0).values.astype(float)
            Rnp['sh'] = shp_
            # relabel after the fill. A building with no home typed makeshift on
            # 2+ final storeys (round) takes its most likely other model class (Q4; >= 12 m not a house, a shop building not AV0 or
            # makeshift). Only the type label changes: homes, storeys, shop floors and the step flags stay as placed.
            tyf_ = sv.type_shops_neutral.values.astype(object).copy()
            shf_ = sv.shop_neutral.fillna(0).values.astype(float)
            mr_ = (tyf_ == 'MK') & (sv.u_shops_neutral.values.astype(int) == 0) & (np.round(sv.storeys_shops_neutral.values.astype(float)) >= 2)
            rl_ = {}
            for j_ in np.flatnonzero(mr_):
                i_ = kph[j_]
                qa_ = np.array(Q4[i_], dtype=float).copy()
                qa_[3] = -1.0
                if tall[i_]:
                    qa_[1] = -1.0
                if shf_[j_] > 0:
                    qa_[2] = -1.0
                c_ = str(CL4[int(qa_.argmax())])
                tyf_[j_] = c_
                rl_[c_] = rl_.get(c_, 0) + 1
            sv['type_shops_neutral'] = tyf_
            P20_ = dict(relabelled=int(mr_.sum()), to=rl_)
    side = dict(census_units=int(U) + (0 if Z6 is None else Z6['SH']), census_villa=int(DintC['villa']), census_apt=int(DintC['apt']), flats_to_houses=int(FLM['plan']))
    ns_, xf_ = res['neutral']['ns'], res['neutral']['xf']
    xk_ = ('X', 'cap0', 'short0', 'it', 'cap1', 'apt0', 'apt1')
    side.update(z_plan_transfer=None if XP_ is None else {k: int(XP_[k]) for k in xk_ if k in XP_},
                z_shop_count=None if ns_ is None else dict(N=int(ns_['N']), N1=int(ns_['N1'])),
                z_shop_transfer=None if xf_ is None else {k: int(xf_[k]) for k in xk_ if k in xf_},
                z_census_house_homes=int(Dint['CH']))
    if PASS_B:
        side['z_piece_homes_by_type'] = ZPC_
    if PASS_B:
        side.update(homes_off=int(OFFH['shop case']), homes_off_pieces=int(PCS[iso]['info']['shop case']['unp_house'] + PCS[iso]['info']['shop case']['unp_mk']))
        side['_pieces'] = PCS[iso]['join']
        side['_kept_pieces'] = KEPT_
        side['z_kept_pieces'] = dict(n=len(KEPT_), **ZKP_)
        side['z_p20_relabel'] = P20_
        if OSMI_ is not None:
            side['_osm_keys'] = OSMI_.pop('keys')
            side['z_osm_storeys'] = OSMI_
        if TALLP_ is not None or iso in TALLI:
            side['z_tall'] = dict(TALLI.get(iso, {}), placement=TALLP_)
            if TALLP_ is not None:
                side['_tall_keys'] = [str(k) for k in HGT['key'][HGT['tower']]]
    if RW_ is not None:
        side['z_rural_shop_w'] = RW_
    return (sv, side)


NAMES = dict(type_today_ref='pre_type', u_today='pre_homes', e_today='pre_homes_expected',
             type_plan='step1_type', u_plan='step1_homes', e_plan='step1_homes_expected', storeys_plan='step1_storeys',
             held3_plan='step1_held_to_3', homes_off_plan='step1_homes_without_place',
             storeys_used='storeys_dealt', storeys_spread='storeys_from_mix', storeys_height_cut='storeys_cut_height',
             villa_district_key='villa_district_share', houses_per_shape='houses_per_outline',
             type_shops_neutral='type', shop_neutral='shop_floor', u_shops_neutral='homes', e_shops_neutral='homes_expected',
             storeys_shops_neutral='storeys', nr_reason='nonres_reason', storeys_villa_district_cut='storeys_cut_villa_district',
             height_used_m='height_m', height_raster_swapped='height_from_raster',
             held3_shops='held_to_3', homes_off_shops='homes_without_place', shop_gave_way='shop_floor_gave_way')
PUBLIC = ['iso', 'source', 'id', 'type', 'homes', 'storeys', 'shop_floor', 'height_m', 'height_source', 'nonres_reason', 'annex',
          'villa_district', 'held_to_3', 'homes_without_place', 'shop_floor_gave_way', 'houses_per_outline', 'flag_list']


def building_flags(P, FR):
    """flag list per placed building (';'-joined, sorted; None = no flag): small_villa_outside / small_villa_inside = villa with footprint
    < 80 m2 (UTM 30N area) outside / inside a villa district; mk_in_district = makeshift in a villa district; side_building = outline
    < 100 m2 within 3 m of a villa at least twice its area, holding homes, not a villa"""
    import geopandas as gpd
    G = FR[['source', 'id', 'geometry']].copy()
    G = gpd.GeoDataFrame(G, geometry='geometry')
    G = (G.set_crs(4326, allow_override=True) if G.crs is None else G).to_crs(32630)
    k = (P.source.astype(str) + '|' + P.id.astype(str)).values
    g = G.set_index(G.source.astype(str) + '|' + G.id.astype(str)).reindex(k)
    assert g.geometry.notna().all()
    gm = g.geometry.values
    ga = shapely.area(gm)
    t = P.type_shops_neutral.values.astype(str)
    u = P.u_shops_neutral.values.astype(int)
    vd = P.villa_district.values.astype(bool)
    v = t == 'villa'
    sm = np.where(ga < 100.0)[0]
    pr = shapely.STRtree(gm).query(gm[sm], predicate='dwithin', distance=3.0)
    pi = sm[pr[0]]
    pj = pr[1]
    ok = (pi != pj) & (ga[pj] >= 2.0 * ga[pi]) & v[pj]
    side = np.zeros(len(P), bool)
    side[np.unique(pi[ok])] = True
    side &= (u > 0) & ~v
    out = [[] for _ in range(len(P))]
    for fl, m in (('small_villa_outside', v & (ga < 80) & ~vd), ('small_villa_inside', v & (ga < 80) & vd), ('mk_in_district', (t == 'MK') & vd), ('side_building', side)):
        for j in np.where(m)[0]:
            out[j].append(fl)
    return pd.Series([';'.join(sorted(x)) if x else None for x in out], index=P.index, dtype=object)


SUMMARY = dict(census_units='census_homes', census_villa='census_villa_homes', census_apt='census_apartment_homes',
               flats_to_houses='census_flats_moved_to_houses', homes_off='homes_without_place', homes_off_pieces='homes_without_place_pieces',
               units='homes_placed', cap='apartment_cap',
               z_plan_transfer='zone_plan_houses_to_apartments', z_shop_count='zone_shop_floors_N_to_N1',
               z_shop_transfer='zone_shop_step_houses_to_apartments', z_census_house_homes='zone_census_house_homes',
               z_piece_homes_by_type='zone_piece_pieces_homes_by_type', z_kept_pieces='zone_tall_pieces_kept',
               z_min50='zone_apartment_min_50m2', z_shanty='zone_shanty_rule', z_rural_shop_w='zone_rural_shop_rule_w', z_p20_relabel='zone_p20_mk_2plus_relabelled', z_osm_storeys='zone_osm_storeys_override', z_tall='zone_tall_buildings_override', z_min_area='zone_min_area_cut', z_min50_hard='zone_apartment_min_50m2_hard')


def run(iso, od, smax=150.0, all_columns=False):
    """pass A, pass B, the apartment cap, the flag list; writes placement_<iso>.parquet (+ pass A / pass B before the cap with
    all_columns), placement_<iso>_pieces.parquet (joined tall pieces and their host) and placement_<iso>_summary.json"""
    os.makedirs(od, exist_ok=True)
    I = load(iso)
    SHANTY.pop(iso, None)
    if float(I['TG'].loc[iso, 'MK']) > 0:
        A, B, side = shanty_run(iso, I)    # the shanty rule in every commune with census makeshift homes
    else:
        try:
            A, _ = place(iso, I, False)
            B, side = place(iso, I, True, A)
        except PickShort:  # the shanty rule, only where the release's joint pick cannot reach its counts
            A, B, side = shanty_run(iso, I)
    shk_ = side.pop('_shk', None)
    pieces = side.pop('_pieces')
    kept_ = side.pop('_kept_pieces', [])
    osk_ = side.pop('_osm_keys', [])
    tlk_ = side.pop('_tall_keys', [])
    side['units'] = int(B.u_shops_neutral.sum())
    assert side['units'] + side['homes_off'] + side['homes_off_pieces'] + (side['z_shanty']['shanty_homes_not_placed'] if 'z_shanty' in side else 0) == side['census_units']
    C = B
    if smax > 0:
        ar_ = I['X'].set_index(I['X'].source + '|' + I['X'].id).area_m2.reindex((B.source.astype(str) + '|' + B.id.astype(str)).values).values
        assert np.isfinite(ar_).all()
        un_, cap_ = apartment_cap(B.type_shops_neutral.values, B.u_shops_neutral.values, B.storeys_shops_neutral.values, B.shop_neutral.values, ar_, smax)
        C = B.copy()
        C['u_shops_neutral'] = un_.astype(B.u_shops_neutral.dtype)
        side['cap'] = cap_
        # at most one home per 50 m2 of apartment floor, applied like the 150 m2 cap
        un50_, c50_ = apartment_min_size(B.type_shops_neutral.values, un_, B.storeys_shops_neutral.values, B.shop_neutral.values, ar_, smax, 50.0)
        C['u_shops_neutral'] = un50_.astype(B.u_shops_neutral.dtype)
        side['z_min50'] = c50_
        if MIN50_HARD:  # hard 50 m2 minimum (blocks at their maximum, the rest to house room, then not placed)
            unh_, offh_, h50_ = apartment_min_hard(B.type_shops_neutral.values, un50_, B.storeys_shops_neutral.values, B.shop_neutral.values, ar_,
                                                   B.houses_per_shape.fillna(1).values, 50.0)
            side['z_min50_hard'] = h50_
            if h50_['applied']:
                C['u_shops_neutral'] = unh_.astype(B.u_shops_neutral.dtype)
                C['homes_off_shops'] = (pd.Series(C['homes_off_shops'].values).fillna(0).astype(int).values + offh_).astype(int)
                side['units'] = int(C.u_shops_neutral.sum())
                side['homes_off'] = int(side['homes_off']) + int(h50_['not_placed'])
                assert side['units'] + side['homes_off'] + side['homes_off_pieces'] + (side['z_shanty']['shanty_homes_not_placed'] if 'z_shanty' in side else 0) == side['census_units']
    C = C.copy() if C is B else C
    C['flag_list'] = building_flags(C, I['FR'])
    if shk_:  # shacks flagged 'shack_no_home'
        kk_ = (C.source.astype(str) + '|' + C.id.astype(str)).values
        m_ = np.isin(kk_, shk_)
        assert int(m_.sum()) == len(shk_) and (C.u_shops_neutral.values[m_] == 0).all() and (C.type_shops_neutral.values[m_] == 'MK').all()
        fl_ = C['flag_list'].values.astype(object).copy()
        for j_ in np.where(m_)[0]:
            fl_[j_] = ';'.join(sorted(([] if pd.isna(fl_[j_]) else str(fl_[j_]).split(';')) + ['shack_no_home']))
        C['flag_list'] = pd.Series(fl_, index=C.index, dtype=object)
    if kept_:  # un-joined tall pieces flagged 'tall_piece_kept'
        kk_ = (C.source.astype(str) + '|' + C.id.astype(str)).values
        m_ = np.isin(kk_, kept_)
        assert int(m_.sum()) == len(kept_), (int(m_.sum()), len(kept_))
        fl_ = C['flag_list'].values.astype(object).copy()
        for j_ in np.where(m_)[0]:
            fl_[j_] = ';'.join(sorted(([] if pd.isna(fl_[j_]) else str(fl_[j_]).split(';')) + ['tall_piece_kept']))
        C['flag_list'] = pd.Series(fl_, index=C.index, dtype=object)
    if osk_:  # outlines whose storeys the OSM tag changed (dealt storeys, before typing), flagged 'osm_storeys_tag'
        kk_ = (C.source.astype(str) + '|' + C.id.astype(str)).values
        m_ = np.isin(kk_, osk_)
        side['z_osm_storeys']['flagged_in_output'] = int(m_.sum())
        fl_ = C['flag_list'].values.astype(object).copy()
        for j_ in np.where(m_)[0]:
            fl_[j_] = ';'.join(sorted(([] if pd.isna(fl_[j_]) else str(fl_[j_]).split(';')) + ['osm_storeys_tag']))
        C['flag_list'] = pd.Series(fl_, index=C.index, dtype=object)
    if tlk_:  # listed residential towers (sourced height, storeys 6), flagged 'tall_list_height'
        kk_ = (C.source.astype(str) + '|' + C.id.astype(str)).values
        m_ = np.isin(kk_, tlk_)
        side['z_tall']['flagged_in_output'] = int(m_.sum())
        fl_ = C['flag_list'].values.astype(object).copy()
        for j_ in np.where(m_)[0]:
            fl_[j_] = ';'.join(sorted(([] if pd.isna(fl_[j_]) else str(fl_[j_]).split(';')) + ['tall_list_height']))
        C['flag_list'] = pd.Series(fl_, index=C.index, dtype=object)
    C = C.rename(columns=NAMES)
    if all_columns:
        A.rename(columns=NAMES).to_parquet(os.path.join(od, f'placement_{iso}_passA.parquet'), index=False)
        B.rename(columns=NAMES).to_parquet(os.path.join(od, f'placement_{iso}_passB.parquet'), index=False)
        C.to_parquet(os.path.join(od, f'placement_{iso}.parquet'), index=False)
    else:
        C[PUBLIC].to_parquet(os.path.join(od, f'placement_{iso}.parquet'), index=False)
    pieces.to_parquet(os.path.join(od, f'placement_{iso}_pieces.parquet'), index=False)
    if MIN_AREA is not None:  # the new removals (not in the placement table) + their count in the summary
        z25_ = dict(SIZEI[iso])
        k25_ = z25_.pop('keys')
        pd.DataFrame({'source': [k.split('|', 1)[0] for k in k25_], 'id': [k.split('|', 1)[1] for k in k25_]}, dtype=str).to_parquet(
            os.path.join(od, f'placement_{iso}_cut_min_area.parquet'), index=False)
        side['z_min_area'] = z25_
    side = {SUMMARY[k]: v for k, v in side.items()}
    json.dump(side, open(os.path.join(od, f'placement_{iso}_summary.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    return C, side


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Place the census dwellings of one commune in its building outlines.')
    ap.add_argument('iso', help='commune code, e.g. MA-10-261-0719')
    ap.add_argument('--data', required=True, help='data folder (default file names) or a json of input key -> path')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--cap', type=float, default=150.0, help='apartment floor area per home, m2 (0 = no cap)')
    ap.add_argument('--all-columns', action='store_true', help='write every column, and pass A / pass B before the cap')
    a = ap.parse_args()
    set_data(a.data)
    run(a.iso, a.out, a.cap, a.all_columns)
