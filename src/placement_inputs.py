"""Inputs of the placement step (paper 4.3) computed from their sources: census dwelling types per commune, apartment size limit,
shop-floor pool, non-residential mask, building heights and joined pieces."""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------------------------------------------------------------
# Census villa and apartment dwellings per commune (RGPH 2024, HCP): urban table (type columns only) and douar table
# ---------------------------------------------------------------------------------------------------------------------------------
def commune_census_types(commune_shp, urban_xlsx, douar_xlsx):
    """Per commune (index ISO): name, u_villa, u_apt (urban dwellings = total x type share), r_villa, r_apt (rural households of the
    douars, by dwelling-type shares). Communes without a row get 0."""
    import geopandas as gpd
    G = gpd.read_file(commune_shp, columns=["ISO", "nom_fr"], ignore_geometry=True).drop_duplicates("ISO").set_index("ISO")
    key = {"-".join(i.split("-")[2:]): i for i in G.index}

    U = pd.read_excel(urban_xlsx, sheet_name=0, header=None, skiprows=5, dtype={0: str}, usecols=[0, 1, 2, 7, 8])
    U.columns = ["code", "name", "tot", "villa", "apt"]
    U = U[U.name.notna()].reset_index(drop=True)
    U["code"] = U.code.astype(str).str.replace(r"\.0$", "", regex=True)
    U = U[U.name.str.match(r"Commune ") | U.name.str.match(r"Arrondissement ")].copy()

    def uiso(code):
        for r in (1, 2):
            b = code[r:]
            if len(b) in (7, 8) and b[:3] + "-" + b[3:7] in key:
                return key[b[:3] + "-" + b[3:7]]
        return None

    U["iso"] = U.code.map(uiso)
    for c in ("tot", "villa", "apt"):
        U[c] = pd.to_numeric(U[c], errors="coerce")
    U = U[U.iso.notna() & U.tot.notna()].copy()
    U["u_villa"] = U.tot * U.villa / 100
    U["u_apt"] = U.tot * U.apt / 100
    UG = U.groupby("iso").agg(u_villa=("u_villa", "sum"), u_apt=("u_apt", "sum"))

    R = pd.read_excel(douar_xlsx, sheet_name=1, header=None, skiprows=4, dtype={0: str})
    R = R[R[0].astype(str).str.fullmatch(r"\d{11,13}")].copy()
    R[0] = R[0].str.zfill(13)
    for c in [8] + list(range(10, 18)):
        R[c] = pd.to_numeric(R[c], errors="coerce")
    R["iso"] = (R[0].str[:3] + "-" + R[0].str[3:7]).map(key)
    R = R[R.iso.notna() & (R[8] > 0)].copy()
    R["tot"] = R[list(range(10, 18))].fillna(0).sum(1)          # the 8 dwelling-type columns
    R = R[R.tot > 0].copy()
    sh = R[list(range(10, 18))].fillna(0)
    R["r_villa"] = sh[10] / R.tot * R[8]
    R["r_apt"] = sh[11] / R.tot * R[8]
    RG = R.groupby("iso").agg(r_villa=("r_villa", "sum"), r_apt=("r_apt", "sum"))

    K = pd.DataFrame(index=G.index)
    K["name"] = G.nom_fr
    K = K.join(UG).join(RG).fillna({"u_villa": 0, "u_apt": 0, "r_villa": 0, "r_apt": 0})
    return K


# ---------------------------------------------------------------------------------------------------------------------------------
# Apartment size per commune S (m2 of apartment floor per census apartment), from the commune-matched type model of the shares step
# ---------------------------------------------------------------------------------------------------------------------------------
def _bc(ci, w, m):
    return np.bincount(ci, weights=w, minlength=m)


def apartment_size_limit(rows, targets, villa_fit, census_types, maxit=5000):
    """rows: the shares step's rows, one per building (or window) in the order of that step, columns iso, W, qPS, qCH, qAV, qMK
    (class probabilities), st (expected storeys), area (m2), smod (GHS-SMOD class), p_3plus (P(3+ storeys)).
    targets: census targets per commune (index iso; PS, CH, AV, MK shares, n_rural, n_urban dwellings).
    villa_fit: villa parameters per commune (index iso; v_target, regime, f, g).
    census_types: commune_census_types().
    The class probabilities are re-matched to the census shares per commune with the villa parameters recomputed jointly
    (the villa share inside villa + apartment buildings held at the census villa share in urban cells); then
        S = expected apartment floor area (apartment buildings x storeys x outline area) / census apartments.
    Returns a frame (iso, census_apt, S), S to 0.001 m2 (NaN where the census has fewer than 0.5 apartments)."""
    W = rows.W.values.astype(float); st = rows.st.values.astype(float); area = rows.area.values.astype(float)
    p3 = rows.p_3plus.values.astype(float)
    urb = np.nan_to_num(rows.smod.values.astype(float), nan=-1.0) >= 21
    k = np.maximum(1.0, st * area / 80.0); logk = np.log(k); pi0 = 1.0 - p3
    dCH = np.where(urb, np.maximum(1.0, st), 1.0)
    q0 = np.stack([rows.qPS.values, rows.qCH.values, rows.qAV.values, rows.qMK.values], 1).astype(float)
    logq0 = np.log(np.maximum(q0, 1e-300))
    codes, uniq = pd.factorize(rows.iso.values)
    T4 = targets.reindex(uniq)[["PS", "CH", "AV", "MK"]].values.astype(float)
    assert np.isfinite(T4).all()
    units = (targets.n_rural.fillna(0) + targets.n_urban.fillna(0)).reindex(uniq).values.astype(float)
    VF = villa_fit.reindex(uniq)
    v_t = VF.v_target.values.astype(float); reg4 = VF.regime.fillna("h").values
    f4 = VF.f.fillna(1.0).values.astype(float); g4 = VF.g.fillna(0.0).values.astype(float)

    # commune matching (iterative proportional offsets) with the villa parameters recomputed (closed forms) each round
    ci0 = codes; cu, ci = np.unique(ci0, return_inverse=True); m = len(cu)
    w_, st_, k_, lk_, pi0_, p3_, u_, dch_ = W, st, k, logk, pi0, p3, urb, dCH
    z = logq0.copy(); Kp = np.exp(lk_)
    t = T4[cu]; v = v_t[cu]; reg = reg4[cu].copy(); f = f4[cu].copy(); gg_ = g4[cu].copy()
    a = np.zeros((m, 4))

    def state(reg, f, gg_):
        rr, ff, gq = reg[ci], f[ci], gg_[ci]
        pi = np.clip(np.where(rr == "f", ff * pi0_, np.where(rr == "g", pi0_ + gq * p3_, pi0_)), 0.0, 1.0)
        with np.errstate(divide="ignore"):
            lpi, l1pi = np.log(pi), np.log1p(-pi)
        logT = np.where(u_, np.logaddexp(lpi, l1pi), 0.0)
        pie = np.where(u_, np.exp(lpi - logT), 0.0)            # villa fraction inside villa + apartment buildings
        return pi, logT, pie

    for it in range(1, maxit + 1):
        pi, logT, pie = state(reg, f, gg_)
        zz = z + a[ci]; zz[:, 2] += logT; zz -= zz.max(1, keepdims=True); p = np.exp(zz); p /= p.sum(1, keepdims=True)
        dav = np.where(u_, pie + (1.0 - pie) * k_, np.maximum(1.0, st_))
        num = np.stack([_bc(ci, w_ * p[:, 0], m), _bc(ci, w_ * p[:, 1] * dch_, m), _bc(ci, w_ * p[:, 2] * dav, m), _bc(ci, w_ * p[:, 3], m)], 1)
        s = num / num.sum(1, keepdims=True); err = np.abs(s - t).max()
        uw = w_ * p[:, 2] * np.exp(-logT) * u_
        N0, Cs, Bs, Pp, Sw = (_bc(ci, x, m) for x in (uw * pi0_, uw * p3_ * Kp, uw * pi0_ * Kp, uw * p3_, uw))
        As = Bs + Cs
        with np.errstate(divide="ignore", invalid="ignore"):
            vh = N0 / (Cs + N0)
            rn = np.where(~np.isfinite(v) | (Sw <= 0), "h", np.where(vh >= v, "f", "g"))
            fn = np.where(rn == "f", np.clip(v * As / (N0 * (1 - v) + v * Bs), 0, 1), 1.0)
            gn = np.where(rn == "g", np.clip((v * (Cs + N0) - N0) / (Pp * (1 - v) + v * Cs), 0, 1), 0.0)
        fn = np.nan_to_num(fn, nan=1.0); gn = np.nan_to_num(gn, nan=0.0)
        dfg = max(np.abs(fn - f).max(), np.abs(gn - gg_).max(), float((rn != reg).sum()))
        reg, f, gg_ = rn, fn, gn
        if err < 1e-10 and dfg < 1e-11:
            break
        a += np.log(np.clip(t, 1e-300, None) / np.clip(s, 1e-300, None)); a -= a[:, :1]
    pi, logT, pie = state(reg, f, gg_)
    zz = z + a[ci]; zz[:, 2] += logT; zz -= zz.max(1, keepdims=True); p = np.exp(zz); p /= p.sum(1, keepdims=True)
    dav = np.where(u_, pie + (1.0 - pie) * k_, np.maximum(1.0, st_))
    num = np.stack([_bc(ci, w_ * p[:, 0], m), _bc(ci, w_ * p[:, 1] * dch_, m), _bc(ci, w_ * p[:, 2] * dav, m), _bc(ci, w_ * p[:, 3], m)], 1)
    assert np.abs(num / num.sum(1, keepdims=True) - t).max() < 1e-9 and it < maxit, "commune matching did not converge"

    # S per commune
    ab = W * p[:, 2] * (1 - pie)                                # expected apartment buildings per row
    F = np.bincount(codes, weights=ab * st * area, minlength=len(uniq))
    TIx = census_types.reindex(uniq)
    vil = (TIx.u_villa.fillna(0) + TIx.r_villa.fillna(0)).values; apt = (TIx.u_apt.fillna(0) + TIx.r_apt.fillna(0)).values
    with np.errstate(divide="ignore", invalid="ignore"):
        vsh = np.where(vil + apt > 0, vil / (vil + apt), 0.0)
    D = T4[:, 2] * units * (1 - vsh)                            # census apartments
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(D >= 0.5, F / D, np.nan)
    return pd.DataFrame(dict(iso=uniq, census_apt=D, S=S)).round(3)


# ---------------------------------------------------------------------------------------------------------------------------------
# Shop floors per commune N (HCP economic census CEE): for-profit premises x province share of them in residential quarters
# ---------------------------------------------------------------------------------------------------------------------------------
def shop_floor_pool(cee_communes_xlsx, cee_tabulations_xlsx):
    """Series N (index ISO) = commune for-profit premises (commune file, column 12) x the province share of for-profit premises
    located in residential quarters, urban + rural (tabulations, Table 3.2, first 'Lieu de Localisation' block of each region
    sheet). Provinces of the tabulations are matched to the commune file by their for-profit totals within the region (one to
    one, asserted); commune rows must sum to their province rows (asserted). N to 0.001."""
    import collections
    import openpyxl
    ws = openpyxl.load_workbook(cee_communes_xlsx, read_only=True)["CEE"]
    hdr = [str(x) for x in next(ws.iter_rows(min_row=6, max_row=6, max_col=12, values_only=True))]
    assert hdr[11].startswith("Nombre d'établissements à but lucratif"), hdr[11]
    rows = [["" if x is None else str(x).strip() for x in r] for r in ws.iter_rows(min_row=9, max_col=12, values_only=True)]
    rows = [r for r in rows if any(r)]
    reg = {r[0]: float(r[11]) for r in rows if r[0] and not r[1]}
    prov = {(r[0], r[1]): float(r[11]) for r in rows if r[1] and not r[2] and not r[3] and not r[4]}
    leaf = [r for r in rows if r[4]]
    s = collections.defaultdict(float)
    for r in leaf:
        s[(r[0], r[1])] += float(r[11])
    assert set(s) == set(prov) and all(abs(prov[k] - s[k]) <= 0.5 for k in prov), "commune rows do not sum to their province rows"

    def num(x):   # some region sheets store counts as text with '.' as thousands separator; counts are whole numbers
        if isinstance(x, str):
            x = x.replace('.', '').replace(' ', '').replace('\xa0', '')
        v = float(x); assert v == int(v), x
        return v

    wb = openpyxl.load_workbook(cee_tabulations_xlsx, read_only=True)
    share = {}
    for sh in wb.sheetnames:
        if sh == "National":
            continue
        rr = list(wb[sh].iter_rows(values_only=True))
        i0 = next(i for i, r in enumerate(rr) if any(v is not None and "Lieu de Localisation" in str(v) for v in r))
        cols = [str(v).strip() for v in rr[i0 + 1] if v is not None]
        assert "urbain" in cols[5] and "rural" in cols[6], (sh, cols)
        block = []
        for r in rr[i0 + 2:]:
            v = [x for x in r if x is not None]
            if not v:
                continue
            if str(v[0]).strip().startswith("Total"):
                tot = num(v[9]); break
            block.append((str(v[0]).strip(), [num(x) for x in v[1:10]]))
        rc = [c for c, t in reg.items() if abs(t - tot) < 0.5]; assert len(rc) == 1, sh
        cand = {k: t for k, t in prov.items() if k[0] == rc[0]}
        used = set()
        for name, nums in block:
            assert abs(sum(nums[:8]) - nums[8]) < 0.5, (sh, name)
            hit = [k for k, t in cand.items() if abs(t - nums[8]) < 0.5]; assert len(hit) == 1 and hit[0] not in used, (sh, name)
            used.add(hit[0]); share[hit[0]] = (nums[5] + nums[6]) / nums[8]
        assert used == set(cand), sh
    assert set(share) == set(prov)
    N = {}
    for r in leaf:
        iso = f"MA-{r[0]}-{r[1]}-{r[2]}{r[4]}"; assert iso not in N, iso
        N[iso] = float(r[11]) * share[(r[0], r[1])]
    return pd.Series(N, name="N").round(3)


# ---------------------------------------------------------------------------------------------------------------------------------
# Non-residential mask: plan outlines at least half covered by non-residential outlines of the every-building product
# ---------------------------------------------------------------------------------------------------------------------------------
def nonres_mask(plan, product):
    """plan: GeoDataFrame of one commune's plan outlines (source, id, geometry). product: GeoDataFrame of the same commune's outlines
    of the every-building product (k = kind: 0 GBA outline, 1 Google-only outline, 3 piece; other kinds are ignored; rs = residential
    weight; geometry). Non-residential = weight 0 (GHS-OBAT non-residential, OpenStreetMap non-residential tag, or a GBA outline
    > 1,000 m2 outside urban cells). A plan outline is removed (mask 1) when the union of non-residential outlines covers at least
    half of its area, measured in the local UTM zone. Returns a frame (source, id, mask)."""
    import shapely
    P = plan.reset_index(drop=True)
    lon0 = float(P.to_crs(4326).geometry.representative_point().x.median())
    epsg = 32600 + int((lon0 + 180) // 6) + 1
    V = product[product.k.isin([0, 1, 3])]
    NR = V[V.rs == 0].to_crs(epsg); PP = P.to_crs(epsg)
    pa = PP.area.values; assert (pa > 0).all()
    tree = shapely.STRtree(NR.geometry.values); a, b = tree.query(PP.geometry.values, predicate="intersects")
    cov = np.zeros(len(PP))
    for i, g in pd.DataFrame({"a": a, "b": b}).groupby("a").b:
        cov[i] = shapely.area(shapely.intersection(PP.geometry.values[i], shapely.union_all(NR.geometry.values[g.values])))
    cn = np.minimum(cov / pa, 1.0)
    return pd.DataFrame({"source": P.source.astype(str).values, "id": P.id.astype(str).values, "mask": (cn >= 0.5).astype(int)})


# ---------------------------------------------------------------------------------------------------------------------------------
# Building heights: GBA height raster on the Google outlines that have no GBA outline, with an empty-ground control
# ---------------------------------------------------------------------------------------------------------------------------------
def _to3857(path):
    """reproject a GBA height tile to EPSG:3857 (nearest, same meta, nodata kept), in memory"""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.io import MemoryFile
    from rasterio.warp import calculate_default_transform, reproject
    src = rasterio.open(path)
    tr, w, h = calculate_default_transform(src.crs, "EPSG:3857", src.width, src.height, *src.bounds)
    kw = src.meta.copy(); kw.update({"crs": "EPSG:3857", "transform": tr, "width": w, "height": h})
    mf = MemoryFile(); dst = mf.open(**kw)
    reproject(source=rasterio.band(src, 1), destination=rasterio.band(dst, 1), src_transform=src.transform, src_crs=src.crs,
              dst_transform=tr, dst_crs="EPSG:3857", resampling=Resampling.nearest)
    src.close()
    return mf, dst


def _max_height(ds, geoms3857, out):
    """largest raster value inside each outline (all touched cells; nodata -1)"""
    import shapely
    from rasterio import mask as mk
    from shapely.geometry import mapping
    bx = shapely.box(*ds.bounds); hit = shapely.intersects(geoms3857, bx)
    for k in np.nonzero(hit)[0]:
        try:
            a, _ = mk.mask(ds, [mapping(geoms3857[k])], crop=True, all_touched=True, nodata=-1)
        except ValueError:
            continue
        v = float(np.max(a)); out[k] = v if np.isnan(out[k]) else max(out[k], v)


def _cell_name(xx, yy):
    return f"{xx * 0.2:.1f}_{yy * 0.2:.1f}_{(xx + 1) * 0.2:.1f}_{(yy - 1) * 0.2:.1f}"


def raster_heights(frame, gba, commune_geom, tile_dirs, city_w, medina_flag, R, seed=20261123):
    """Heights of one commune's outlines for the placement.
    frame: GeoDataFrame of the commune's outlines in frame order (source, id, smod, gba_height_m = GBA outline height, geometry);
    gba: GeoDataFrame of GBA outlines (any extent; only those near the commune are used); commune_geom: commune polygon (EPSG:4326);
    tile_dirs: folders of GBA height tiles '<x0>_<y1>_<x1>_<y0>_sr_ss.tif' (0.2-degree cells); city_w: city-type weight per outline
    (storey step); medina_flag: per outline; R: storey-rule parameters.
    Steps: (1) Google outlines whose representative point lies in no GBA outline (group C) read the height raster (largest value
    inside the outline, from the tile of the 0.2-degree cell holding its representative point); (2) an empty-ground control shape per
    C outline (random shift 30-300 m inside the commune with nothing within 10 m, up to 20 tries); (3) by distance to the nearest GBA
    outline (touching / 0-10 m / > 10 m) a band takes raster heights only if its outlines read >= 3 m at least twice as often as the
    control shapes, unless the commune is a city (at least half of all outlines with a GBA outline height of >= 3 m: every band);
    (4) a C outline without a GBA outline height takes its raster height if >= 3 m; storeys from the storey rule on the heights.
    Returns a frame (source, id, grp, raster_h, dist_gba_m, swapped, height_source, height_m, storeys_mean, p_3plus)."""
    import glob, os
    import geopandas as gpd
    import shapely
    import shapely.affinity
    from storeys import V, storey_mixes
    F = frame.reset_index(drop=True)
    F = F.set_crs(4326, allow_override=True) if F.crs is None else F
    b0 = F.total_bounds; pad = 0.01
    B = gba.set_crs(4326, allow_override=True) if gba.crs is None else gba
    bb = B.geometry.bounds
    B = B[(bb.maxx >= b0[0] - pad) & (bb.minx <= b0[2] + pad) & (bb.maxy >= b0[1] - pad) & (bb.miny <= b0[3] + pad)].reset_index(drop=True)
    Fm = F.to_crs(32629); Bm = B.to_crs(32629); comm = gpd.GeoSeries([commune_geom], crs=4326).to_crs(32629).iloc[0]
    shapely.prepare(comm)
    isg = (F.source.astype(str) == "gob").values
    rp = shapely.point_on_surface(Fm.geometry.values)
    TB = shapely.STRtree(Bm.geometry.values)
    pi, bi = TB.query(rp, predicate="within")
    inside = np.zeros(len(F), bool); inside[pi] = True
    grp = np.where(~isg, "A", np.where(inside, "B", "C"))

    # empty-ground control shapes
    rng = np.random.default_rng(seed)
    obst = np.concatenate([Fm.geometry.values, Bm.geometry.values]); TO = shapely.STRtree(obst)
    Ci = np.nonzero(grp == "C")[0]; Dg = []; Dsrc = []
    for k in Ci:
        g0 = Fm.geometry.values[k]
        for t in range(20):
            ang = rng.uniform(0, 2 * np.pi); dist = rng.uniform(30, 300)
            g1 = shapely.affinity.translate(g0, dist * np.cos(ang), dist * np.sin(ang))
            if not comm.contains(g1):
                continue
            if len(TO.query(g1, predicate="dwithin", distance=10.0)):
                continue
            Dg.append(g1); Dsrc.append(k); break
    Dg = np.array(Dg, dtype=object); Dsrc = np.array(Dsrc)

    # raster: each shape read from the tile of its own 0.2-degree cell
    G3 = Fm.to_crs(3857).geometry.values
    D3 = gpd.GeoSeries(Dg, crs=32629).to_crs(3857).values if len(Dg) else np.array([], dtype=object)
    DB = gpd.GeoSeries(Dg, crs=32629).to_crs(4326).total_bounds if len(Dg) else b0
    bx0 = np.array([min(b0[0], DB[0]) - pad, min(b0[1], DB[1]) - pad, max(b0[2], DB[2]) + pad, max(b0[3], DB[3]) + pad])
    tiles = {}
    for d in tile_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*_sr_ss.tif"))):
            c = os.path.basename(p)[:-len("_sr_ss.tif")]; x0, y1, x1, y0 = (float(v) for v in c.split("_"))
            if x1 >= bx0[0] and x0 <= bx0[2] and y1 >= bx0[1] and y0 <= bx0[3]:
                tiles.setdefault(c, p)

    def own_cell(g32629):
        if len(g32629) == 0:
            return np.array([], dtype=object)
        pt = gpd.GeoSeries(shapely.point_on_surface(np.asarray(g32629, dtype=object)), crs=32629).to_crs(4326)
        xx = np.floor(pt.x.values / 0.2).astype(int); yy = np.ceil(pt.y.values / 0.2).astype(int)
        return np.array([_cell_name(a, b) for a, b in zip(xx, yy)], dtype=object)

    ownF = own_cell(Fm.geometry.values); ownD = own_cell(Dg)
    miss = sorted((set(ownF) | set(ownD)) - set(tiles))
    assert not miss, f"no height tile for cells {miss}"
    r = np.full(len(F), np.nan); rD = np.full(len(D3), np.nan)
    for c, p in sorted(tiles.items()):
        sF = np.nonzero(ownF == c)[0]; sD = np.nonzero(ownD == c)[0] if len(D3) else np.array([], int)
        if not len(sF) and not len(sD):
            continue
        mf, ds = _to3857(p)
        if len(sF):
            t_ = np.full(len(sF), np.nan); _max_height(ds, G3[sF], t_); r[sF] = t_
        if len(sD):
            t_ = np.full(len(sD), np.nan); _max_height(ds, D3[sD], t_); rD[sD] = t_
        ds.close(); mf.close()

    # check: on GBA outlines the raster must give the stored GBA outline height (>= 95 % within 0.01 m when >= 100 outlines)
    stored = F.gba_height_m.astype(float).values
    iA = np.nonzero(grp == "A")[0]; okS = np.isfinite(stored[iA]) & (stored[iA] > -900)
    if int(okS.sum()) >= 100:
        assert float(np.mean(np.abs(r[iA][okS] - stored[iA][okS]) <= 0.01)) >= 0.95, "height raster does not match the GBA outline heights"

    # distance bands and the band rule
    rC = r[grp == "C"]; gC = Fm.geometry.values[grp == "C"]
    dC = np.full(len(gC), np.inf)
    if len(gC) and len(Bm):
        ii, dd = TB.query_nearest(gC, return_distance=True, all_matches=False); dC[ii[0]] = dd
    dist = np.full(len(F), np.nan); dist[grp == "C"] = dC
    pos = {k: j for j, k in enumerate(Ci)}; dDs = np.array([dC[pos[k]] for k in Dsrc]) if len(Dsrc) else np.array([])
    band_ok = {}
    for nm, m, mD in (("touching", dC <= 0, dDs <= 0), ("0-10 m", (dC > 0) & (dC <= 10), (dDs > 0) & (dDs <= 10)), ("> 10 m", dC > 10, dDs > 10)):
        v = rC[m]; w_ = rD[mD] if len(rD) else np.array([])
        sc_ = 100 * np.mean(np.isfinite(v) & (v >= 3)) if len(v) else np.nan; sd_ = 100 * np.mean(np.isfinite(w_) & (w_ >= 3)) if len(w_) else np.nan
        band_ok[nm] = bool(np.isfinite(sc_) and np.isfinite(sd_) and sc_ > 0 and sc_ >= 2 * sd_)
    h0 = stored; sm = F.smod.values.astype(float)
    city = int(np.sum(np.isfinite(h0) & (h0 >= 3.0))) / len(F) >= 0.5
    use = {k: (v or city) for k, v in band_ok.items()}
    bandok = (use["touching"] & (dist <= 0)) | (use["0-10 m"] & (dist > 0) & (dist <= 10)) | (use["> 10 m"] & (dist > 10))
    sw = (grp == "C") & ~np.isfinite(h0) & (r >= 3.0) & bandok
    h1 = h0.copy(); h1[sw] = r[sw]

    w = np.asarray(city_w, float)
    Hs, Hc, _ = storey_mixes(h1, sm, medina_flag, R)
    H1 = w[:, None] * Hc + (1 - w[:, None]) * Hs
    src_h = np.where(sw, "GBA height raster (no GBA outline)", np.where(np.isfinite(h0) & (h0 >= 3.0), "GBA outline (LoD1)", "none (storey rule fallback)"))
    return pd.DataFrame(dict(source=F.source.astype(str).values, id=F.id.astype(str).values, grp=grp, raster_h=r, dist_gba_m=dist, swapped=sw,
                             height_source=src_h, height_m=h1, storeys_mean=H1 @ V, p_3plus=H1[:, 2:].sum(1)))


# ---------------------------------------------------------------------------------------------------------------------------------
# Tall pieces: small city outlines that took a neighbouring block's height, and the block they join
# ---------------------------------------------------------------------------------------------------------------------------------
def tall_pieces(frame, kept, storeys_used, height_used):
    """frame: GeoDataFrame of one commune's frame outlines (source, id, area_m2, smod, geometry), kept and removed; kept, storeys_used,
    height_used: per frame outline (placement state; NaN where not kept). A piece = kept outline in a city cell (SMOD >= 21) with a
    height used >= 12 m that is not a tall room (round(storeys) >= 4 and storeys x area >= 150 m2). Its host = among the non-piece
    outlines within 1 m (metric UTM) the one sharing the longest border (overlap of the two 1 m buffers); ties: nearer, then source,
    then id; join = 1. Without such a host join = 0 (the nearest non-piece outline within 10 m is recorded). Returns a frame
    (source, id, host_source, host_id, join)."""
    import shapely
    E = frame.reset_index(drop=True)
    E = E.set_crs(4326, allow_override=True) if E.crs is None else E
    src = E.source.astype(str).values; ids = E.id.astype(str).values
    kept = np.asarray(kept, bool); ar = E.area_m2.values.astype(float); st = np.asarray(storeys_used, float)
    h = np.nan_to_num(np.asarray(height_used, float), nan=0.0); urbc = np.nan_to_num(E.smod.values.astype(float), nan=-1) >= 21
    room = (np.round(np.nan_to_num(st, nan=0.0)) >= 4) & (np.nan_to_num(st, nan=0.0) * ar >= 150.0)
    piece = kept & urbc & (h >= 12.0) & ~room
    lon = float(np.median(shapely.get_x(shapely.point_on_surface(E.geometry.values)))); crs = 32600 + int((lon + 180) // 6) + 1
    g = E.to_crs(crs).geometry.values; tree = shapely.STRtree(g)
    rows = []
    for i in np.where(piece)[0]:
        X = g[i]; c = tree.query(X.buffer(10.0), predicate="intersects"); c = c[(c != i) & ~piece[c]]
        r = dict(source=src[i], id=ids[i], host_source="", host_id="", join=0)
        if len(c):
            d = shapely.distance(X, g[c]); c1 = c[d <= 1.0]
            if len(c1):
                sh = np.array([shapely.area(shapely.intersection(X.buffer(1.0), g[j].buffer(1.0))) for j in c1]); d1 = d[d <= 1.0]
                o = np.lexsort((ids[c1], src[c1], d1, -sh)); j = int(c1[o[0]]); r["join"] = 1
            else:
                o = np.lexsort((ids[c], src[c], d)); j = int(c[o[0]])
            r.update(host_source=src[j], host_id=ids[j])
        rows.append(r)
    P = pd.DataFrame(rows, columns=["source", "id", "host_source", "host_id", "join"])
    J = P[P["join"] == 1]
    assert not (set(J.host_source + "|" + J.host_id) & set(P.source + "|" + P.id)), "a host is a piece"
    return P
