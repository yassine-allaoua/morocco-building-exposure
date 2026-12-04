"""raster_heights_zone.py - placement_inputs.raster_heights for the zone communes that touch a 0.2-degree cell the GBA height
archive does not hold (the archive covering the cell has no member for it; list given to zone_heights.py as absent=<file>). Same code,
same seed, same control-shape draws; the only changes (marked ZONE):
  (1) a shape whose own cell is a listed absent cell reads no raster value (NaN) instead of stopping on "no height tile for cells";
      a cell that is neither on disk nor listed still stops (assert); a listed cell that has a tile on disk stops (contradiction);
  (2) the 95 % check of the raster against the GBA outline heights uses only outlines in cells with a tile;
  (3) the band rule leaves out outlines and control shapes in absent cells (no reading is not a reading below 3 m) - the shares as
      raster_heights would count them (NaN = no >= 3 m reading) are computed too and returned for the record, not used.
So an outline in an absent cell: no raster height, not swapped, storeys from the storey rule on its frame height (height_source
'none (storey rule fallback)' unless it has a GBA outline height), as any unmeasured outline. With no shape in an absent cell the
result is raster_heights' exactly.
Returns (H, info, no_tile) with H = raster_heights' frame (same columns), info = counts + both band readings, no_tile = bool per outline."""
import numpy as np, pandas as pd
from placement_inputs import _to3857, _max_height, _cell_name


def raster_heights_absent(frame, gba, commune_geom, tile_dirs, city_w, medina_flag, R, absent_cells, seed=20261123):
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

    # empty-ground control shapes (every C outline draws, so the random stream is raster_heights')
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
    tiles = {}; on_disk = set()
    for d in tile_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*_sr_ss.tif"))):
            c = os.path.basename(p)[:-len("_sr_ss.tif")]; x0, y1, x1, y0 = (float(v) for v in c.split("_")); on_disk.add(c)
            if x1 >= bx0[0] and x0 <= bx0[2] and y1 >= bx0[1] and y0 <= bx0[3]:
                tiles.setdefault(c, p)
    absent = set(absent_cells)                                                                     # ZONE (1)
    assert not (absent & on_disk), f"cells listed as not in GBA have a tile on disk: {sorted(absent & on_disk)[:10]}"

    def own_cell(g32629):
        if len(g32629) == 0:
            return np.array([], dtype=object)
        pt = gpd.GeoSeries(shapely.point_on_surface(np.asarray(g32629, dtype=object)), crs=32629).to_crs(4326)
        xx = np.floor(pt.x.values / 0.2).astype(int); yy = np.ceil(pt.y.values / 0.2).astype(int)
        return np.array([_cell_name(a, b) for a, b in zip(xx, yy)], dtype=object)

    ownF = own_cell(Fm.geometry.values); ownD = own_cell(Dg)
    miss = sorted((set(ownF) | set(ownD)) - set(tiles) - absent)                                    # ZONE (1)
    assert not miss, f"no height tile for cells {miss}"
    nF = np.array([c in absent for c in ownF], bool); nD = np.array([c in absent for c in ownD], bool)   # ZONE (1): no tile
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
    iA = np.nonzero((grp == "A") & ~nF)[0]; okS = np.isfinite(stored[iA]) & (stored[iA] > -900)    # ZONE (2): cells with a tile
    if int(okS.sum()) >= 100:
        assert float(np.mean(np.abs(r[iA][okS] - stored[iA][okS]) <= 0.01)) >= 0.95, "height raster does not match the GBA outline heights"

    # distance bands and the band rule
    rC = r[grp == "C"]; gC = Fm.geometry.values[grp == "C"]; nC = nF[grp == "C"]
    dC = np.full(len(gC), np.inf)
    if len(gC) and len(Bm):
        ii, dd = TB.query_nearest(gC, return_distance=True, all_matches=False); dC[ii[0]] = dd
    dist = np.full(len(F), np.nan); dist[grp == "C"] = dC
    pos = {k: j for j, k in enumerate(Ci)}; dDs = np.array([dC[pos[k]] for k in Dsrc]) if len(Dsrc) else np.array([])

    def shares(m, mD, keep_C, keep_D):
        v = rC[m & keep_C]; w_ = rD[mD & keep_D] if len(rD) else np.array([])
        sc_ = 100 * np.mean(np.isfinite(v) & (v >= 3)) if len(v) else np.nan; sd_ = 100 * np.mean(np.isfinite(w_) & (w_ >= 3)) if len(w_) else np.nan
        return bool(np.isfinite(sc_) and np.isfinite(sd_) and sc_ > 0 and sc_ >= 2 * sd_), sc_, sd_, len(v), len(w_)
    band_ok = {}; band_ok_counted = {}; rec = {}
    allC = np.ones(len(rC), bool); allD = np.ones(len(rD), bool)
    for nm, m, mD in (("touching", dC <= 0, dDs <= 0), ("0-10 m", (dC > 0) & (dC <= 10), (dDs > 0) & (dDs <= 10)), ("> 10 m", dC > 10, dDs > 10)):
        a = shares(m, mD, ~nC, ~nD); b_ = shares(m, mD, allC, allD)                                 # ZONE (3): left out / counted
        band_ok[nm] = a[0]; band_ok_counted[nm] = b_[0]
        rec[nm] = dict(left_out=dict(ok=a[0], sc=a[1], sd=a[2], nC=a[3], nD=a[4]), counted=dict(ok=b_[0], sc=b_[1], sd=b_[2], nC=b_[3], nD=b_[4]))
    h0 = stored; sm = F.smod.values.astype(float)
    city = int(np.sum(np.isfinite(h0) & (h0 >= 3.0))) / len(F) >= 0.5

    def swaps(bok):
        use = {k: (v or city) for k, v in bok.items()}
        bandok = (use["touching"] & (dist <= 0)) | (use["0-10 m"] & (dist > 0) & (dist <= 10)) | (use["> 10 m"] & (dist > 10))
        return (grp == "C") & ~np.isfinite(h0) & (r >= 3.0) & bandok
    sw = swaps(band_ok); sw_counted = swaps(band_ok_counted)
    h1 = h0.copy(); h1[sw] = r[sw]

    w = np.asarray(city_w, float)
    Hs, Hc, _ = storey_mixes(h1, sm, medina_flag, R)
    H1 = w[:, None] * Hc + (1 - w[:, None]) * Hs
    src_h = np.where(sw, "GBA height raster (no GBA outline)", np.where(np.isfinite(h0) & (h0 >= 3.0), "GBA outline (LoD1)", "none (storey rule fallback)"))
    H = pd.DataFrame(dict(source=F.source.astype(str).values, id=F.id.astype(str).values, grp=grp, raster_h=r, dist_gba_m=dist, swapped=sw,
                          height_source=src_h, height_m=h1, storeys_mean=H1 @ V, p_3plus=H1[:, 2:].sum(1)))
    info = dict(absent_cells_met=sorted(set(ownF[nF]) | set(ownD[nD])), outlines_no_tile=int(nF.sum()), group_C_no_tile=int(nC.sum()),
                control_shapes=int(len(Dg)), control_no_tile=int(nD.sum()), city=bool(city), band_ok=band_ok, band_ok_counted=band_ok_counted,
                bands=rec, swaps=int(sw.sum()), swaps_if_counted=int(sw_counted.sum()), swaps_differ=int((sw != sw_counted).sum()))
    return H, info, nF
