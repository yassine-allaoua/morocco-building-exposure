"""gem_compare.py - the model's GEM-style shares vs the GEM exposure model v2026.0.0 (residential, 1 km file), on the same
communes. GEM cells are assigned to a commune by the cell centre in the commune boundaries (communes) and kept only in the communes
covered by the national sample (national_pred_covered). Crosswalk fixed before any comparison. Descriptive only: no thresholds,
nothing tuned to GEM. Checks: G4 GEM ID_1 = first 5 characters of the commune ISO (mismatches counted); G5 1 km file totals vs the
public summary (gem_summary).
Usage: python -I -X utf8 gem_compare.py <run tag> <our shares csv> <our totals csv>   -> gem_compare_<run tag>.txt / .csv,
gem_compare_counts_<run tag>.csv in 'out' (data json named by EXPOSURE_DATA). The GEM 1 km file is read only; region aggregates are
written, the file itself is not copied."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy.stats import spearmanr
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common; common.set_data(os.environ["EXPOSURE_DATA"])
TAG, OURS, OURT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
GEM1 = Path(common.data_path("gem_1km")); GSUM = Path(common.data_path("gem_summary"))
OUTF = open(Path(common.data_path("out")) / f"gem_compare_{TAG}.txt", "w", encoding="utf-8")
def say(s=""): print(s, flush=True); OUTF.write(str(s) + "\n")
HB = ["H:1", "H:2", "H:3", "H:3-6", "H:4-7", "H:>7"]

G = pd.read_csv(GEM1, usecols=["LONGITUDE", "LATITUDE", "OCCUPANCY", "SETTLEMENT", "TAXONOMY", "ID_1", "NAME_1", "BUILDINGS", "DWELLINGS"])
say(f"GEM 1 km file {GEM1.name} ({GEM1.stat().st_size:,} bytes): {len(G):,} rows, {G[['LONGITUDE', 'LATITUDE']].drop_duplicates().shape[0]:,} cells, "
    f"occupancy {sorted(G.OCCUPANCY.unique())}, buildings {G.BUILDINGS.sum():,.0f}, dwellings {G.DWELLINGS.sum():,.0f}")
# ---------------- G5: 1 km file vs public summary ----------------
S = pd.read_csv(GSUM); S = S[S.OCCUPANCY == "RES"]
a = G.groupby(["TAXONOMY", "SETTLEMENT"])[["BUILDINGS", "DWELLINGS"]].sum(); b = S.groupby(["TAXONOMY", "SETTLEMENT"])[["BUILDINGS", "DWELLINGS"]].sum()
j = a.join(b, lsuffix="_1km", rsuffix="_sum", how="outer").fillna(0)
say(f"G5 totals: buildings 1 km {a.BUILDINGS.sum():,.0f} vs summary {b.BUILDINGS.sum():,.0f} (diff {a.BUILDINGS.sum() - b.BUILDINGS.sum():+,.0f}); "
    f"dwellings {a.DWELLINGS.sum():,.0f} vs {b.DWELLINGS.sum():,.0f} (diff {a.DWELLINGS.sum() - b.DWELLINGS.sum():+,.0f}); "
    f"per taxonomy x settlement ({len(j)} rows): max |diff| buildings {np.abs(j.BUILDINGS_1km - j.BUILDINGS_sum).max():,.1f}, "
    f"max relative {(np.abs(j.BUILDINGS_1km - j.BUILDINGS_sum) / j.BUILDINGS_sum.clip(lower=1)).max():.2e}")

# ---------------- cells -> communes ----------------
C = G[["LONGITUDE", "LATITUDE"]].drop_duplicates().reset_index(drop=True)
com = gpd.read_file(Path(common.data_path("communes")))[["ISO", "geometry"]].to_crs(4326)
pts = gpd.GeoDataFrame(C, geometry=gpd.points_from_xy(C.LONGITUDE, C.LATITUDE), crs=4326)
jn = gpd.sjoin(pts, com, predicate="within", how="left"); jn = jn[~jn.index.duplicated(keep="first")]
C["iso"] = jn.ISO.reindex(C.index).values
G = G.merge(C, on=["LONGITUDE", "LATITUDE"], how="left")
Tot = pd.read_csv(OURT); OUR = pd.read_csv(OURS)
cov = set(pd.read_parquet(common.data_path("national_pred_covered"), columns=["iso"]).iso)
nb = G.BUILDINGS.sum(); say(f"cells with no commune (centre outside commune.shp): {G.iso.isna().groupby(G.LONGITUDE.astype(str) + G.LATITUDE.astype(str)).first().sum():,} cells, "
    f"{G.BUILDINGS[G.iso.isna()].sum():,.0f} buildings ({G.BUILDINGS[G.iso.isna()].sum() / nb:.3%}), by GEM region: "
    + ", ".join(f"{k} {v:,.0f}" for k, v in G[G.iso.isna()].groupby("ID_1").BUILDINGS.sum().items()))
m = G.iso.notna(); mis = m & (G.ID_1 != G.iso.str[:5])
say(f"G4 region codes: GEM ID_1 vs commune ISO[:5] on assigned cells: mismatch {G.BUILDINGS[mis].sum():,.0f} buildings ({G.BUILDINGS[mis].sum() / G.BUILDINGS[m].sum():.3%}); "
    f"names: " + "; ".join(f"{k} {v}" for k, v in G.groupby("ID_1").NAME_1.first().items()))
if mis.any(): say("  mismatches by (GEM ID_1 -> our region): " + ", ".join(f"{a}->{b} {v:,.0f}" for (a, b), v in G[mis].groupby(["ID_1", G.iso[mis].str[:5]]).BUILDINGS.sum().items()))
G["covered"] = G.iso.isin(cov)
say(f"GEM buildings in our covered communes: {G.BUILDINGS[G.covered].sum():,.0f} of {nb:,.0f} ({G.BUILDINGS[G.covered].sum() / nb:.1%}); "
    f"in the 222 + 16 left-out communes and outside: {G.BUILDINGS[~G.covered].sum():,.0f}")
say("  GEM share of each region's buildings inside the covered communes: " + ", ".join(f"{k} {v:.1%}" for k, v in (G[G.covered].groupby("ID_1").BUILDINGS.sum() / G.groupby("ID_1").BUILDINGS.sum()).fillna(0).items()))
G = G[G.covered].copy(); G["region"] = G.iso.str[:5]

# ---------------- crosswalk (fixed before any comparison) ----------------
fam = G.TAXONOMY.str.split("/").str[0]
G["material"] = np.select([fam.str.startswith("MUR+ADO") | fam.str.startswith("E+ETO") | fam.str.startswith("MUR+ST"),
                           fam.str.startswith("CR") | fam.str.startswith("MCF") | fam.str.startswith("MUR+CB") | fam.str.startswith("MUR+CL")],
                          ["ES", "concrete and block"], "other")
G["height"] = "H:" + G.TAXONOMY.str.extract(r"/H:([^/]+)")[0].fillna("unknown")
G["code"] = G.TAXONOMY.str.extract(r"(CD[A-Z])")[0].fillna("unknown")
say("crosswalk families -> group (buildings in covered communes): " + "; ".join(f"{f} -> {g} {v:,.0f}" for (f, g), v in G.groupby([fam[G.index], "material"]).BUILDINGS.sum().items()))
say(f"heights found: {sorted(G.height.unique())}; code levels found: {sorted(G.code.unique())}")

def gshares(df, by, val="BUILDINGS"):
    t = df.groupby(["region", by])[val].sum().unstack(fill_value=0); t.loc["ALL"] = t.sum(); return t.div(t.sum(1), axis=0)
GS = {"material": gshares(G, "material"), "material_dw": gshares(G, "material", "DWELLINGS"), "height_all": gshares(G, "height"),
      "height_ES": gshares(G[G.material == "ES"], "height"), "height_concrete": gshares(G[G.material == "concrete and block"], "height"),
      "code_concrete_main": gshares(G[G.material == "concrete and block"], "code"), "code_concrete_sens": gshares(G[G.material == "concrete and block"], "code")}
rows = []
for dim, t in GS.items():
    o = OUR[OUR.dimension == dim]
    cats = sorted(set(t.columns) | set(o.category))
    for g in t.index:
        for c in cats:
            oo = o[(o.region == g) & (o.category == c)]; s = float(oo.share.iloc[0]) if len(oo) else 0.0
            lo_b, hi_b = (float(oo.lo_boot.iloc[0]), float(oo.hi_boot.iloc[0])) if len(oo) else (0.0, 0.0)
            lo_l, hi_l = (float(oo.lo_lin.iloc[0]), float(oo.hi_lin.iloc[0])) if len(oo) else (0.0, 0.0)
            gv = float(t.loc[g, c]) if c in t.columns else 0.0
            rows.append(dict(region=g, dimension=dim, category=c, ours=s, ours_lo_boot=lo_b, ours_hi_boot=hi_b, ours_lo_lin=lo_l, ours_hi_lin=hi_l,
                             gem=gv, diff=s - gv, gem_in_ci_boot=lo_b <= gv <= hi_b, gem_in_ci_lin=lo_l <= gv <= hi_l))
R = pd.DataFrame(rows); R.to_csv(Path(common.data_path("out")) / f"gem_compare_{TAG}.csv", index=False, float_format="%.6g")
PART = {"MA-07", "MA-08", "MA-09", "MA-10"}
for dim in GS:
    say(f"\n{dim}: ours [95 % bootstrap] vs GEM (share %), difference; * = GEM outside our interval; regions marked (p) partial")
    for g, t in R[R.dimension == dim].groupby("region", sort=True):
        say(f"  {g}{' (p)' if g in PART else ''}: " + " | ".join(f"{c} {a * 100:.1f} [{lo * 100:.1f}-{hi * 100:.1f}] vs {b * 100:.1f}{'' if ok else '*'}"
                                                         for c, a, lo, hi, b, ok in zip(t.category, t.ours, t.ours_lo_boot, t.ours_hi_boot, t.gem, t.gem_in_ci_boot)))
    tv = R[R.dimension == dim].groupby("region").apply(lambda t: 0.5 * np.abs(t["diff"]).sum())
    say("  total variation distance: " + ", ".join(f"{k} {v:.3f}" for k, v in tv.items()))
    rr = R[(R.dimension == dim) & (R.region != "ALL")]
    sp = []
    for c, t in rr.groupby("category"):
        if t.gem.nunique() > 1 and t.ours.nunique() > 1: sp.append(f"{c} rho {spearmanr(t.ours, t.gem).statistic:.2f}")
    say("  Spearman rank correlation across the 10 regions: " + ("; ".join(sp) if sp else "n/a"))
gb = G.groupby("region")[["BUILDINGS", "DWELLINGS"]].sum(); gb.loc["ALL"] = gb.sum()
Tot = Tot.set_index("region"); cr = pd.DataFrame({"our_residential_footprints": Tot.residential_buildings, "gem_buildings": gb.BUILDINGS,
                                                  "ratio_buildings": Tot.residential_buildings / gb.BUILDINGS, "our_dwellings": Tot.dwellings,
                                                  "gem_dwellings": gb.DWELLINGS, "ratio_dwellings": Tot.dwellings / gb.DWELLINGS})
cr.to_csv(Path(common.data_path("out")) / f"gem_compare_counts_{TAG}.csv", float_format="%.6g")
say("\ncount check (definitions differ: footprints include annexes, GEM reference year 2025), per region:")
say(cr.to_string(float_format=lambda v: f"{v:,.3f}" if v < 10 else f"{v:,.0f}"))
OUTF.close()
