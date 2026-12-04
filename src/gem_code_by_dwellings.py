"""gem_code_by_dwellings.py - READ-ONLY. GEM's code-level shares of the DWELLINGS in its concrete-and-block buildings, in the 961
communes of the study zone, so that the code-level row by homes (zone_numbers_table7.py) has a like-for-like GEM side.
GEM side exactly as gem_compare.py: GEM residential 1 km file (key gem_1km); each cell assigned to a commune by its centre (key
communes), kept only in the covered communes (here the 961 zone communes: zone_settings.ZONE_COMMUNES and DEMONSTRATION); crosswalk
of the taxonomy to wall group ES / concrete and block / other and to code level; shares per region and ALL (gshares).
CHECK Z: the BUILDINGS shares recomputed here (material, code_concrete_main; every region and ALL) equal column 'gem' of the
comparison file of gem_compare.py (key gem_compare) within 1e-6.
Writes <out>/gem_code_by_dwellings.csv / .txt. Usage: EXPOSURE_DATA=<json> python -I -X utf8 gem_code_by_dwellings.py"""
import os
import sys
from pathlib import Path
os.environ["NUMEXPR_MAX_THREADS"] = "1"
import numpy as np                  # noqa: E402
import pandas as pd                 # noqa: E402
import geopandas as gpd             # noqa: E402
pd.set_option("compute.use_numexpr", False)
pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common                       # noqa: E402
import zone_settings as ZS          # noqa: E402

common.set_data(os.environ["EXPOSURE_DATA"])
OUTD = Path(common.data_path("out"))
OUTD.mkdir(parents=True, exist_ok=True)

# GEM cells -> communes (as gem_compare.py)
G = pd.read_csv(common.data_path("gem_1km"), usecols=["LONGITUDE", "LATITUDE", "OCCUPANCY", "SETTLEMENT", "TAXONOMY", "ID_1", "NAME_1", "BUILDINGS", "DWELLINGS"])
C = G[["LONGITUDE", "LATITUDE"]].drop_duplicates().reset_index(drop=True)
com = gpd.read_file(common.data_path("communes"))[["ISO", "geometry"]].to_crs(4326)
pts = gpd.GeoDataFrame(C, geometry=gpd.points_from_xy(C.LONGITUDE, C.LATITUDE), crs=4326)
jn = gpd.sjoin(pts, com, predicate="within", how="left")
jn = jn[~jn.index.duplicated(keep="first")]
C["iso"] = jn.ISO.reindex(C.index).values
G = G.merge(C, on=["LONGITUDE", "LATITUDE"], how="left")
cov = set(ZS.ZONE_COMMUNES) | set(ZS.DEMONSTRATION)
assert len(cov) == 961
G["covered"] = G.iso.isin(cov)
G = G[G.covered].copy()
G["region"] = G.iso.str[:5]

# crosswalk (as gem_compare.py)
fam = G.TAXONOMY.str.split("/").str[0]
G["material"] = np.select([fam.str.startswith("MUR+ADO") | fam.str.startswith("E+ETO") | fam.str.startswith("MUR+ST"),
                           fam.str.startswith("CR") | fam.str.startswith("MCF") | fam.str.startswith("MUR+CB") | fam.str.startswith("MUR+CL")],
                          ["ES", "concrete and block"], "other")
G["height"] = "H:" + G.TAXONOMY.str.extract(r"/H:([^/]+)")[0].fillna("unknown")
G["code"] = G.TAXONOMY.str.extract(r"(CD[A-Z])")[0].fillna("unknown")


def gshares(df, by, val="BUILDINGS"):
    t = df.groupby(["region", by])[val].sum().unstack(fill_value=0)
    t.loc["ALL"] = t.sum()
    return t.div(t.sum(1), axis=0)


GS = {"material": gshares(G, "material"), "code_concrete_main": gshares(G[G.material == "concrete and block"], "code")}
P = pd.read_csv(common.data_path("gem_compare"))
L = []
worst = 0.0
for dim in ("material", "code_concrete_main"):
    for _, r in P[P.dimension == dim].iterrows():
        v = float(GS[dim].loc[r.region, r.category]) if r.region in GS[dim].index and r.category in GS[dim].columns else np.nan
        if np.isfinite(r.gem):
            worst = max(worst, abs(v - r.gem))
L.append(f"CHECK Z: GEM building shares recomputed on the 961 zone communes vs the comparison file (material, code): max |diff| {worst:.2e} -> {'passed' if worst <= 1e-6 else 'FAILED'}")
assert worst <= 1e-6, worst
C = G[G.material == "concrete and block"]
B, Dw = gshares(C, "code"), gshares(C, "code", "DWELLINGS")
out = pd.concat([B.assign(by="buildings"), Dw.assign(by="dwellings")]).reset_index().rename(columns={"index": "region"})
out.to_csv(OUTD / "gem_code_by_dwellings.csv", index=False)
L.append(f"GEM concrete-and-block in the zone: buildings {C.BUILDINGS.sum():,.0f}, dwellings {C.DWELLINGS.sum():,.0f}")
L.append("code level CDN / CDL / CDM, share of buildings: " + " / ".join(f"{100 * B.loc['ALL', k]:.1f}" for k in ("CDN", "CDL", "CDM")))
L.append("code level CDN / CDL / CDM, share of dwellings: " + " / ".join(f"{100 * Dw.loc['ALL', k]:.1f}" for k in ("CDN", "CDL", "CDM")))
L.append("by region (share of dwellings):\n" + (100 * Dw).round(1).to_string())
(OUTD / "gem_code_by_dwellings.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
