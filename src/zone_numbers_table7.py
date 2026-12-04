"""zone_numbers_table7.py - READ-ONLY. Table 7 and the numbers quoted with it, for the 961 communes of the study zone, from the
per-commune file of zone_numbers_every_building.py:
  residential buildings = every outline with a residential type, counted with its residential weight n_res_bld (the weighted count),
  with the outlines that received homes stated beside it;
  code level = share of the homes in concrete buildings (GEM side: share of the dwellings in its concrete-and-block buildings,
  gem_code_by_dwellings.py);
  dwellings = homes placed, with the census homes not placed beside them.
GEM side and statistics as gem_compare.py: differences (this model minus GEM, percentage points), total variation distance (0.5 x sum
|diff| over the classes of a quantity) and Spearman rank correlation across the 8 regions.
Data keys: gem_compare (GEM side of the comparison, columns dimension, region, category, gem), gem_compare_counts (GEM buildings and
dwellings by region), gem_code_by_dwellings (output of gem_code_by_dwellings.py), national_census_units (census units of every commune
with a census row, counted as the placement counts them: column units_placement), out.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 zone_numbers_table7.py <communes csv>  -> <out>/zone_numbers_table7_<stamp>.md + _table7.csv"""
import os
import sys
import time
from pathlib import Path
os.environ["NUMEXPR_MAX_THREADS"] = "1"
import numpy as np                  # noqa: E402
import pandas as pd                 # noqa: E402
from scipy.stats import spearmanr   # noqa: E402
pd.set_option("compute.use_numexpr", False)
pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common                       # noqa: E402

common.set_data(os.environ["EXPOSURE_DATA"])
OUTD = Path(common.data_path("out"))
OUTD.mkdir(parents=True, exist_ok=True)
fc = Path(sys.argv[1])
STAMP = time.strftime("%Y%m%d_%H%M%S")
D = pd.read_csv(fc)
assert len(D) == 961
G = pd.read_csv(common.data_path("gem_compare"))
GC = pd.read_csv(common.data_path("gem_compare_counts")).set_index("region")
GD = pd.read_csv(common.data_path("gem_code_by_dwellings"))
GD = GD[GD.by == "dwellings"].set_index("region")
REG8 = ["MA-03", "MA-04", "MA-05", "MA-06", "MA-07", "MA-08", "MA-09", "MA-10"]
BINS = ["1", "2", "3", "4-7", ">7"]
HN = {k: "H:" + k for k in BINS}


def sh(v):
    t = float(sum(v.values()))
    return {k: float(x) / t for k, x in v.items()}


def ours(d, dim):
    if dim == "census_bld":
        return sh({"Earthen or stone": d.n_W_PS.sum(), "Concrete house": d.n_W_CH.sum(), "Apartment or villa": d.n_W_villa.sum() + d.n_W_apt.sum() + d.n_W_AV0.sum(), "Makeshift and other": d.n_W_MK.sum()})
    if dim == "census_dw":
        return sh({"Earthen or stone": d.homes_PS.sum(), "Concrete house": d.homes_CH.sum(), "Apartment or villa": d.homes_villa.sum() + d.homes_apt.sum(), "Makeshift and other": d.homes_MK.sum()})
    if dim == "material":
        return sh({"ES": d.n_W_PS.sum(), "concrete and block": d.n_W_CH.sum() + d.n_W_villa.sum() + d.n_W_apt.sum() + d.n_W_AV0.sum(), "other": d.n_W_MK.sum()})
    if dim == "material_dw":
        return sh({"ES": d.homes_PS.sum(), "concrete and block": d.homes_CH.sum() + d.homes_villa.sum() + d.homes_apt.sum(), "other": d.homes_MK.sum()})
    if dim == "height_all":
        return sh({HN[k]: d[f"st_W_ALL_{k}"].sum() for k in BINS})
    if dim in ("code_main", "code_sens"):
        return sh({k: d[f"{dim}_homes_{k}"].sum() for k in ("CDN", "CDL", "CDM")})


def gem(dim, reg="ALL", col="gem"):
    if dim in ("code_main", "code_sens") and col == "gem":
        return {k: float(GD.loc[reg, k]) for k in ("CDN", "CDL", "CDM")}
    g = G[(G.dimension == {"code_main": "code_concrete_main", "code_sens": "code_concrete_sens"}.get(dim, dim)) & (G.region == reg)]
    return dict(zip(g.category, g[col]))


def tvd(a, b):
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def rho(dim):
    out = {}
    for k in ours(D, dim):
        x = [ours(D[D.region == r], dim)[k] for r in REG8]
        y = [gem(dim, r).get(k, np.nan) for r in REG8]
        out[k] = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else np.nan
    return out


def pct(x):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def dpp(x):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}"


CENSUS = ("census_bld", "census_dw")
W, gb, gdw = D.n_W.sum(), float(GC.gem_buildings["ALL"]), float(GC.gem_dwellings["ALL"])
L = []
rows = []


def p(s=""):
    L.append(s)


p(f"# Table 7 and the numbers quoted with it, every placed building of the study zone ({STAMP})")
p()
p("Residential buildings = every outline with a residential type, counted with its residential weight (an expected count), with the number of outlines "
  f"that received homes beside it; code level = share of the homes in concrete buildings; dwellings = homes placed. Per-commune file: {fc.name}.")
p()
p("## Table 7 (shares in %; difference = this model minus GEM, percentage points)")
p()
p("| Quantity | Class | This model | GEM | Difference |")
p("|---|---|---|---|---|")
for ttl, dim in (("Census class, share of residential buildings", "census_bld"), ("Census class, share of dwellings", "census_dw"), ("Wall group, share of residential buildings", "material"),
                 ("Wall group, share of dwellings", "material_dw"), ("Storeys, share of residential buildings", "height_all"), ("Code level, share of the homes in concrete buildings", "code_main")):
    o = ours(D, dim)
    g_ = gem(dim) if dim not in CENSUS else {}
    for k in o:
        p(f"| {ttl} | {k} | {pct(o[k])} | {pct(g_.get(k)) if g_ else '–'} | {dpp(o[k] - g_[k]) if k in g_ else '–'} |")
        rows.append(dict(quantity=ttl, cls=k, every_building=o[k], gem=g_.get(k) if g_ else None))
HN_ = int(D.n_H.sum())
p(f"| Count, millions | Residential buildings, expected count (weighted) / GEM buildings | {W / 1e6:.2f} ({W:,.0f}) | {gb / 1e6:.2f} | ratio {W / gb:.2f} |")
p(f"| Count, millions | Outlines that received homes (stated beside the expected count) | {HN_ / 1e6:.2f} ({HN_:,}) | {gb / 1e6:.2f} | ratio {HN_ / gb:.2f} |")
p(f"| Count, millions | Homes placed / GEM dwellings | {D.homes_placed.sum() / 1e6:.2f} ({D.homes_placed.sum():,}) | {gdw / 1e6:.2f} | ratio {D.homes_placed.sum() / gdw:.2f} |")
UNP = D.census_homes.sum() - D.homes_placed.sum()
CU = D.census_units_frame.sum()
assert CU == D.census_homes.sum()
NAT = pd.read_csv(common.data_path("national_census_units"), index_col=0)
NP_ = float(NAT.units_placement.sum())
p(f"| Count | Homes placed as a percentage of Morocco's census units ({NP_:,.0f} over the {len(NAT):,} communes with a census row, counted as the placement counts them) | "
  f"{100 * D.homes_placed.sum() / NP_:.1f} % (the zone's census units: {100 * D.census_units_frame.sum() / NP_:.1f} %) | – | – |")
p(f"| Count | Census homes not placed | {UNP:,.0f} ({100 * UNP / CU:.1f} % of the {CU:,} census units the placement works with) | – | – |")
p(f"| Count | of which shanty homes (makeshift rule) / homes without a place / on joined pieces | {D.shanty_homes_not_placed.sum():,.0f} / {D.homes_without_place.sum():,.0f} / "
  f"{D.homes_without_place_pieces.fillna(0).sum():,.0f} | – | – |")
p()
p("Code level: both sides are by dwellings: this model's homes in concrete buildings against GEM's dwellings in its concrete-and-block buildings "
  "(gem_code_by_dwellings.py). Storeys are the whole storeys of the placement.")
cs = ours(D, "code_sens")
p(f"Sensitivity, concrete houses built from about 2004 at moderate code, by homes: {pct(cs['CDN'])} / {pct(cs['CDL'])} / {pct(cs['CDM'])} %.")
p()
p("## Comparison statistics")
p()
p("| Quantity | Total variation distance | Rank correlation across the 8 regions |")
p("|---|---|---|")
for ttl, dim in (("Wall groups, buildings", "material"), ("Wall groups, dwellings", "material_dw"), ("Storeys", "height_all"), ("Code level, by dwellings", "code_main")):
    r = rho(dim)
    p(f"| {ttl} ({' / '.join(r)}) | {tvd(ours(D, dim), gem(dim)):.3f} | {' / '.join('–' if not np.isfinite(v) else f'{v:.2f}' for v in r.values())} |")
p()
p("GEM's H:3-6 class enters the storey distance. No rank correlation is given for 'other' dwellings when no makeshift building holds a home.")
o1, o2, o3, o4, o5 = ours(D, "material"), ours(D, "material_dw"), ours(D, "height_all"), ours(D, "census_bld"), ours(D, "census_dw")
cm = ours(D, "code_main")
p()
p("## Numbers quoted in the text")
p()
p("| Quantity | This model |")
p("|---|---|")
p(f"| Residential buildings, million | {W / 1e6:.2f} expected (weighted count); {HN_ / 1e6:.2f} outlines received homes |")
p(f"| Dwellings, million | {D.homes_placed.sum() / 1e6:.2f} homes placed; {UNP:,.0f} census homes not placed ({100 * UNP / CU:.1f} %) |")
p(f"| Dwellings ratio to GEM | {D.homes_placed.sum() / gdw:.2f} |")
for nm, k in (("Earthen or stone", "ES"), ("Concrete and block", "concrete and block"), ("Other walls", "other")):
    p(f"| {nm}: buildings / dwellings, % | {pct(o1[k])} / {pct(o2[k])} |")
p(f"| Storeys 1 / 2 / 3 / 4 to 7, % | {' / '.join(pct(o3[HN[k]]) for k in BINS[:4])} |")
p(f"| Concrete houses: buildings / dwellings, % | {pct(o4['Concrete house'])} / {pct(o5['Concrete house'])} |")
p(f"| Apartment or villa: buildings / dwellings, % | {pct(o4['Apartment or villa'])} / {pct(o5['Apartment or villa'])} |")
dm = {k: o1[k] - gem('material')[k] for k in o1}
dd = {k: o2[k] - gem('material_dw')[k] for k in o2}
p(f"| Wall groups against GEM, buildings, points | {' / '.join(dpp(dm[k]) for k in dm)} |")
p(f"| Wall groups against GEM, dwellings, points | {' / '.join(dpp(dd[k]) for k in dd)} |")
p(f"| Buildings ratio to GEM | {W / gb:.2f} (expected count); {HN_ / gb:.2f} (outlines that received homes) |")
p(f"| Code level CDN / CDL / CDM, % (of homes in concrete buildings) | {pct(cm['CDN'])} / {pct(cm['CDL'])} / {pct(cm['CDM'])} |")
g_ = gem("code_main")
p(f"| GEM code level CDN / CDL / CDM, % (of its dwellings) | {pct(g_['CDN'])} / {pct(g_['CDL'])} / {pct(g_['CDM'])} |")
p(f"| Code level against GEM, points; distance | {dpp(cm['CDN'] - g_['CDN'])} / {dpp(cm['CDL'] - g_['CDL'])} / {dpp(cm['CDM'] - g_['CDM'])}; {tvd(cm, g_):.3f} |")
p()
p(f"Homes placed plus homes not placed = {CU:,}, the census units the placement works with (all rural households + urban dwellings); the census targets "
  f"file gives {D.census_units_targets.sum():,.0f} (difference {CU - D.census_units_targets.sum():,.0f}).")
out = OUTD / f"zone_numbers_table7_{STAMP}.md"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
pd.DataFrame(rows).to_csv(OUTD / f"zone_numbers_table7_{STAMP}_table7.csv", index=False)
print("\n".join(L))
print("written", out)
