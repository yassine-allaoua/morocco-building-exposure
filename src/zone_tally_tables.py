"""zone_tally_tables.py - tables for the Online Resources from the zone tally (zone_tally.py): the parts of the code-level shares of the
homes in concrete buildings, the counts of the code rule, the largest classes by wall group, code level and storeys, and the storeys by
type in the 14 demonstration communes. Base: homes and the outlines that hold them.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 zone_tally_tables.py <tag>  ->  <out>/zone_tally_tables_<tag>.md   (reads <out>/zone_tally_<tag>.csv and _demo14_<tag>.csv)"""
import os, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common  # noqa: E402
common.set_data(os.environ["EXPOSURE_DATA"])
tag = sys.argv[1]; TR = Path(common.data_path("out"))
T = pd.read_csv(TR / f"zone_tally_{tag}.csv", keep_default_na=False); D = pd.read_csv(TR / f"zone_tally_demo14_{tag}.csv", keep_default_na=False)
for X in (T, D): X["small_project"] = X.small_project.astype(str) == "True"; X["medina"] = X.medina.astype(str) == "True"
NAME = {"CH": "concrete house", "villa": "villa", "apt": "apartment building", "PS": "earthen or stone", "MK": "makeshift", "AV0": "apartment or villa"}
AGE = {"young": "built from about 2004", "older": "built before about 2004", "no age group (rural)": "no age group (rural commune)", "no age split": "no age group", "": "no age group"}
CODE = {"CDN": "no code", "CDL": "low code", "CDM": "moderate code"}
L = []
cc = T[T.type.isin(["CH", "villa", "apt"])].copy(); tot = int(cc.homes.sum()); assert int(T.homes.sum()) == 7114032
cc["kind"] = [("apartment building, small project" if s else NAME[t]) for t, s in zip(cc.type, cc.small_project)]
g = cc.groupby(["code_level", "kind", "age_group"])[["outlines_with_homes", "homes"]].sum().reset_index()
L += ["## A. Parts of the code-level shares, homes in concrete buildings of the zone", "",
      f"Homes in concrete buildings: {tot:,}.", "", "| Code level | Type | Age group | Buildings with homes | Homes | Share of the homes (%) |", "|---|---|---|---|---|---|"]
for k in ("CDN", "CDL", "CDM"):
    s = g[g.code_level == k].sort_values("homes", ascending=False)
    for r in s.itertuples(): L.append(f"| {CODE[k]} | {r.kind} | {AGE[r.age_group]} | {r.outlines_with_homes:,} | {r.homes:,} | {100 * r.homes / tot:.1f} |")
    L.append(f"| {CODE[k]} | all | | {int(s.outlines_with_homes.sum()):,} | {int(s.homes.sum()):,} | {100 * s.homes.sum() / tot:.1f} |")
sh = {k: round(100 * int(g[g.code_level == k].homes.sum()) / tot, 1) for k in ("CDN", "CDL", "CDM")}; assert sh == {"CDN": 42.5, "CDL": 34.9, "CDM": 22.6}, sh
L += ["", "## B. Counts of the code rule in the zone: buildings with homes and homes by type and age group", "",
      "| Type | Age group | Buildings with homes | Homes |", "|---|---|---|---|"]
b = T.copy(); b["kind"] = [NAME[t] for t in b.type]
for r in b.groupby(["kind", "age_group"])[["outlines_with_homes", "homes"]].sum().reset_index().itertuples(): L.append(f"| {r.kind} | {AGE[r.age_group]} | {r.outlines_with_homes:,} | {r.homes:,} |")
sp = T[T.small_project]; md = T[T.medina & (T.type == "CH")]
L += ["", f"Small projects (apartment buildings of four storeys with one flat per floor above the shop floor): {int(sp.outlines_with_homes.sum()):,} buildings with {int(sp.homes.sum()):,} homes.",
      f"Houses in the historic medinas: {int(md.outlines_with_homes.sum()):,} with {int(md.homes.sum()):,} homes, {int(md[md.age_group == 'young'].homes.sum()):,} of them in the group built from about 2004.", ""]
L += ["## C. Classes by wall group, code level and storeys, ranked by homes (zone)", "", "| Wall group | Code level | Storeys | Buildings with homes | Homes | Share of the homes placed (%) |", "|---|---|---|---|---|---|"]
c = T.copy(); c["wall"] = ["earthen or stone" if t == "PS" else ("concrete and block" if t in ("CH", "villa", "apt") else "other") for t in c.type]
c["code"] = [CODE.get(k, "none") if w == "concrete and block" else "none" for k, w in zip(c.code_level, c.wall)]
q = c.groupby(["wall", "code", "storeys"])[["outlines_with_homes", "homes"]].sum().reset_index().sort_values("homes", ascending=False)
for r in q.itertuples(): L.append(f"| {r.wall} | {r.code} | {r.storeys} | {r.outlines_with_homes:,} | {r.homes:,} | {100 * r.homes / 7114032:.1f} |")
L += ["", "## D. The 14 demonstration communes: storeys of the buildings with homes, by type", "", "| Type | Storeys | Buildings with homes | Homes |", "|---|---|---|---|"]
assert int(D.homes.sum()) == 332789 and int(D.outlines_with_homes.sum()) == 172150, (int(D.homes.sum()), int(D.outlines_with_homes.sum()))
for r in D.groupby(["type", "storeys"])[["outlines_with_homes", "homes"]].sum().reset_index().itertuples(): L.append(f"| {NAME[r.type]} | {r.storeys} | {r.outlines_with_homes:,} | {r.homes:,} |")
(TR / f"zone_tally_tables_{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n"); print(tag, "tables written;", sh)
