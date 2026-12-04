"""t9_table.py - READ-ONLY. Table 9 and the facts of the demonstration section for the 14 demonstration communes, from the base case
of the Table 8 runs (<table8_place of base>/<iso>: the age files, one row per outline with final types and homes; the placement files,
shop floors; the summaries). The 15th commune of Table 8 is not included.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 t9_table.py <tag>  -> <out>/t9_facts_<tag>.txt"""
import os, sys, json, collections
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common  # noqa: E402
from t8_common import DEMO14  # noqa: E402
common.set_data(os.environ["EXPOSURE_DATA"])
TAG = sys.argv[1]; OUTF = Path(common.data_path("out")) / f"t9_facts_{TAG}.txt"; OUTF.parent.mkdir(parents=True, exist_ok=True)
DM = pd.DataFrame(dict(iso=DEMO14, current_folder=[str(Path(common.data_path("table8_place", case="base")) / i) for i in DEMO14])); assert len(DM) == 14
A, P, S = [], [], {}
for r in DM.itertuples():
    f = Path(r.current_folder); a = pd.read_parquet(f / "age" / f"age_{r.iso}.parquet"); p = pd.read_parquet(f / "placement" / f"placement_{r.iso}.parquet")
    S[r.iso] = json.loads((f / "placement" / f"placement_{r.iso}_summary.json").read_text(encoding="utf-8"))
    assert int(a.homes.sum()) == int(S[r.iso]["homes_placed"]), (r.iso, int(a.homes.sum()), S[r.iso]["homes_placed"])
    A.append(a); P.append(p)
A = pd.concat(A, ignore_index=True); P = pd.concat(P, ignore_index=True); L = []
say = L.append
pct = lambda x, t: f"{100 * x / t:.1f}"
say(f"t9_table {TAG}: 14 communes {sorted(DM.iso)}")
say(f"outlines (age rows) {len(A):,}; types {A.type.value_counts().to_dict()}")
cs = {k: sum(int(S[i].get(k) or 0) for i in S) for k in ("census_homes", "homes_placed", "homes_without_place", "homes_without_place_pieces")}
sh = sum(int((S[i].get("zone_shanty_rule") or {}).get("shanty_homes_not_placed", 0) or 0) if isinstance(S[i].get("zone_shanty_rule"), dict) else 0 for i in S)
say(f"census homes {cs['census_homes']:,}; homes placed {cs['homes_placed']:,}; without a place {cs['homes_without_place']:,}; on joined pieces {cs['homes_without_place_pieces']:,}; shanty homes not placed {sh:,}")
H = A[A.homes > 0]; nb, nh = len(H), int(H.homes.sum())
say(f"buildings with homes {nb:,}; homes {nh:,}")
TY = [("PS", "Earthen or stone"), ("CH", "Concrete house"), ("villa", "Villa"), ("apt", "Apartment building"), ("MK", "Makeshift and other")]
other = sorted(set(H.type) - {t for t, _ in TY}); say(f"types with homes outside the five: {other}")
say("TABLE 9 | Type | Buildings with homes | % | Homes | % | Storeys | Homes CDN / CDL / CDM, %")
def code(d):
    h = d.groupby("code_level").homes.sum(); t = h.sum()
    return " / ".join(pct(h.get(c, 0), t) for c in ("CDN", "CDL", "CDM"))
for t, lab in TY:
    d = H[H.type == t]
    if not len(d): say(f"| {lab} | 0 | 0.0 | 0 | 0.0 | – | – |  (type {t}: no building with homes; outlines of the type {int((A.type == t).sum()):,})"); continue
    say(f"| {lab} | {len(d):,} | {pct(len(d), nb)} | {int(d.homes.sum()):,} | {pct(d.homes.sum(), nh)} | {int(d.storeys.min())}–{int(d.storeys.max())} | {code(d)} |")
say(f"| All types | {nb:,} | 100.0 | {nh:,} | 100.0 | {int(H.storeys.min())}–{int(H.storeys.max())} | {code(H)} |")
say(f"code levels present among homes: {H.code_level.value_counts().to_dict()}")
grp = H.type.map({"PS": "ES", "CH": "CC", "villa": "CC", "apt": "CC", "MK": "OT"})
for g in ("ES", "CC", "OT"):
    say(f"material group {g}: buildings {pct((grp == g).sum(), nb)} %, homes {pct(H.homes[grp == g].sum(), nh)} %")
st = H.storeys.round().astype(int)
say("storeys of buildings with homes: " + ", ".join(f"{k} {pct(v, nb)} %" for k, v in st.value_counts().sort_index().items()))
say(f"storeys 4-5 {pct(st.between(4, 5).sum(), nb)} %, 6+ {pct((st >= 6).sum(), nb)} %")
cc = H[H.type.isin(["CH", "villa", "apt"])]
say("concrete buildings with homes, by buildings: " + " / ".join(pct((cc.code_level == c).sum(), len(cc)) for c in ("CDN", "CDL", "CDM")))
hs = H.groupby("code_level_sensitivity").homes.sum()
say("homes, sensitivity (young houses CDM): " + " / ".join(pct(hs.get(c, 0), nh) for c in ("CDN", "CDL", "CDM")))
va = H[H.type.isin(["villa", "apt"])]; ch = H[H.type == "CH"]
say(f"villa+apt buildings with homes by age group: {va.age_group.value_counts().to_dict()}")
say(f"house buildings with homes by age group: {ch.age_group.value_counts().to_dict()}")
md = ch[ch.medina.astype(bool)]
say(f"medina houses: buildings {len(md):,}, homes {int(md.homes.sum()):,}, young homes {int(md.homes[md.age_group.astype(str).str.contains('young|2004', case=False)].sum()):,}; communes {md.iso.nunique()}; age_group values {md.age_group.value_counts().to_dict()}")
sp = H[H.small_project.astype(bool)]; say(f"small projects: buildings {len(sp):,}, homes {int(sp.homes.sum()):,}")
PH = P.merge(H[["iso", "source", "id"]], on=["iso", "source", "id"])
say(f"shop floors: all placement rows {int((P.shop_floor > 0).sum()):,}; among buildings with homes {int((PH.shop_floor > 0).sum()):,}")
fl = collections.Counter(); nfl = 0
for v in A.flag_list:
    if v is not None and len(v): nfl += 1; [fl.update([x]) for x in (list(v) if not isinstance(v, str) else v.split(";"))]
say(f"outlines with any flag (age file) {nfl:,}: {dict(fl)}")
say("PER COMMUNE | iso | outlines | buildings with homes | homes | census homes | without a place | apt bldgs | villa bldgs")
for i in sorted(DM.iso):
    a = A[A.iso == i]; h = a[a.homes > 0]
    say(f"| {i} | {len(a):,} | {len(h):,} | {int(h.homes.sum()):,} | {int(S[i]['census_homes']):,} | {int(S[i]['homes_without_place']):,} | {int((h.type == 'apt').sum()):,} | {int((h.type == 'villa').sum()):,}")
OUTF.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
