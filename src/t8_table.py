"""t8_table.py - Table 8 on the 15 communes from the outputs of t8_place.py (every case whose 15 communes are done). Two blocks per
scope (all 15, urban, mixed, rural):
  HOMES block: shares of the homes placed by storeys of their building (1 / 2 / 3+), by class, code level of homes in concrete
    buildings; homes placed; census homes not placed (shanty homes not placed + homes without a place + pieces); apartment buildings
    with homes and flats per building.
  BUILDINGS block (weighted count: every outline with a residential type in the age file, counted with its residential weight
    n_res_bld; the outlines the placement removed, type NR_removed, are out, so the urban outlines under 20 m2 are not counted):
    weighted buildings, outlines with homes (typed outlines with at least one home) beside them, storey shares 1 / 2 / 3+, wall groups.
  t8_counts.csv also keeps two frame sums, dw_before_w (n_res_bld x dw_070) and dw_before (dw_070); the table does not print them.
Base row cross-check (when the data key zone_numbers_communes is given): the per-commune file of zone_numbers_every_building.py on the
final placement.
Writes <out>/t8_counts.csv and <out>/t8_table_<stamp>.md. Usage: EXPOSURE_DATA=<json> python -I -X utf8 t8_table.py"""
import os, sys, json, time
os.environ["NUMEXPR_MAX_THREADS"] = "1"
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from t8_common_rules import *      # noqa: F401,F403
from t8_common_rules import common, CASES, ISOS, LABEL, NEWKEY, frame_case, frame_dir, place_dir   # noqa: E402
OUTD = Path(common.data_path("out"))
OUTD.mkdir(parents=True, exist_ok=True)
GRP = {"PS": "ES", "CH": "CC", "villa": "CC", "apt": "CC", "AV0": "CC", "MK": "OT"}; K = ["source", "id"]


def counts(case, iso):
    pf = place_dir(case) / iso; fo = frame_dir(case, iso)
    A = pd.read_parquet(pf / "age" / f"age_{iso}.parquet"); A["id"] = A.id.astype(str)
    SM = json.loads((pf / "placement" / f"placement_{iso}_summary.json").read_text(encoding="utf-8"))
    F = pd.read_parquet(fo / "exposure_final.parquet", columns=K + ["n_res_bld", "census_type"]); F["id"] = F.id.astype(str)
    O = pd.read_parquet(fo / "occupancy_sys.parquet", columns=["dw_070", "n_res_bld"])
    A = A.merge(F, on=K, how="left", validate="1:1"); assert A.n_res_bld.notna().all() and len(A) == len(F)
    assert (A.homes[~A.type.isin(list(GRP))] == 0).all()
    B = A[A.type.isin(list(GRP))].copy(); B["g"] = B.type.map(GRP); s = np.round(B.storeys.values).astype(int); w = B.n_res_bld.values.astype(float); h = B.homes.values.astype(int)
    sh_ = SM.get("zone_shanty_rule") or {}; hm = SM.get(NEWKEY) or {}
    r = dict(case=case, iso=iso, ctype=str(F.census_type.iloc[0]), W=float(w.sum()), n_H=int((h > 0).sum()), homes=int(h.sum()), census_homes=SM.get("census_homes"),
             shanty_not_placed=int(sh_.get("shanty_homes_not_placed") or 0), without_place=int(SM.get("homes_without_place") or 0),
             pieces_not_placed=int(SM.get("homes_without_place_pieces") or 0), dw_before_w=float((O.dw_070 * O.n_res_bld).sum()), dw_before=float(O.dw_070.sum()),
             n_apt=int(((B.type == "apt") & (B.homes > 0)).sum()), n_villa=int((B.type == "villa").sum()), removed=int((A.type == "NR_removed").sum()),
             m50_applied=bool(hm.get("applied")), m50_to_houses=int(hm.get("to_houses") or 0), m50_not_placed=int(hm.get("not_placed") or 0))
    for k, m in (("1", s <= 1), ("2", s == 2), ("3p", s >= 3)): r[f"h_st{k}"] = int(h[m].sum()); r[f"W_st{k}"] = float(w[m].sum())
    for t in ("PS", "CH", "villa", "apt", "MK"): r[f"h_{t}"] = int(h[(B.type == t).values].sum())
    for k in ("ES", "CC", "OT"): r[f"h_{k}"] = int(h[(B.g == k).values].sum()); r[f"W_{k}"] = float(w[(B.g == k).values].sum())
    Cc = B[(B.g == "CC") & (B.homes > 0)]
    for col, tag in (("code_level", "code"), ("code_level_sensitivity", "codeS")):
        assert set(Cc[col].unique()) <= {"CDN", "CDL", "CDM"}
        for k in ("CDN", "CDL", "CDM"): r[f"{tag}_{k}"] = int(Cc.homes[Cc[col] == k].sum())
    return r


WC = [c for c in CASES if all((place_dir(c) / i / "done.json").exists() for i in ISOS)]
D = pd.DataFrame([counts(c, i) for c in WC for i in ISOS]); D.to_csv(OUTD / "t8_counts.csv", index=False); L = []
# cross-check of the base row with the per-commune file of zone_numbers_every_building.py
NSF = Path(common.data_path("zone_numbers_communes")) if "zone_numbers_communes" in common.DATA else None; X = []
if "base" in WC and NSF is not None and NSF.exists():
    N = pd.read_csv(NSF).set_index("iso"); b = D[D.case == "base"].set_index("iso")
    for i in ISOS:
        n = N.loc[i]; q = b.loc[i]
        pairs = dict(W=(q.W, n.n_W), n_H=(q.n_H, n.n_H), homes=(q.homes, n.homes_placed), without_place=(q.without_place, n.homes_without_place), shanty=(q.shanty_not_placed, n.shanty_homes_not_placed),
                     apt_blocks=(q.n_apt, n.n_H_apt), st1=(q.h_st1, n.homes_st_ALL_1), st2=(q.h_st2, n.homes_st_ALL_2),
                     st3p=(q.h_st3p, n.homes_st_ALL_3 + n["homes_st_ALL_4-7"] + n["homes_st_ALL_>7"]),
                     **{f"code_{k}": (q[f"code_{k}"], n[f"code_main_homes_{k}"]) for k in ("CDN", "CDL", "CDM")})
        d = {k: (float(a), float(c)) for k, (a, c) in pairs.items() if abs(float(a) - float(c)) > 1e-6}
        X.append((i, d))
    nd = sum(bool(d) for _, d in X)
    L += [f"Cross-check of the base row with the per-commune numbers of the final placement ({NSF.name}), 12 quantities per commune: {'all equal on the 15' if nd == 0 else f'{nd} communes differ'}", ""]
    L += [f"  {i}: {d}" for i, d in X if d]
def sh(a, f="{:.1f}"): a = np.asarray(a, float); return " / ".join(f.format(100 * x) for x in a / a.sum()) if a.sum() > 0 else "-"
def hline(d, b, code="code"):
    npl = d.shanty_not_placed + d.without_place + d.pieces_not_placed
    return (f"{sh([d.h_st1.sum(), d.h_st2.sum(), d.h_st3p.sum()])} | {sh([d[f'h_{t}'].sum() for t in ('PS', 'CH', 'villa', 'apt', 'MK')])} | "
            f"{sh([d[f'{code}_{k}'].sum() for k in ('CDN', 'CDL', 'CDM')])} | {int(d.homes.sum()):,} | {int(npl.sum()):,} ({int(d.without_place.sum()):,}) | "
            f"{int(d.n_apt.sum()):,} | {d.h_apt.sum() / max(d.n_apt.sum(), 1):.1f} | {int(d.m50_to_houses.sum()):,} / {int(d.m50_not_placed.sum()):,}")
def wline(d, b):
    return (f"{d.W.sum():,.0f} | {int(d.n_H.sum()):,} | {sh([d.W_st1.sum(), d.W_st2.sum(), d.W_st3p.sum()])} | {sh([d[f'W_{k}'].sum() for k in ('ES', 'CC', 'OT')])}")
HH = ("| Case | Homes by storeys of their building, % (1 / 2 / 3+) | Homes by class, % (earthen or stone / concrete house / villa / apartment building / makeshift) | "
      "Homes in concrete buildings by code level, % (none / low / moderate) | Homes placed | Census homes not placed (of which without a place) | "
      "Apartment buildings with homes | Flats per apartment building | 50 m2 rule: flats moved to houses / not placed |\n|---|---|---|---|---|---|---|---|---|")
HW = ("| Case | Residential buildings (weighted count) | Outlines with homes | Buildings by storeys, % (1 / 2 / 3+) | Buildings by wall group, % (earthen or stone / concrete / other) |\n"
      "|---|---|---|---|---|")
L = [f"# Table 8 on the 15 communes, final rules (urban outlines under 20 m2 removed; no flat under 50 m2), t8_table.py, "
     f"{time.strftime('%Y-%m-%d %H:%M')}; cases {WC}", ""] + L
for scope in ("all 15", "urban", "mixed", "rural"):
    for title, HDR, fn in (("homes placed", HH, "h"), ("residential buildings, weighted count", HW, "w")):
        L += [f"## {scope}: {title}", "", HDR]
        for c in WC:
            d = D[D.case == c]; b = D[D.case == "base"]
            if scope != "all 15": d, b = d[d.ctype == scope], b[b.ctype == scope]
            L.append(f"| {LABEL[c]} | {hline(d, b) if fn == 'h' else wline(d, b)} |")
            if c == "base" and fn == "h": L.append(f"| Code level: concrete houses built from about 2004 at moderate code | {hline(d, b, 'codeS')} |")
        L.append("")
out = OUTD / f"t8_table_{time.strftime('%Y%m%d_%H%M%S')}.md"; out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L[:14])); print("written", out)
