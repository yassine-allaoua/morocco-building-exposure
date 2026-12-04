"""make_table_occupancy.py - Online Resource 7, Table S7.2: home score against the labelled residential share in the occupancy test
set O, per group and area band, with the AUC and Brier score of each group, parsed from the written output of score_occupancy_test.py
(data key log_occupancy); nothing typed in. Only the home-score measures are taken.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 make_table_occupancy.py <out tag> -> <out>/table_occupancy_<out tag>.md"""
import os
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
common.set_data(os.environ["EXPOSURE_DATA"])
TR = Path(common.data_path("out"))
TR.mkdir(parents=True, exist_ok=True)
tag = sys.argv[1]
NAME = {"CASA_rural_mixed": "Casablanca-Settat, rural and mixed", "CASA_urban": "Casablanca-Settat, urban", "RIF_urban": "Rif, urban (GBA)"}
grp = None; rows = []; head = {}
for l in Path(common.data_path("log_occupancy")).read_text(encoding="utf-8").splitlines():
    m = re.match(r"^(CASA_rural_mixed|CASA_urban|RIF_urban): labelled (\d+), used (\d+)", l)
    if m:
        grp = m.group(1); head[grp] = (m.group(2), m.group(3)); continue
    if l.startswith("context"):
        grp = None; continue
    m = re.match(r"^\s+home score: weighted AUC (\S+) (\[[^\]]+\]) \| weighted mean score (\S+) \[[^\]]+\] vs labelled DWELLING share "
                 r"(\S+) (\[[^\]]+\]) \| Brier (\S+)", l)
    if m and grp:
        rows.append((grp, "all", head[grp][1], m.group(3), f"{m.group(4)} {m.group(5)}", f"{m.group(1)} {m.group(2)}", m.group(6))); continue
    m = re.match(r"^\s+(\S+): n\s+(\d+) \| mean score (\S+) vs share (\S+) \|", l)
    if m and grp:
        rows.append((grp, m.group(1), m.group(2), m.group(3), m.group(4), "", ""))
assert len(head) == 3 and sum(1 for r in rows if r[1] == "all") == 3, "parse failed"
L = ["**Table S7.2** Fresh occupancy test (set O, Section 5.4): mean home score against the labelled share of residential buildings, "
     "design-weighted, per group and footprint area band (m²); AUC and Brier score of the home score for each group. Brackets: 95 % stratified "
     "bootstrap intervals. \"Can't tell\" answers are left out (n = usable labels). Within a band every outline has the same weight.",
     "", "| Group | Area band | n | Mean score | Labelled share | AUC | Brier |", "|---|---|---:|---:|---:|---:|---:|"]
for g, b, n, sc, sh, auc, br in rows:
    L.append(f"| {NAME[g] if b == 'all' else ''} | {'all bands' if b == 'all' else b} | {n} | {sc} | {sh} | {auc} | {br} |")
txt = "\n".join(L) + "\n"; (TR / f"table_occupancy_{tag}.md").write_text(txt, encoding="utf-8", newline="\n"); print(txt)
