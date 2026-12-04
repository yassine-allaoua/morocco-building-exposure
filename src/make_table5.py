"""make_table5.py - Table 5 (compact) and Table S5.2 (full) from the written outputs, nothing typed in. The three province sets come
from make_table_heldout.py (run on <final tag>); the mountain test from the mountain scorer's output (data key log_mountain, a template
with {tag}; block "test M, DESIGN WEIGHT", the stratum weight pre-registered as main).
Usage: EXPOSURE_DATA=<json> python -I -X utf8 make_table5.py <final tag> <mountain tag> <out stem>
-> <out>/<out stem>_full.md (Table S5.2 rows) and <out>/<out stem>_compact.md (Table 5 rows)"""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
common.set_data(os.environ["EXPOSURE_DATA"])
TR = Path(common.data_path("out"))
TR.mkdir(parents=True, exist_ok=True)
TAG, TM, STEM = sys.argv[1:4]
tmp = TR / f"_tmp_heldout_{TAG}.md"
subprocess.run([sys.executable, "-I", "-X", "utf8", str(HERE / "make_table_heldout.py"), str(tmp), TAG], check=True, capture_output=True)
rows = [l for l in tmp.read_text(encoding="utf-8").splitlines() if l.startswith("| ")]
tmp.unlink()
end = next((i for i, l in enumerate(rows) if l.startswith("| Set and predictor")), len(rows))   # Table S6.1 follows when written
body = rows[1:end]          # header (the separator line starts "|-"), then the three sets
assert body[0].startswith("| *Development set") and sum(l.startswith("| *") for l in body) == 3, body[:2]
M = Path(common.data_path("log_mountain", tag=TM)).read_text(encoding="utf-8")
mb = M[M.index("=== test M, DESIGN WEIGHT"):]
mb = mb[:mb.index("\n===", 5)] if "\n===" in mb[5:] else mb
h = re.search(r"every predictor available (\d+) \(earthen or stone (\d+)\)", mb)
obs = re.search(r"vs observed ([\d.]+)", mb).group(1)
mn = lambda s: s.replace("-", "−")
def line(lab):
    m = re.search(r"^  " + re.escape(lab) + r"\s*\| AUC (\S+) \[([^\]]+)\] \| log loss (\S+) \[[^\]]+\] \| Brier (\S+)", mb, re.M)
    assert m, lab
    return m.groups()
def paired(lab):
    m = re.search(r"^  paired " + re.escape(lab) + r"\s*- census share \| dAUC (\S+) \[([^\]]+)\] \| dlog loss (\S+) \[([^\]]+)\]", mb, re.M)
    assert m, lab
    return m.groups()
P = [("Current-stock version", "current-stock (V2 NATIONAL)"), ("Building-ranking model alone", "building-ranking model alone"),
     ("Census-share baseline", "baseline: census commune PS"), ("GEM grid baseline", "baseline: GEM 1 km cell"), ("Constant baseline^a", "baseline: constant rate")]
mrows = [f"| *Mountain test (weighted^b): {h.group(1)} buildings ({h.group(2)} ES), observed ES share {obs}* | | | | | |"]
for lab, key in P:
    auc, ci, ll, br = line(key)
    a = "–" if auc == "nan" else f"{auc} [{ci}]"
    if lab == "Census-share baseline":
        da = dl = "–"
    else:
        d = paired(key)
        da = "–" if "nan" in d[0] else f"{mn(d[0])} [{mn(d[1])}]"
        dl = f"{mn(d[2])} [{mn(d[3])}]"
    mrows.append(f"| {lab} | {a} | {da} | {ll} | {dl} | {br} |")
full = body + mrows
comp = []
for l in full:
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if c[0].startswith("*"):
        comp.append(f"| {c[0]} |  |  |  |  |")
        continue
    auc = c[1].split(" [")[0]
    comp.append(f"| {c[0]} | {auc} | {c[2]} | {c[3]} | {c[4]} |")
(TR / f"{STEM}_full.md").write_text("\n".join(full) + "\n", encoding="utf-8", newline="\n")
(TR / f"{STEM}_compact.md").write_text("\n".join(comp) + "\n", encoding="utf-8", newline="\n")
print("\n".join(comp))
