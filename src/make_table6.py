"""make_table6.py - Table 6 'What each part adds', current-stock version only, parsed from the written outputs of the final model (no
model is run):
  commune matching: current-stock version against the building-ranking model alone (Table 5 file of make_table_heldout.py; mountain
    test, stratum weight = DESIGN WEIGHT block; development communes, block (3) of the development-set log);
  label rounds: earthen-region test, label sets V0 / V1 / V2 of the current-stock version (pooled weighted).
Differences without an interval are computed here from the printed values (AUC 3 decimals, log loss 4), so they are accurate to
+-0.001 (AUC) / +-0.0001 (log loss).
Data keys (templates with {tag}): log_dev, log_earthen_region, log_mountain.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 make_table6.py <out.md> <Table 5 md> <final tag> <mountain tag>"""
import os, sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
common.set_data(os.environ["EXPOSURE_DATA"])
F = lambda p: open(p, encoding="utf-8").read()
num = lambda s: float(s.replace("−", "-").replace("+", ""))
T5P, D1, TM = sys.argv[2:5]

# --- Table 5, three sets
T5 = F(T5P)
blocks = re.split(r"\n\| \*", T5)[1:]
assert len(blocks) == 3, len(blocks)
SETS = []
for b in blocks:
    name = b.split(" (")[0]
    r = {}
    for l in b.splitlines()[1:]:
        if not l.startswith("| "): break
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        r[c[0]] = (num(c[1].split(" [")[0]) if c[1] != "–" else None, num(c[3]))
    SETS.append((name, r["Current-stock version"], r["Building-ranking model alone"]))
assert [s[0] for s in SETS] == ["Development set", "Random-province test", "Earthen-region test"], [s[0] for s in SETS]
# --- mountain test, stratum weight (pre-registered)
M = F(common.data_path("log_mountain", tag=TM)); mb = M[M.index("=== test M, DESIGN WEIGHT"):]
def mline(key):
    l = next(x for x in mb.splitlines() if x.strip().startswith(key))
    return num(re.search(r"AUC ([0-9.]+)", l).group(1)), num(re.search(r"log loss ([0-9.]+)", l).group(1))
SETS.append(("Mountain test", mline("current-stock (V2 NATIONAL)"), mline("building-ranking model alone")))
dA = [f"{a[0] - b[0]:+.3f}" for _, a, b in SETS]; dL = [f"{a[1] - b[1]:+.4f}" for _, a, b in SETS]
# --- development communes
P = F(common.data_path("log_dev", tag=D1))
def cl(key):
    m = re.search(re.escape(key) + r"\s*: n (\d+) \| Spearman ([0-9.]+) \| mean \|diff\| ([0-9.]+)", P); return m.groups()
nat, s2 = cl("census 2024 (dwellings)    vs NATIONAL (dwelling-weighted)"), cl("census 2024 (dwellings)    vs STAGE 2 ALONE (dwelling-weighted)")
assert nat[0] == s2[0] == "235"
# --- label rounds (earthen-region test, pooled weighted, current-stock version)
Z = F(common.data_path("log_earthen_region", tag=D1)); zb = Z[Z.index("=== earthen_region POOLED, WEIGHTED (primary)"):Z.index("=== earthen_region DESERT_T")]
sizes = {v: tuple(map(lambda x: int(x.replace(",", "")), re.search(rf"stage-2 label set {v}: ([0-9,]+) labels \(PS ([0-9,]+)\)", Z).groups())) for v in ("V0", "V1", "V2")}
def zl(v):
    l = next(x for x in zb.splitlines() if x.strip().startswith(f"{v} NATIONAL "))
    c = [x.strip() for x in l.split("|")]; return num(c[1].split(" [")[0]), num(c[2].split(" [")[0])
v0, v1 = zl("V0"), zl("V1")
pr = re.search(r"paired V2 NATIONAL\s+vs V1 NATIONAL\s+\| dAUC ([+\-0-9.]+) \[([\-0-9.]+), ([\-0-9.]+)\] \| dlog loss ([+\-0-9.]+) \[([\-0-9.]+), ([\-0-9.]+)\]", zb).groups()

m = lambda x: x.replace("-", "−")
iv = lambda a, b: f"[{m(f'{float(a):.3f}')}, {m(f'{float(b):.3f}')}]"
out = [
 "**Table 6** What each part of the method adds, for the current-stock version. Differences are \"with minus without\". Intervals: 95 % "
 "commune-cluster bootstrap; the commune-matching AUC differences are computed from Table 5 (accurate to ±0.001). AUC > 0 and log "
 "loss < 0 favour the part. ES: earthen or stone",
 "",
 "| Part | Comparison | Set | Result |",
 "|---|---|---|---|",
 f"| Commune matching (Section 3.1.6) | commune earthen-or-stone share (dwelling-weighted) against the census, current-stock version and building-ranking model alone | {nat[0]} development communes | mean absolute difference {float(nat[2]):.3f} against {float(s2[2]):.3f}; Spearman correlation {float(nat[1]):.3f} against {float(s2[1]):.3f} |",
 f"| | building AUC, current-stock version minus building-ranking model alone (same buildings and labels) | development / random-province / earthen-region / mountain test | {m(' / '.join(dA))} |",
 f"| Earthen-region round labels from the earthquake zone ({sizes['V2'][0] - sizes['V1'][0]}, {sizes['V2'][1] - sizes['V1'][1]} ES) | current-stock version with and without | earthen-region test (218 buildings, weighted) | AUC {m(pr[0])} {iv(pr[1], pr[2])}; log loss {m(pr[3])} {iv(pr[4], pr[5])} |",
]
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
