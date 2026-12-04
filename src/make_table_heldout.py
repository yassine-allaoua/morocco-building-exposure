"""make_table_heldout.py - Table 5 (held-out tests of the final model) and Table S6.1 (pre-registered values beside the final ones),
parsed from the written outputs of the held-out scorers; nothing typed in. Current-stock version = NATIONAL (earthen-region test: label
set V2); building-ranking model alone = STAGE 2 ALONE. Values are copied as printed (AUC and intervals 3 decimals, log loss / Brier
4 decimals); no re-rounding.
Data keys (templates with {tag}): log_dev (output of model_checks.py), log_random_province (output of eval_final.py),
log_earthen_region (output of zone_fit_earthen_region.py).
Usage: EXPOSURE_DATA=<json> python -I -X utf8 make_table_heldout.py <out.md> <final tag> [<pre-registered tag>]
(Table S6.1 only when the pre-registered tag is given)"""
import os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
common.set_data(os.environ["EXPOSURE_DATA"])
SETS = [  # (label, data key of the log, section start, section end marker, predictor prefix)
    ("Development set (unweighted)", "log_dev", "(2) predictors on the common set", "(3) commune level", ""),
    ("Random-province test (weighted)", "log_random_province", "=== random_province WEIGHTED (primary)", "=== random_province UNWEIGHTED", ""),
    ("Earthen-region test (weighted)", "log_earthen_region", "=== earthen_region POOLED, WEIGHTED (primary)", "=== earthen_region DESERT_T", "V2 "),
]
ROWS = [("Current-stock version", "NATIONAL"), ("Building-ranking model alone", "STAGE 2 ALONE"),
        ("Census-share baseline", "baseline: census commune PS"), ("GEM grid baseline", "baseline: GEM 1 km cell"),
        ("Constant baseline", "baseline: constant rate")]
TAG = sys.argv[2]
PRE = sys.argv[3] if len(sys.argv) > 3 else None
NUM = r"([+-]?(?:\d+\.\d+|nan))"
def section(tag, fn, a, b):
    s = Path(common.data_path(fn, tag=tag)).read_text(encoding="utf-8"); i = s.index(a); return s[i:s.index(b, i)]
def parse(sec, name, prefix):
    nm = name if name.startswith("baseline") else prefix + name
    m = re.search(r"^\s*" + re.escape(nm) + r"\s*\| " + NUM + r" \[([^\]]*)\] \| " + NUM + r" \[[^\]]*\] \| " + NUM + r" \[[^\]]*\]", sec, re.M)
    assert m, (nm, sec[:80])
    d = re.search(r"^\s*(?:paired )?" + re.escape(nm) + r"\s*(?:vs baseline: census commune PS\s*)?\| dAUC " + NUM + r" \[([^\]]*)\] \| dlog loss "
                  + NUM + r" \[([^\]]*)\]", sec, re.M)
    hdr = re.search(r"n (\d+) \(PS (\d+)\); every predictor available (\d+) \(PS (\d+)\)", sec)
    return {"auc": m.group(1), "ci": m.group(2), "ll": m.group(3), "brier": m.group(4),
            "dauc": d.group(1) if d else None, "dci": d.group(2) if d else None, "dll": d.group(3) if d else None, "dllci": d.group(4) if d else None}
def fmt_signed(x): return x.replace("-", "−")
def cell_auc(r): return "–" if r["auc"] == "nan" else f"{r['auc']} [{fmt_signed(r['ci'])}]"
def cell_d(v, ci): return "–" if v is None or v == "+nan" else f"{fmt_signed(v)} [{fmt_signed(ci)}]"
out = []
out.append("**Table 5** Held-out tests of the final model: AUC with its 95 % confidence interval (CI; commune-cluster bootstrap, 2,000 "
           "resamples), log loss and Brier score of P(ES) against the confident wall labels, and the differences from the census-share "
           "baseline (predictor minus baseline; AUC > 0 and log loss < 0 favour the predictor). Buildings covered by every predictor "
           "(a GEM cell within 1.5 km). ES: earthen or stone wall label\n")
out.append("| Predictor | AUC [95 % CI] | ΔAUC [95 % CI] | Log loss | Δ log loss [95 % CI] | Brier |")
out.append("|---|---|---|---|---|---|")
for lab, fn, a, b, pre in SETS:
    sec = section(TAG, fn, a, b); hdr = re.search(r"every predictor available (\d+) \(PS (\d+)\)", sec) or re.search(r"common set with every predictor available: (\d+) labels \(PS (\d+)\)",
          Path(common.data_path(fn, tag=TAG)).read_text(encoding="utf-8"))
    obs = re.search(r"\| [0-9.]+ vs ([0-9.]+)", sec) or re.search(r"mean P \(observed ([0-9.]+)\)", sec)
    out.append(f"| *{lab}: {hdr.group(1)} buildings ({hdr.group(2)} ES), observed ES share {obs.group(1)}* | | | | | |")
    for rl, nm in ROWS:
        r = parse(sec, nm, pre)
        base = nm == "baseline: census commune PS"
        out.append(f"| {rl}{'^a' if rl == 'Constant baseline' else ''} | {cell_auc(r)} | {'–' if base else cell_d(r['dauc'], r['dci'])} | {r['ll']} | "
                   f"{'–' if base else cell_d(r['dll'], r['dllci'])} | {r['brier']} |")
out.append("\n^a A constant cannot rank buildings, so it has no AUC.\n")
# Table S6.1: pre-registered beside final, current-stock version and building-ranking model alone (differences against the census baseline)
if PRE is not None:
    out.append("\n**Table S6.1** Held-out tests as pre-registered (configuration before the final storey and dwelling rules) and re-scored "
               "with the final configuration (Table 5). Same buildings, labels, weights and bootstrap\n")
    out.append("| Set and predictor | AUC pre-registered | AUC final | ΔAUC vs census, pre-registered | ΔAUC vs census, final | Δ log loss vs census, pre-registered | Δ log loss vs census, final |")
    out.append("|---|---|---|---|---|---|---|")
    for lab, fn, a, b, pre in SETS:
        s0, s1 = section(PRE, fn, a, b), section(TAG, fn, a, b)
        for rl, nm in ROWS[:2]:
            r0, r1 = parse(s0, nm, pre), parse(s1, nm, pre)
            out.append(f"| {lab.split(' (')[0]}: {rl.lower()} | {cell_auc(r0)} | {cell_auc(r1)} | {cell_d(r0['dauc'], r0['dci'])} | "
                       f"{cell_d(r1['dauc'], r1['dci'])} | {cell_d(r0['dll'], r0['dllci'])} | {cell_d(r1['dll'], r1['dllci'])} |")
Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print("\n".join(out))
