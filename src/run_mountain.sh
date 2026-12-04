#!/bin/bash
# run_mountain.sh REF_SUFFIX - the mountain test with the final configuration, run twice, with checks:
#   mountain_scores_dump.py (heldout_rerun.py earthen_region job + the mountain read-out) and score_mountain_run.py, for runs a and b;
#   CHECK label tables: zone_fit_earthen_region<suffix>.txt of each run vs the earthen_region run of heldout_rerun.py (suffix REF_SUFFIX);
#   CHECK dump a == b; CHECK score a vs b. Data json named by EXPOSURE_DATA; outputs and run_mountain.log in its 'out' folder.
set -u
cd "$(dirname "$0")"
REF=$1
export NUMEXPR_MAX_THREADS=1
PY="python -I -X utf8"
OUTD=$($PY -c "import os, sys; sys.path.insert(0, '.'); import common; common.set_data(os.environ['EXPOSURE_DATA']); print(common.data_path('out'))")
L=$OUTD/run_mountain.log; : > "$L"
for r in a b; do
  echo "$(date +%H:%M:%S) dump $r start" >> "$L"
  $PY mountain_scores_dump.py _mountain_$r > "$OUTD/mountain_dump_$r.stdout" 2>&1 || { echo "dump $r FAILED" >> "$L"; exit 1; }
  echo "$(date +%H:%M:%S) dump $r done" >> "$L"
  g=$(diff <(grep -v -E "${REF}|_mountain_$r|MOUNTAIN DUMP" "$OUTD/zone_fit_earthen_region${REF}.txt") <(grep -v -E "${REF}|_mountain_$r|MOUNTAIN DUMP" "$OUTD/zone_fit_earthen_region_mountain_$r.txt") | wc -l)
  echo "CHECK label tables mountain_$r vs ${REF}: differing lines $g" >> "$L"
  $PY score_mountain_run.py $r _mountain_$r > "$OUTD/score_mountain_run_$r.stdout" 2>&1 || { echo "score $r FAILED" >> "$L"; exit 1; }
  echo "$(date +%H:%M:%S) score $r done" >> "$L"
done
$PY -c "
import os, sys
import pandas as pd
a = pd.read_parquet(os.path.join(sys.argv[1], 'mountain_scores_mountain_a.parquet')); b = pd.read_parquet(os.path.join(sys.argv[1], 'mountain_scores_mountain_b.parquet'))
print('CHECK dump a == b:', a.equals(b), len(a))" "$OUTD" >> "$L"
echo "CHECK score a vs b differing lines: $(diff <(grep -v '_mountain_' "$OUTD/score_mountain_run_a.txt") <(grep -v '_mountain_' "$OUTD/score_mountain_run_b.txt") | wc -l)" >> "$L"
echo "$(date +%H:%M:%S) ALL DONE" >> "$L"
