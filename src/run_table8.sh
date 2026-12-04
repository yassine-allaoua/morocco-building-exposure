#!/bin/bash
# run_table8.sh - the Table 8 runs on the 15 communes. Base case first: placement + ages (t8_place.py), then its checks (t8_check.py);
# if the base fails nothing else runs. Then each case: placement + ages -> checks; a failed case is skipped and the next goes on. Every
# step is resumable (done files). Then the tables: t8_table.py (Table 8) and t9_table.py (Table 9, demonstration communes).
# Frames and heights of the cases are inputs (data keys table8_frame, table8_heights).
# Usage: EXPOSURE_DATA=<json> LOGDIR=<folder> [PYTHON=<python>] bash run_table8.sh [cases]
cd "$(dirname "$0")" || exit 1
P="${PYTHON:-python} -I -X utf8"
: "${EXPOSURE_DATA:?set EXPOSURE_DATA}"; : "${LOGDIR:?set LOGDIR}"
mkdir -p "$LOGDIR"; LOG="$LOGDIR/run_table8.log"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
CASES="${*:-lo hi w6 h3 vs enl jlo jhi sfr}"
say "queue start: base $CASES"
$P t8_place.py base workers=3 > "$LOGDIR/base_stdout_place.txt" 2>&1 || { say "base place FAILED"; tail -5 "$LOGDIR/base_stdout_place.txt" >> "$LOG"; exit 1; }
$P t8_check.py base > "$LOGDIR/base_stdout_check.txt" 2>&1 || { say "base CHECK FAILED: queue stopped"; tail -25 "$LOGDIR/base_stdout_check.txt" >> "$LOG"; exit 1; }
tail -2 "$LOGDIR/base_stdout_check.txt" >> "$LOG"; say "base done, checks passed"
for c in $CASES; do
  say "$c place start"; $P t8_place.py "$c" workers=3 > "$LOGDIR/${c}_stdout_place.txt" 2>&1 || { say "$c place FAILED"; tail -5 "$LOGDIR/${c}_stdout_place.txt" >> "$LOG"; continue; }
  $P t8_check.py "$c" > "$LOGDIR/${c}_stdout_check.txt" 2>&1 || { say "$c CHECK FAILED"; tail -22 "$LOGDIR/${c}_stdout_check.txt" >> "$LOG"; continue; }
  tail -2 "$LOGDIR/${c}_stdout_check.txt" >> "$LOG"; say "$c done"
done
$P t8_table.py > "$LOGDIR/stdout_t8_table.txt" 2>&1 && say "Table 8 written" || say "t8_table FAILED"
$P t9_table.py final > "$LOGDIR/stdout_t9_table.txt" 2>&1 && say "Table 9 written" || say "t9_table FAILED"
say "queue ALL DONE"
