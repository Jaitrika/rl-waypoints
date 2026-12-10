#!/bin/bash
# Usage: repro/cell.sh <out_dir> METHOD:TASK  -- runs one cell with seed $SEED (default 0), single-threaded.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$1; c=$2; m=${c%%:*}; t=${c#*:}; tag=$(basename "$OUT")
PY=${PY:-../.venv/bin/python}
mkdir -p logs "$OUT"
log="logs/${tag}_${m}_${t}_s${SEED:-0}${OURS_RUN_NAME:+_$OURS_RUN_NAME}.log"
if "$PY" repro/run_one.py "$m" "$t" --seed "${SEED:-0}" --out "$OUT" > "$log" 2>&1; then
  echo "DONE $m $t :: $(grep '\[repro\] wrote' "$log")"
else
  echo "FAILED $m $t (see $log): $(grep -E 'Error|Exception' "$log" | tail -1)"
fi
