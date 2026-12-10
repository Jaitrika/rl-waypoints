#!/bin/bash
# Usage: repro/sweep.sh <jobs> <out_dir> METHOD:TASK ...
cd "$(dirname "$0")/.."
J=$1; OUT=$2; shift 2
printf '%s\n' "$@" | xargs -P "$J" -n 1 repro/cell.sh "$OUT"
