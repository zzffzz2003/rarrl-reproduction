#!/bin/bash
# usage: runs3d/batch3d.sh <jobs file> <parallel>; each line: <hazard level> <name> <run.py args...>
# Trains on the aligned simulator (breakfast3d) with the given hazard level (medium / low).
cd "$(dirname "$0")/.."
JOBS="$1"; PAR="$2"
run() { lvl="$1"; name="$2"; shift 2; cmd.exe /c "set SCHED_SIM=breakfast3d&& set SCHED_HAZARD=$lvl&& python -B run.py --output runs3d/$name $*" > "runs3d/$name.log" 2>&1; echo "done $name" >> runs3d/batch.log; }
export -f run
xargs -P "$PAR" -L 1 bash -c 'run "$@"' _ < "$JOBS"
echo ALL_DONE >> runs3d/batch.log
