#!/bin/bash
# usage: runs3d/batch3d_holdout.sh <jobs file> <parallel>; each line: <held-out dish> <name> <run.py args...>
# New-dish transfer: the dish is absent from training/validation and present in every test task.
cd "$(dirname "$0")/.."
JOBS="$1"; PAR="$2"
run() { dish="$1"; name="$2"; shift 2; cmd.exe /c "set SCHED_SIM=breakfast3d&& set SCHED_HAZARD=medium&& set SCHED_HOLDOUT=$dish&& python -B run.py --output runs3d/$name $*" > "runs3d/$name.log" 2>&1; echo "done $name" >> runs3d/batch_holdout.log; }
export -f run
xargs -P "$PAR" -L 1 bash -c 'run "$@"' _ < "$JOBS"
echo ALL_DONE >> runs3d/batch_holdout.log
