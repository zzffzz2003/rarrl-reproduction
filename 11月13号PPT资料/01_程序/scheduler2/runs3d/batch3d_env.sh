#!/bin/bash
# usage: runs3d/batch3d_env.sh <jobs file> <parallel>; each line: <hazard level> <budget scale> <name> <run.py args...>
cd "$(dirname "$0")/.."
JOBS="$1"; PAR="$2"
run() { lvl="$1"; bud="$2"; name="$3"; shift 3; cmd.exe /c "set SCHED_SIM=breakfast3d&& set SCHED_HAZARD=$lvl&& set SCHED_BUDGET=$bud&& python -B run.py --output runs3d/$name $*" > "runs3d/$name.log" 2>&1; echo "done $name" >> runs3d/batch_extra.log; }
export -f run
xargs -P "$PAR" -L 1 bash -c 'run "$@"' _ < "$JOBS"
echo ALL_DONE >> runs3d/batch_extra.log
