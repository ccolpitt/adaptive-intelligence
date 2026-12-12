#!/bin/bash
# usage: runs.sh SLOT   (A: cores 1,9 ; B: cores 2,10). Resumable: rerun after a stop; finished runs are skipped.
W=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games
OUT=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W
run() { # name seed plan cores
  if grep -q finished $OUT/$1.out 2>/dev/null; then return; fi
  while pgrep -f "games_run.py --name $1 " > /dev/null; do sleep 20; done
  taskset -c $4 $PY experiments/games_run.py --name $1 --seed $2 --plan "$3" --budget 50 --workers 2 --stop-when 0.95 --out $OUT >> $OUT/$1.out 2>&1
}
if [ "$1" = A ]; then C=1,9
  run carry_s1 1 small:3000,c4:3000 $C
  run scratch_s2 2 c4:3000 $C
  run carry_s3 3 small:3000,c4:3000 $C
else C=2,10
  run scratch_s1 1 c4:3000 $C
  run carry_s2 2 small:3000,c4:3000 $C
  run scratch_s3 3 c4:3000 $C
fi
