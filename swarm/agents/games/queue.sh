#!/bin/bash
# usage: queue.sh A|B  (A: cores 1,9; B: cores 2,10). Resumable: finished runs are skipped.
W=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games
O=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W
run() { # name cores seed plan extra...
  n=$1; c=$2; s=$3; plan=$4; shift 4
  of=$O/$n.out; case "$*" in *--extend*) of=$O/$n.ext.out;; esac
  grep -q finished $of 2>/dev/null && return
  while pgrep -f "games_run.py --name $n " >/dev/null; do sleep 20; done
  taskset -c $c $PY experiments/games_run.py --name $n --seed $s --plan "$plan" --budget 50 --workers 2 --out $O "$@" >> $of 2>&1
}
if [ "$1" = A ]; then C=1,9
  run mix_s2 $C 2 mix_200_50:1600
  run ml_s1 $C 1 ml_200_93_95_30_6:3200 --init $O/carry_s1/after_small.pt
  run ml_s3 $C 3 ml_200_93_95_30_6:3200 --init $O/carry_s3/after_small.pt
else C=2,10
  run mix_s3 $C 3 mix_200_50:1600
  run ml_s2 $C 2 ml_200_93_95_30_6:3200 --init $O/carry_s2/after_small.pt
  for s in 1 2 3; do run scratch_s$s $C $s c4:3200 --no-cap --extend; done
fi
