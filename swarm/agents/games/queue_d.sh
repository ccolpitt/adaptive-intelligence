#!/bin/bash
# usage: queue_d.sh A|B. Second-stage extensions (the CAP file of 2,400 games stopped the first mixed-lessons runs).
#   A (cores 1,9): after queue A, reopen ml_s1..3 to 3,200 then to 4,000 Connect Four games.
#   B (cores 2,10): after queue C (three games), reopen scratch_s1..3 from 3,200 to 4,000.
W=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games
O=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W
ext() { # name cores seed plan tag
  n=$1; c=$2; s=$3; plan=$4; tag=$5
  of=$O/$n.ext$tag.out
  grep -q finished $of 2>/dev/null && return
  taskset -c $c $PY experiments/games_run.py --name $n --seed $s --plan "$plan" --budget 50 --workers 2 --out $O --no-cap --extend >> $of 2>&1
}
ML=ml_200_93_95_30_6
if [ "$1" = A ]; then
  while pgrep -f "queue.sh A" > /dev/null; do sleep 20; done
  for s in 1 2 3; do ext ml_s$s 1,9 $s $ML:3200 a; done
  for s in 1 2 3; do ext ml_s$s 1,9 $s $ML:4000 b; done
else
  while pgrep -f "queue.sh B" > /dev/null || pgrep -f "queue_c.sh" > /dev/null; do sleep 20; done
  for s in 1 2 3; do ext scratch_s$s 2,10 $s c4:4000 b; done
fi
