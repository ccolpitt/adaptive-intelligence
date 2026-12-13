#!/bin/bash
# Round seven: six runs (random draw for 4 and 42 moves, seeds 2-4), one per core. Resumable.
R=/local/home/cmcol/projects/adaptive-intelligence
W=$R/.worktrees/games
PY=$R/.venv/bin/python
O=$R/swarm/agents/games/runs/r7
mkdir -p $O
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
G=${G:-3000}
run() { core=$1; name=$2; seed=$3; shift 3
  cd $W
  grep -q finished $O/$name.out 2>/dev/null || taskset -c $core $PY experiments/c4_curves.py --name $name --seed $seed --games $G --out $O "$@" >> $O/$name.out 2>&1; }
run 5 s4_s2 2 --sampling-moves 4 &
run 6 s4_s3 3 --sampling-moves 4 &
run 7 s4_s4 4 --sampling-moves 4 &
run 13 s42_s2 2 --sampling-moves 42 &
run 14 s42_s3 3 --sampling-moves 42 &
run 15 s42_s4 4 --sampling-moves 42 &
wait
