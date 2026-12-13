#!/bin/bash
# time 40 games + one scoring pass for six designs, one core each
W=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
O=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs/timing
mkdir -p $O
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W
t() { taskset -c $1 $PY experiments/c4_curves.py --name t --seed 1 --games 40 --cycle 40 --out $O --time-only ${@:3} > $O/$2.txt 2>&1 & }
t 5 base
t 6 s42 --sampling-moves 42
t 7 conv5 --conv-layers 5
t 13 conv2 --conv-layers 2
t 14 c32 --channels 32
t 15 c16 --channels 16
wait
for f in $O/*.txt; do echo $f; tail -2 $f; done
