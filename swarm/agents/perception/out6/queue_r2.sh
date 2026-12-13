#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
CORE=$1; SEED=$2
taskset -c $CORE $PY experiments/exp_095_rungs_longer.py run --out $O/r2 --seeds $SEED --part b > $O/exp095_$SEED.log 2>&1
