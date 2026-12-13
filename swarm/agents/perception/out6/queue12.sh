#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../.venv/bin/python; O=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6
while kill -0 4051526 2>/dev/null; do sleep 10; done
taskset -c 12 $PY experiments/exp_094_rungs.py run --out $O --seeds 9401 > $O/exp094_9401.log 2>&1
taskset -c 12 $PY experiments/exp_092_count_join.py run --out $O --seeds 9201 > $O/exp092_9201.log 2>&1
taskset -c 12 $PY experiments/exp_091_count_pictures.py run --out $O --seeds 9102 > $O/exp091_9102.log 2>&1
taskset -c 12 $PY experiments/exp_094_rungs.py run --out $O --seeds 9402 > $O/exp094_9402.log 2>&1
