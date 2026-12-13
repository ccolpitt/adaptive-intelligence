#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../.venv/bin/python; O=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6
while kill -0 4059208 2>/dev/null; do sleep 10; done
taskset -c 11 $PY experiments/exp_093_one_meaning_channels.py run --out $O --seeds 9301,9302 > $O/exp093.log 2>&1
taskset -c 11 $PY experiments/exp_092_count_join.py run --out $O --seeds 9202 > $O/exp092_9202.log 2>&1
taskset -c 11 $PY experiments/exp_091_count_pictures.py run --out $O --seeds 9103 > $O/exp091_9103.log 2>&1
