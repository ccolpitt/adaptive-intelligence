#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=../../swarm/agents/perception/out7
taskset -c 11 ../../.venv/bin/python experiments/exp_096_ordered_answer.py run --out $O/a096 --seeds 9601,9603 > $O/a096.log 2>&1 &
taskset -c 12 ../../.venv/bin/python experiments/exp_096_ordered_answer.py run --out $O/b096 --seeds 9602,9604 > $O/b096.log 2>&1 &
wait
