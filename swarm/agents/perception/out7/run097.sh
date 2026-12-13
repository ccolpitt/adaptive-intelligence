#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=../../swarm/agents/perception/out7
while pgrep -f exp_096_ordered >/dev/null; do sleep 20; done
taskset -c 11 ../../.venv/bin/python experiments/exp_097_shape_colour_compose.py run --out $O/a097 --seeds 9701,9703 > $O/a097.log 2>&1 &
taskset -c 12 ../../.venv/bin/python experiments/exp_097_shape_colour_compose.py run --out $O/b097 --seeds 9702,9704 > $O/b097.log 2>&1 &
wait
