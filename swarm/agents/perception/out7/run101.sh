#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=../../swarm/agents/perception/out7
P=../../.venv/bin/python
while pgrep -f "runrest.sh|exp_099|exp_100" >/dev/null; do sleep 15; done
taskset -c 11 $P experiments/exp_101_colour_blind_shape.py run --out $O/a101 --seeds 10101,10103 > $O/a101.log 2>&1 &
taskset -c 12 $P experiments/exp_101_colour_blind_shape.py run --out $O/b101 --seeds 10102,10104 > $O/b101.log 2>&1 &
wait
