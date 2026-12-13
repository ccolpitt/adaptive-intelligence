#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
while pgrep -f "exp_075_find_the_board.py run" > /dev/null; do sleep 10; done
taskset -c 8 $PY experiments/exp_079_refine_the_board.py run --out /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out --sizes 1000 --seeds 2 > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out/exp079.log 2>&1
taskset -c 8 $PY experiments/exp_076_seeing_curriculum.py run --out /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out --seeds 6 > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out/exp076.log 2>&1
taskset -c 8 $PY experiments/exp_077_movement.py run --out /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out --seeds 3 > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out/exp077.log 2>&1
taskset -c 8 $PY experiments/exp_078_digits.py run --out /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out --seeds 3 > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out/exp078.log 2>&1
