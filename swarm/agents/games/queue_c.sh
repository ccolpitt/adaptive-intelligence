#!/bin/bash
# Waits for queue B (cores 2,10) to finish, then runs the three-games experiment on those cores.
W=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games
O=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "queue.sh B" > /dev/null; do sleep 20; done
cd $W
grep -q '"done"' $O/three/three_s1.jsonl 2>/dev/null && exit 0
rm -f $O/three/three_s1.jsonl
taskset -c 2,10 $PY experiments/games_three.py --seed 1 --out $O/three --c4-games 800 > $O/three_s1.out 2>&1
