cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
R=swarm/agents/lookahead/runs
M=.worktrees/games/growing_networks/work/gamesmix/mastery.py
for d in 2 4 10; do
  taskset -c 5 .venv/bin/python $M $d 0 $R/mastery_d${d}_think0.json > $R/mastery_d${d}_think0.log 2>&1
done
