cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
R=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
taskset -c 6 $PY gen_positions.py champion 2000 13501 $R/pos_champion_13501.json > $R/pos_champion.log 2>&1
taskset -c 6 $PY gen_positions.py random 800 13502 $R/pos_random_13502.json > $R/pos_random.log 2>&1
