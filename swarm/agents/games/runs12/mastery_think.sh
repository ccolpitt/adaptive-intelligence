cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1
R=swarm/agents/games/runs12
M=.worktrees/games/growing_networks/work/gamesmix/mastery.py
taskset -c 6 .venv/bin/python $M 6 200 $R/mastery_d6_think200.json > $R/mastery_d6_think200.log 2>&1 &
echo $! > $R/pid6t
taskset -c 7 .venv/bin/python $M 8 200 $R/mastery_d8_think200.json > $R/mastery_d8_think200.log 2>&1 &
echo $! > $R/pid8t
