cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/adversarial
P="env OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 7 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run160.py"
for s in 13600 13601 13602 13603; do for m in alone fixed spaced rr; do $P $s $m; done; done
for s in 13600 13601 13602; do $P $s chooser; done
