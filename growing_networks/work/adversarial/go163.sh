cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/adversarial
P="env OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 7 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run163.py"
for s in 13630 13631 13632 13633 13634 13635; do for r in base opening pool openpool; do $P $s d44k4 $r; done; done
