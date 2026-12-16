cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/adversarial
P="env OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 7 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run162.py"
for s in 13610 13611 13612 13613; do for g in ttt d43k3; do for r in base epsdown endfirst pool opening; do $P $s $g $r; done; done; done
