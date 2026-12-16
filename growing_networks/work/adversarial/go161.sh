cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/adversarial
P="env OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 7 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run161.py"
for s in 13620 13621 13622 13623; do for a in P3 P1 P2 P0 A; do $P $s $a; done; done
