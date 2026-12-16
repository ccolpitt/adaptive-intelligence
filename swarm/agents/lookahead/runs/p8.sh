cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
CK=/home/cmcol/.kiro/crew/scratch/092a92a8/lk/ck
R=swarm/agents/lookahead/runs
for r in 1 2; do taskset -c 6 $PY .worktrees/games/growing_networks/work/lookahead/play_real.py $CK/net155_s13550_r$r.pt 8 $R/real8_net155_s13550_r$r.json >> $R/real8.log 2>&1; done
