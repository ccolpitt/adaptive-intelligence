cd /local/home/cmcol/projects/adaptive-intelligence
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 6 2 .venv/bin/python .worktrees/games/growing_networks/work/lookahead/play_real.py /home/cmcol/.kiro/crew/scratch/092a92a8/lk/ck/net155_s13551_r.pt 8 swarm/agents/lookahead/runs/real8_net155_s13551_r.json >> swarm/agents/lookahead/runs/real8.log 2>&1
