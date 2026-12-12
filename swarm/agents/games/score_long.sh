#!/bin/bash
# fresh-opening ladder then exact agreement (800 positions, seed 11, as for the champion) for par and head
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games
for r in par:c4zero-par-pol-00103 head:c4zero-head-pol-00150; do
  n=${r%%:*}; p=${r##*:}
  /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/score_long.py /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/c4-zero/runs/$n/store $p /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/out/fresh_$n.json > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/out/fresh_$n.log 2>&1
  /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/c4-zero/exact_agreement.py $p 800 /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/out/agree_$n.json 11 /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/c4-zero/runs/$n/store > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/out/agree_$n.log 2>&1
done
