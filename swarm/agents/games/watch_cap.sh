#!/bin/bash
# the two runs started before the cap existed (scratch_s1, scratch_s2): stop them at 2,400 Connect Four games
OUT=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs
for n in scratch_s1 scratch_s2; do
 ( while true; do
    g=$(tail -n 1 $OUT/$n/log.jsonl 2>/dev/null | python3 -c "import sys,json; print(json.loads(sys.stdin.read())['total_games']['c4'])" 2>/dev/null || echo 0)
    if [ "${g:-0}" -ge 2400 ]; then pkill -f "games_run.py --name $n " ; echo "stopped at cap" >> $OUT/$n.out; break; fi
    sleep 20; done ) &
done
wait
