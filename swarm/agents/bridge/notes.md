# bridge notes
Started 2026-12-12 10:28:32 UTC (date -u). Due 12:58 UTC. Core 5 only.

- 10:30 claimed. Code: .worktrees/bridge/growing_networks/work/bridge/ (games.py solver+yardstick, net.py learner, lib.py loops, exp050-053).
- Method: afterstate value net, self-play (all games in lockstep), one-move negamax bootstrap, exact terminal rows, eps-greedy (0.7 best for ttt), Adam 2e-3 decaying. Policy = argmax afterstate value, no search.
- Middle game chosen: drop3 = 4x4, 3 in a row, falling pieces, 23,930 positions, first player wins. Also solved: drop4 (4x4, 4 in a row) 134,289 positions, draw; not used so far.
- Pilots (single seed): ttt rel C8 H16 eps0.5 100k games 0.991; eps0.7 200k 0.998; abs 60k 0.90 (rel 0.95-0.97).
- Queue (chain1.sh): exp050 -> exp051 -> exp052; then exp053 (Connect Four, detached) by hand.
- 12:40 all runs done; handoff.md written. exp-050..054 recorded. Nothing running.
