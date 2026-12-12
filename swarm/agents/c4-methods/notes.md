Start: Sat Dec 12 10:28:45 UTC 2026  (150 min -> due 12:58 UTC)

## Log
- 10:32 launched ppo-s1,s2 (ent 0.01, lr 3e-4) and a2c-s1,s2 (lr 5e-4, 32 games/step) on cores 3,4,11,12. Speed 24-44 games/s/core.
- 10:48 first marks (0.25 core-h, ~50k games each): standard 0.00-0.04, take 0.19-0.26, block 0.25-0.36. vs random player ~90% win but first move deterministic (entropy collapse, 0.14-0.5).
  Stopped a2c v1 (checkpoints kept: runs/a2c-s*/latest.ckpt). Started ppo2-s1,s2: soft init (policy out x0.01), ent 0.05, lr 1e-4.
- Control (search recipe, openings control seeds 101-103) at equal wall hours (loaded machine, scoring inside cycle time): see handoff table.
