# Handoff: c4-methods (round three)

Started 10:28 UTC, written 12:48 UTC. Branch `swarm/c4-methods` (worktree `.worktrees/c4-methods`), 4 commits, nothing pushed.
Code: `experiments/exp_040_policy_gradient.py` (PPO and A2C), `exp_040_register.py`, `exp_042_head_start.py`.
Verdicts recorded: exp-040 refuted, exp-041 inconclusive, exp-042 inconclusive.

## The answer
Per core-hour on this machine, plain policy-gradient self-play (no search) is slower than the search recipe, and it did not
give the search recipe a measurable head start. I would back the search-trained recipe for the long run. The policy-gradient
curve is rising (see table) and is not at a plateau, so "levels off lower" is not shown, only "starts slower".

## Table: score of record (standard 14 openings, no search) at equal core-hours
Policy gradient: core-hours = CPU time of the training process, scoring excluded. Search recipe: wall hours of each cycle
including its own ladder scoring, on the same loaded machine (load average 18), so it is if anything charged more.

| method | seeds | 0.25 h | 0.5 h | 1 h | 2 h | 4 h |
|---|---|---|---|---|---|---|
| search recipe from nothing (openings control) | 3 | 0.074 (1 seed) | 0.037 | 0.114 | 0.148 | 0.280 |
| PPO, plain (ent 0.01, lr 3e-4) | 2 | 0.00, 0.03 | 0.012, 0.048 | not run | | |
| A2C, plain (ent 0.01, lr 5e-4) | 2 | 0.00, 0.036 | stopped | | | |
| PPO, soft start, ent 0.05, lr 1e-4 ("ppo2") | 2 | 0.042, 0.024 | 0.036, 0.024 | **0.101, 0.042** | still running | |
| ppo2 + random opening moves ("ppo3") | 1 | 0.054 | running | | | |
| ppo2 + shaping -0.01 per move | 1 | 0.036 | 0.036 | | | |
| ppo2 + shaping +0.05 for a new open three | 1 | 0.039 | 0.030 | | | |
| search recipe started from PPO 0.5 h weights | 1 | cycle 0..5 (200 games each): 0.048 0.074 0.065 0.116 0.155 0.217 | | | | |

Fresh-openings score (version 2 headline), take-win and block rates: `python swarm/agents/c4-methods/analyze.py`.
Examples at ppo2 1 h: fresh 0.113 / 0.057, take 0.45 / 0.44, block 0.59 / 0.56. The champion's rates are near 0.9.
The 2 h and 4 h columns were not reached: the machine was shared (load 18), so one core-hour took about 2 hours of wall time.

## How the numbers were obtained
- PG: each run is one process on one pinned core, 24-44 games/s (about 20,000 games per 0.25 core-h, 80,000 by 1 h), scored on
  `FreshOpeningsLadderBenchmark` (one pass gives standard and fresh score), move head only, plus 400 random-play games for take/block.
  One reading of the 168 standard games has a spread of about 0.06; with 2 seeds, differences below about 0.05 are not distinguishable.
- Search recipe curve: the three openings control runs (seeds 101-103), cycle records, wall time summed per cycle, last finished
  cycle at or before each hour. I did not rerun it. Its cycles took 10-30 min each on the same kind of loaded cores.
- Head start: `exp_042_head_start.py`, rubric r005 imported from exp-033 unchanged, `fast_inference` on (exact), seed 301, 6 cycles x
  200 games, from ppo-s2's 0.5 h weights (standard 0.048). Wall 1.2 h. Compare with control cycle means 0.041 0.065 0.089 0.123 0.145 0.147.
  Only cycle 5 is above the control (+0.07, about one seed spread); the 0.5 core-h of PPO is extra cost. 1 seed.
- Shaping: 1 seed, 0.5 h, not 1 h and 2 seeds as registered. The test could not see 0.05.

## What I found
1. First PPO/A2C (soft-init off): the policy collapses to one deterministic opening within about 10 minutes (entropy 0.14-0.5), beats a random
   mover about 90% of the time, but scores about 0 on the ladder (take-win 0.2, block 0.3).
2. Soft start (move head x0.01), entropy 0.05, lr 1e-4 keeps entropy near 0.8-1.0 and the score rises: 0.04 at 0.5 h, 0.10/0.04 at 1 h.
3. Training only against a random mover (probe, 0.03 core-h): 0.00. Learning to beat random does not give ladder strength.
4. Neither shaping arm moved the score at 0.5 h.

## Assumed / not verified
- PPO details are from memory of standard recipes (GAE 0.95, clip 0.2, BatchNorm frozen during the update with statistics refreshed first). I did not tune beyond the one entropy/lr change; a better-tuned PG could be faster. The first mark of a new setup took 15+ minutes, so I could try only two setups.
- `flush_denormals` was not used by PG runs. The head-start run used no flush.
- A2C v2 (soft start) was never run. A2C vs PPO is untested beyond 0.25 h of the plain setup.
- The control curve is wall time on a loaded machine; PG is CPU time. Both ran on cores paired as hyperthreads.

## Still running (detached; die with the runtime)
`swarm/agents/c4-methods/launch.sh` resumes whatever is dead (stopped runs are commented out: ppo-s1, ppo-s2, a2c-s1/s2 resume by uncommenting).
Alive at writing: ppo2-s1, ppo2-s2 (marks 2, 3, 4 h into `runs/<name>/scores.jsonl`), ppo3-s1 (0.5 h mark pending). Cores 11, 12.
shape-* and hs-* finished. Read results: `python swarm/agents/c4-methods/analyze.py`. Weights are in `runs/*/milestone-*h.pt` and
`latest.ckpt` (never commit them). Register verdict for anything new under a new id (040-049 range is free from exp-043).

## What I would do next
1. Let ppo2 reach 2 and 4 core-hours (the curve is rising); that decides whether PG is "slower" or "lower".
2. Head start with 3 seeds, from ppo2's 1 h weights (stronger start), and measure both cycles and core-hours.
3. Ideas logged: i075 (random mover first, then selves), i076 (random openings in PG training, ppo3 is the first look), i077 (tiny search target).
