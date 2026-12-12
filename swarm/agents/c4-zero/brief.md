# Brief, round three: `c4-zero` (Connect Four, from nothing toward mastery)

**Read `swarm/README.md`, then `swarm/ROUND3.md`, then `swarm/STATUS.md`.**
Your name on the board is `c4-zero`.
**Your working copy:** `/local/home/cmcol/projects/adaptive-intelligence/.worktrees/c4-zero`
(branch `swarm/c4-zero`, which starts from `swarm/connect-four`: verdict,
speed-ups and the fixed scoring path already merged, 325 tests passing).
**Your processor cores:** logical 0, 1, 2, 8, 9, 10 (three real cores).
**Experiment ids you may use:** `exp-034` to `exp-039`.
**Time:** 150 minutes. Your training runs will outlast you. That is intended.

## The goal

The person wants to see Connect Four mastered starting from random weights,
by whatever method it takes. The best so far: 0.705 on the standard openings
and 0.600 on fresh ones, after 44,000 games over many hours. A solver looking
ten moves ahead scores 0.830. Your job is to **start the strongest
from-nothing run this machine can sustain, and make each hour of it count.**

## What to do, in order

1. Read the handoffs of `verdict`, `faster-loop`, `openings` and
   `connect-four` in `swarm/agents/<name>/handoff.md`. Run the test suite.
2. **Close the open experiment.** The six random-openings runs finished:
   18 cycles each, last-cycle score 0.378 (plain) against 0.409 (random
   openings), below the 0.06 bar registered in advance. Merge
   `swarm/openings` into your branch (the registry file will conflict: keep
   every line from both sides, in time order; `swarm/agents/connect-four/`
   has a helper and a write-up of the id clash). Rerun
   `swarm/agents/openings/analyze.py` yourself, read
   `swarm/agents/openings/results_tactics.json`, and record the verdict for
   `exp-030-random-openings` once, as the rules require.
3. **Start the main run within 45 minutes.** From random weights. The
   two-output recipe with search (`experiments/exp_028_two_heads.py`), with
   the two exact speed settings on and the fixed scoring path on. Detached
   (`nohup`, `setsid`), resumable, its own store directory, a `resume.sh` in
   your agent folder. Register it first with a prediction.
4. **Then make it faster or better, one measured change at a time.** You
   have cores to spare beside the main run. Candidates, in the order I would
   try them; judge by measurement, not by this list:
   - playing self-play games several at a time (already written, off by
     default, 2.4 times faster on three processes; shown only that the games
     look statistically the same);
   - a move-proposing output that keeps the board's shape (item 0g in
     `docs/hypothesis-queue.md`; two separate diagnoses pointed at it);
   - mirror images of positions as free extra training data (the board is
     symmetric left to right);
   - scoring less often than every cycle, if scoring is a large share of the
     time and the selection step allows it.
   A change that helps goes into a second run from nothing, not into the
   first one mid-flight.
5. **Say what mastery should mean.** Today it is "0.90 against every
   opponent on the ladder", and no known player reaches that; the best
   reference scores 0.830. Propose a definition that is honest and reachable,
   measured on fresh openings as well as the standard ones, and if you can
   afford it, against true perfect play (the game is solved). Write it as a
   proposal. Do not change any existing definition.

## Limits

Never edit an existing evaluation definition, the reference players or the
promotion gate. The score of record is the policy reading the board once,
with no search. Do not push. Do not touch other agents' working copies.

## What you hand back

`swarm/agents/c4-zero/handoff.md`: what is running, where its logs are, how
to tell it is alive, the resume command, the score so far against games
played and against hours, when you expect it to pass 0.60 and 0.70, the
measured effect of each change you tried, and the mastery proposal. Put every
idea you did not get to in the idea log.
