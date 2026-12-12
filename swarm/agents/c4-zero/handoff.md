# Handoff: c4-zero (written 2026-12-12 12:42 UTC; started 10:28:29, stop 12:58)

## What is running, and how far it has got

Two training runs from random weights, detached, resumable, both seed 301, 300 cycles of 200 games.
Both play three self-play games at a time and use the two exact speed settings.

| run | change | cores | at 12:40 UTC | ladder score (one look, no search) |
|---|---|---|---|---|
| `par` (exp-035) | dense heads, the exp-028 network | 8,9,10 | cycle 21, 4,200 games, 2.07 h of cycle time | last 3 mean 0.413, best 0.461 |
| `head` (exp-036) | 1x1 convolution heads | 0,1,2 | cycle 22, 4,400 games, 1.68 h | last 3 mean 0.378, best 0.438 |

Each pair of logical cores (0 and 8, 1 and 9, 2 and 10) is one real core, so the two runs share three real cores.
The machine's load average was 17 for the whole session (other agents), so cycles took 4.1 to 7 min, not the 3.5 min
the idle-machine figures suggest.

Score against games and hours (par; one seed): 0.04 at 200, 0.10 at 800, 0.23 at 2,000, 0.39 at 3,600 and 4,000,
0.46 at 4,200 games; about 0.1 h per 200 games at first, 0.11 h now. Not yet at 0.50.
**When it passes 0.60 and 0.70: I cannot say from this data.** exp-028 needed about 44,000 games for 0.705. If par
keeps its recent slope (0.04 to 0.05 per 1,000 games, which will slow) it could pass 0.60 at roughly 8,000 to
15,000 games (9 to 17 hours at the current speed). That is a guess from a slope, not a measurement.
`python swarm/agents/c4-zero/analyze.py` prints every cycle, the three older control runs beside them, and the
hours to each threshold as they are reached.

Both runs write each cycle's whole state to disk; a kill costs at most the cycle in progress.

- Alive? `swarm/agents/c4-zero/resume.sh` prints `par alive (pid ...)` / `head alive`, or restarts what is dead. Safe at any time.
- Logs: `swarm/agents/c4-zero/runs/{par,head}/log.txt`. Stores: `runs/{par,head}/store`. pids in `runs/*/pid`.
- Code: `par` runs from `.worktrees/c4-zero` (branch `swarm/c4-zero`); `head` from `.worktrees/c4-zero-head`
  (branch `swarm/c4-zero-head`, from swarm/c4-zero plus the 1x1 head). **Do not edit harness files in either worktree while
  a run is live**: the scoring workers import them fresh each cycle.
- After a reboot: run `resume.sh`.
- The one-game-at-a-time run (`main`, exp-034) was stopped after 2 cycles on purpose (below). `resume.sh main` would restart it.

## What I did, in order

1. **Merged `swarm/openings`** into swarm/c4-zero. Registry file: every line from both sides kept (`merge_registry.py`).
   `cycle_loop.py` and `policy_value.py` conflicts: both settings kept. The full test suite ran to 100% with no failure
   mark; its summary line was lost (the shell that ran it ended), so I have **not** seen the final "N passed" line.
   Four new tests (`tests/test_head_kind.py`) plus the policy-value and parallel tests pass in the head worktree.
2. **exp-030-random-openings verdict: inconclusive.** Ladder after 18 cycles, 3 seeds each: 0.409 against 0.378 (+0.031;
   bar +0.06). On positions from random play, final policies: take-the-win 0.489 against 0.333 (+0.156, passes +0.10),
   block-the-loss 0.723 against 0.630 (+0.093, misses +0.10 by 0.007). On own-play positions: take 0.667 against 0.695,
   block 0.787 against 0.838. Tactical rates are on each run's last network (n=3 per arm).
3. **Measured changes**

| change | result | evidence |
|---|---|---|
| Three games at a time in processes (exp-035) | A 200-game cycle took 4.1 to 4.2 min against 7.1 to 8.3 (ratio 0.55 under the same load; faster-loop saw 0.42 on a quieter machine). Learning per game: 0.030 below the three exp-030 control runs on average over 18 cycles, equal at cycle 17 (0.387 against 0.378). Inconclusive: one seed, the registered baseline run was stopped early. | `analyze.py`; verdict recorded |
| 1x1 convolution heads, item 0g (exp-036) | Equal to dense heads at the registered window: +0.006 at cycles 18 to 20 (bar +0.09), +0.036 over all shared cycles, +0.009 over the last five. Exact-play agreement equal (0.618 against 0.635 of decisive positions). 25% faster per cycle. Inconclusive; **not a win**, not harmful, one seed. | verdict recorded |
| Mirror images as free data | Already on in the recipe (`mirror_augmentation=True`); no change to test. | `policy_value.py` |
| Scoring less often | Not tried: scoring is under 2% of a cycle without the 200-position search score, which these runs leave off. | faster-loop handoff |

4. **Mastery proposal**: `mastery-proposal.md` (also posted). Two parts, both on positions nobody chose a policy on:
   one-look score at least 0.74 on the 120 fresh openings of ladder v2 (the eight-ply solver's own score is 0.737), and
   at least 0.90 of "decisive" positions (where moves differ in game-theoretic result) kept exactly, at least 0.97 of all,
   on at least 2,000 positions of 18 to 24 stones solved exactly. Measured: random mover 0.32, champion pol-00190 0.749,
   par net at 3,600 games 0.635, head net at 3,400 games 0.618.

## Verified and assumed

- **Verified:** the speed ratio; the score tables (read from the cycle records); the exact-play numbers come from a solver
  whose exact scores I used as given (not independently checked beyond the random mover scoring 0.32 and the champion 0.75,
  which are in the expected order). The par and head runs are from a plain random start (starting point score 0.000).
- **Assumed:** that `exact_agreement.py` builds the policy's observation the way the environment does (planes: mover's,
  opponent's; row 0 on top). The champion scoring 0.75 against random 0.32 supports it but is not a proof.
- **Not measured:** take-the-win on random-play positions for the new runs; fresh-opening ladder scores (version 2) for the
  new policies (about 2 minutes each on one core: do it at each new best); multiple seeds of anything.
- exp-034's registered milestones (cycles 56 to 60 and 146 to 150) were not tested; its verdict is `inconclusive`
  (stopped at 2 cycles; reason recorded). The long run continues as `par`.

## What should happen next

1. Leave both running. Check at about 6,000 games for `par` against the controls and against exp-028's history; the person
   wants to see it pass 0.60 and 0.70.
2. Score `par`'s best policy and `head`'s on the 120 fresh openings (ladder v2) and with
   `exact_agreement.py POLICY N OUT.json SEED STORE_ROOT` (2,000 positions, about 40 minutes at the present load).
3. Settle the three-at-a-time question properly: three seeds, one game at a time against three at a time, on the same
   code. If the staleness costs about 0.03, a pair at a time or a sliding window may keep the speed and lose less.
4. If both runs stall below 0.5, stop `head` and give its cores to a seed of the better arm.
5. One thing to decide: `head` and `par` use the same three real cores. One of them going away would speed up the other.
6. The registry now has verdicts on exp-030-random-openings, 034, 035 (on swarm/c4-zero) and 036 (on swarm/c4-zero-head
   only); merge `swarm/c4-zero-head` into `swarm/c4-zero` with `merge_registry.py` for its registry line.
7. Ideas for the log are in (i065 to i068, i095 to i097).

## Files

`swarm/agents/c4-zero/`: `resume.sh`, `analyze.py`, `exact_agreement.py`, `mastery-proposal.md`, `notes.md`, `out/` (exact-play
results), `runs/` (the two stores and logs). Experiment scripts: `experiments/exp_034_c4_zero.py`, `exp_035_parallel_selfplay.py`
in `.worktrees/c4-zero`; `experiments/exp_036_conv_heads.py` and the `head_kind` setting in `.worktrees/c4-zero-head`.
Nothing is pushed. No weight files were committed (`runs/*/store` is outside git in the main path; check before committing).
