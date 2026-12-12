Start: Sat Dec 12 00:44:58 UTC 2026

# Notes (verdict)

Start time: Sat Dec 12 00:44:51 UTC 2026 (150 minutes -> stop by 03:14 UTC).
Cores 0,1. Python: repo .venv. Worktree: .worktrees/verdict (branch swarm/verdict).

## Done
- pytest in worktree: all pass (log: pytest.log).
- Recheck of 220 L5 cycles: recheck.py. 160 events, one check, 8400 = 200x42. 0 hold now.
- Champion search measurements: measure.py -> out/*.json (current code) and out_oldcode/*.json
  (pre-R-008 code from a scratch worktree at 349b1fc^, store passed with STORE=...).
- fresh_openings.py -> out/fresh_openings.json.
- Verdict for exp-029 recorded (verdict_exp029.py), registry in worktree store/registry/experiments.jsonl.
- exp-030-search-budget-on-champion registered (experiments/exp_030_...py) before the 50 and 800 runs.

## Defect write-ups (style of docs/defect-retros.md)

### D-1: the in-run "score with lookahead" feeds a two-headed policy's move scores to the search as position values
**What broke.** harness/cycle_loop.py (eval_budget > 0 path, ~line 504; also the h2h_budget > 0 path, ~518)
builds the thinking player as make_search(trainer.q_function(), ...). For the policy-value learner
q_function() returns move-head logits. make_search wraps them in QNetEvaluator, which treats them as action
values, and the default select_by="value" picks the move by backed-up value. interactive_play.py documents that
this makes the search "markedly worse". The search used in training (PolicyValueEvaluator) is correct.
**How it was caught.** The champion scored 0.705 bare and 0.589 with 200 positions; reproducing 0.589 exactly with
pre-R-008 code on the cycle_loop path, then scoring the correct two-head search (0.810 / 0.815), separated the two.
**Cost.** All 160 exp-029 'score_with_lookahead' values are measurements of the wrong thing (mean 0.609 vs bare
0.594 there; 68 of 160 below bare). The "thinking hurts" finding that blocked interpretation was this, not R-008
(R-008 accounts for 0.08 of a 0.12 drop on this path and 0.005 on the correct one). Promotion was unaffected
(eval_budget_decides False, h2h_budget 0).
**Not fixed.** Behaviour change; needs a registered experiment. Proposal posted on the board.
**Standing rule to add.** A figure labelled "with lookahead" must be produced by the same search object the
policy trains with, and a test should compare it with a hand-built search on one position.

### D-2: select_by="value" is the default of SearchConfig and make_search
At 200 positions with the correct evaluator, picking the highest backed-up value scores 0.646 and picking the
most-visited move scores 0.815 (same champion, same search). SearchConfig says the default exists only because
recorded experiments used it. Anything new that forgets select_by="visits" silently loses ~0.17. Suggest the
default flip, as a proposal, after one registered experiment.

### D-3: the sanity check "the budget can be checked" cannot run on any stored L5 cycle
The 'moves' series was added after the exp-029 process started, so the corrected budget check is
"unexpected / cannot verify" for 220 of 220 cycles. Not a fault, but the budget for L5 was never verified from
records; what is verified is only the per-game ceiling 8400 = 200 x 42.

### D-4: selection of the champion on a fixed 168-game ladder
The champion is the maximum of 220 scores on the same deterministic games, so its number carries selection bias.
Measured: 0.705 standard vs 0.662 on 28 unseen openings (references: +0.03, +0.015).
Suggest: promotion decisions and reported champion scores should use a held-out set of openings.

## Facts worth knowing
- exp-029 ran in ONE process from cycle 60 (one 'resumed' event, 18:58 UTC 25 Oct) until the end, so it never saw
  the R-007 fix (23:25 UTC 25 Oct), the R-008 fix (05:22 UTC 26 Oct), or the sanity units fix (19:02 UTC 25 Oct).
- Only pol-00190 has weights for L5 in store/archive; other L5 policies are not on disk.
- Running two ladder jobs on cores 0,1 at once (depth-8 solver + search) slows each ~4x; run one at a time.
