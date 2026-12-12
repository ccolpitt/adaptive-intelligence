# Handoff: verdict (written 2026-12-12 ~02:25 UTC; started 00:44:51)

## What it means
0.705 is a real, exactly reproducible score of the champion reading the board once, but it is the best of 220
challengers on a fixed ladder, so it overstates the champion by about 0.04-0.06 (fairer: ~0.66). Thinking does not
hurt the champion: with the correct search it scores 0.815 at 200 positions and 0.833 at 800. The "thinking hurts"
number (0.589) came from a defective measurement path in cycle_loop, not from the policy.

## Done (all in my worktree .worktrees/verdict, branch swarm/verdict, commits 653ad4d and 6a785f8; nothing pushed)
1. pytest: all pass (pytest.log).
2. 160 contradiction events (cycles 60-219): one check, 'lookahead stayed inside its budget', identical text '8400
   positions per move' = 200 x 42 (per-game total vs per-move budget, R-006). 0 of 160 hold under current checks;
   0 contradictions in 220 cycles now. Current checks DO raise 'inconsistent' in cycles: thinking-worse 46,
   immediate-win 6 (0,1,2,4,33,61), restart-cost 1 (60), won-vs-lost 1 (145). recheck.py.
3. Champion on the ladder (measure.py, out/*.json, out_oldcode/*.json):
   | path | accounting | score |
   | no search | - | 0.705 |
   | cycle_loop in-run path (logits as values, pick by value), 200 | pre-R-008 | 0.589 (reproduces the record exactly) |
   | same path | current | 0.670 |
   | correct two-head search, pick by value, 200 | current | 0.646 |
   | correct two-head search, most-visited, 50 / 200 / 800 | current | 0.759 / 0.815 / 0.833 |
   | correct, most-visited, 200 | pre-R-008 | 0.810 |
4. Verdict exp-029 recorded: refuted (prediction 0.75 missed), both confounds named. exp-030 (search budget)
   registered before the 50 and 800 runs (the 200 point pre-dated registration, stated in it) and recorded.
5. Fresh openings (fresh_openings.py): champion 0.662 on 28 new two-move openings vs 0.705; solver depth 4 0.488 ->
   0.516, depth 8 0.717 -> 0.732.
Nothing is running.

## Defects (details in notes.md)
D-1 cycle_loop eval_budget/h2h_budget path wrong for two-headed learner (live; posted as proposal). D-2
select_by default 'value' costs ~0.17. D-3 budget check cannot run on stored L5 cycles. D-4 champion selected on the
fixed ladder.

## Not explained / assumed
- Hypotheses 0h and 0f were not needed: the correct search does not hurt, so I did not test them. Why picking by
  value loses 0.17 is not measured (I suspect low-visit children winning the argmax; unverified).
- The claim that exp-029 ran pre-fix code throughout rests on one 'resumed' event and commit/event timestamps, not on
  a log of the process; the old-code reproduction of 0.589 supports it.
- Single policy only (only pol-00190 has weights on disk), one deterministic run per setting; 168 games resolves ~0.09.
- Tactical rates are from the 30-game probe in each cycle record: noisy.

## Proposed text for STATE.md

### Where things stand (replace the opening paragraphs and the "Nothing is running" paragraph)
The fifth lineage of policies (two-headed network) has a champion, `connect4-L5-pol-00190`, that scores 0.705 on the
fixed ladder reading the position once. That number reproduces exactly, but it is the highest of 220 challengers (the
last 60 averaged 0.620) and on 28 openings outside the ladder the champion scores 0.662, so read it as about 0.66:
above the four-ply solver (0.488), below the eight-ply solver (0.717). With search the same network is much
stronger: 0.759 at 50 positions per move, 0.815 at 200, 0.833 at 800 (exp-030). About 0.11 of strength is in the
network and not in its instant answer; beyond 200 positions more search adds little. exp-029 has its verdict
(refuted: score did not pass 0.75; two confounds, the cold restart and a search shallower than declared). Nothing is running.
Do not use `score_with_lookahead` from any policy-value cycle record: it measured the wrong thing (below).

### The next task (replace)
1. Fix the thinking measurement in `harness/cycle_loop.py` so a two-headed policy is searched with both heads and the
   most-visited move (registered experiment first; see board proposal), and flip `select_by` default to visits.
2. Close the gap between the instant answer (0.705) and the searched one (0.815): the move head is the weak part.
   Training on search results is already the recipe; the unexplored levers are queue items 0, 0d, and the openings work.
3. Score champions on a held-out set of openings in addition to the fixed ladder, because the champion is a selected maximum.
4. Only then take up queue items 0h and 0f; the "search hurts" symptom that motivated them was a measurement defect.

## Suggested next steps for the coordinator
- Merge swarm/verdict (registry lines for exp-029 verdict, exp-030) after checking no conflicting registry edits.
- Tell openings and faster-loop not to use eval_budget/h2h_budget on L5-style runs (board proposal posted).
