# Brief: `verdict` (Stream A, Connect Four)

**Read `swarm/README.md` first.** Your name on the board is `verdict`.
**Your working copy:** `/local/home/cmcol/projects/adaptive-intelligence/.worktrees/verdict`
(branch `swarm/verdict`). Work and commit only there. Post to the board in the
main repository path.
**Your processor cores:** 0 and 1 (`taskset -c 0,1`, thread variables set to 2).
**Time:** 150 minutes from when you start. Note your start time in `notes.md`.

## Why this work matters

The best Connect Four policy scores 0.705, but the experiment that produced it
(`exp-029-two-heads-extended`) has no verdict, and one of its measurements
looks impossible: the policy scored 0.705 reading the board once and 0.589
when allowed to think with a 200-position search. Thinking should not hurt.
Until that is explained, every later Connect Four experiment rests on an
unexplained number. `STATE.md` ("The next task") states the three things that
must be settled. Settle them.

## What to do, in order

1. Run the test suite in your working copy (`python -m pytest`). Report
   failures as a `blocker` before doing anything else.
2. **Recompute the findings for all 220 cycles** of the fifth line of policies
   (`STATE.md`, "What to look at after a training run", step 1).
   `python -m harness status` already reports that 160 recorded findings no
   longer hold under the current checks. Show that this is true for every one
   of them, and say exactly which check each one was.
3. **Does thinking still hurt?** Score the champion
   `connect4-L5-pol-00190` on the ladder with no search and with a
   200-position search, using the *current* code (two search-accounting
   defects, R-007 and R-008 in `docs/defect-retros.md`, have been fixed since
   the run). The invariant: more thinking, at an honest budget, must not make
   a sound policy worse.
   - If search now helps, the old result is explained by the fixed defect. Say
     so with the numbers.
   - If search still hurts, that is a live defect or a real property of the
     policy. Find out which. Two candidates are already written up in
     `docs/hypothesis-queue.md`: item 0h (a move the search has not tried yet
     is valued at zero, which looks bad when winning) and item 0f (the
     network's normalisation statistics may be wrong for the deep positions a
     search visits). Measure before you change anything. Any change of
     behaviour is a registered experiment, not a quiet fix.
4. **Record the verdict for `exp-029-two-heads-extended`**, once, as the rules
   require (`docs/learning-rules.md`, rule 10). It must name both confounds
   (the cold restart, and the search having been far shallower than declared).
   Before recording, post the full verdict text to the board as a `finding`,
   so it exists in two places.
5. If time remains: measure what search buys the champion at budgets of 50,
   200 and 800 positions, as a registered measurement. This is the cheapest
   available evidence about how much strength is in the network and not yet
   in its instant answer.

## What you hand back

- The verdict, recorded, with the evidence behind each of the three points.
- A plain statement: is 0.705 a trustworthy number, yes or no, and why.
- Proposed new text for the "Where things stand" and "The next task" parts of
  `STATE.md`, written into your `handoff.md`. Do not edit `STATE.md` yourself;
  the coordinator owns it during this run.
- Anything that looks like a defect, written up in the style of
  `docs/defect-retros.md`, in your `notes.md`.

## Limits

You measure and record. You do not start training runs: the other two Connect
Four agents have the cores for that.
