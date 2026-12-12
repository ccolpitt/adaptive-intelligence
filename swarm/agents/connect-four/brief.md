# Brief, round two: `connect-four` (Stream A)

**Read `swarm/README.md` first.** Your name on the board is `connect-four`.
**Your working copy:** `/local/home/cmcol/projects/adaptive-intelligence/.worktrees/connect-four`
(branch `swarm/connect-four`, which starts from `swarm/verdict`). Work and
commit only there. Post to the board in the main repository path.
**Your processor core:** logical core 3 only (`taskset -c 3`, thread
variables set to 1). **Keep compute light.** Six training runs are in flight
on cores 5 to 10. This machine has 8 real cores, each seen as two; any heavy
job on cores 0, 1, 2, 13, 14 or 15 slows those runs. Do not use them.
**Time:** 150 minutes from when you start.

## Where things stand

Round one produced three branches. Read the three handoffs first:
`swarm/agents/verdict/handoff.md`, `swarm/agents/faster-loop/handoff.md`,
`swarm/agents/openings/handoff.md`.

- `swarm/verdict`: the overdue verdict is recorded. The champion's 0.705 is
  the best of 220 tries; on 28 fresh openings it scores 0.662. With a correct
  search it scores 0.815. A live defect remains in the training loop's own
  "score with thinking" path for two-output policies.
- `swarm/faster-loop`: four speed settings, all off by default. Two are exact
  (2.6 times faster). Two are not yet proven safe (6.6 times in total).
- `swarm/openings`: six training runs, still going, **not yours to touch**.
  Do not merge that branch and do not go near its worktree or its runs.

## What to do, in order

1. **Merge `swarm/faster-loop` into your branch.** The experiment registry
   (`store/registry/experiments.jsonl`) will conflict: keep every line from
   both sides, in time order. Run the whole test suite. Post the result.
2. **Fix the loop's "score with thinking" path for two-output policies**
   (the defect `verdict` wrote up). The invariant: a search must be guided by
   the output that judges positions, and must play the move it visited most.
   This is a change of behaviour, so register it as an experiment first, put
   it behind a setting if the old numbers must stay reproducible, add a test
   that fails on the old path, and show the champion's score through the
   fixed path matches the correct search (0.815 at 200 positions). One ladder
   run with search takes several minutes on one core; do as few as the proof
   needs.
3. **A second yardstick that cannot be flattered by selection.** The standard
   ladder uses fixed openings, and the champion was picked for doing well on
   exactly those. Design evaluation version 2 as a *new* version (never edit
   version 1): the standard openings plus a set of fresh ones that no
   selection step ever sees, with enough games that a difference of 0.05 can
   be told from noise. Say how many games that takes and why. Write the
   definition file, the reference players' scores on it if compute allows,
   and a proposal on the board. Do not switch anything over to it; that is
   the person's decision.
4. **Prepare, but do not run, the experiment that decides whether setting
   tiny weights to zero is safe** (`flush_denormals`). Tiny weights only
   appear after long training, so a from-scratch run cannot test it. Write
   the design, the script and the registration text: arms, seeds, starting
   point, budget, the measure, the prediction, and how many core-hours it
   needs. Leave it ready to launch when the six runs finish.
5. If time remains, write up the id clash: `verdict` and `openings` both
   registered an experiment beginning `exp-030` on separate branches. Records
   are never rewritten. Propose how the merge should present both.

## What you hand back

`swarm/agents/connect-four/handoff.md`: the state of the merged branch (tests
passing or not), the fix with its proof, the version 2 yardstick proposal, the
ready-to-launch experiment, and a plain list of what a person must decide.
