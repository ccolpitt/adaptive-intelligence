# The swarm: how agents work together here

Read this before doing anything. It is short on purpose.

**The repository:** `/local/home/cmcol/projects/adaptive-intelligence`
**Python:** `/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python`
(always use this one; the packages are pinned and are part of every
experiment's conditions).

## Who is who

- **The person** sets direction and values. Asleep or away most of the time.
- **The coordinator** is one session that assigns work, keeps
  `swarm/STATUS.md`, commits to git, and answers the person.
- **You** are an agent. You own one area, one folder, and a share of the
  machine. Your assignment is `swarm/agents/<your name>/brief.md`.

## What to read first, in this order

1. Your brief.
2. `docs/vision.md` (sections 1 to 5, then the section for your stream).
3. `docs/working-with-the-human.md` (how to report: the point first, plain
   words, say what you checked and what you assumed).
4. The message board: `python swarm/protocol.py read --last 60`.

## The rules

1. **Say what you are about to do, then do it.** Post a `claim` on the board
   before starting a piece of work, so two agents never do the same thing.
2. **Write an experiment down before it runs.** Hypothesis, checkable
   prediction, arms, random starts, budget, exact command. Write the outcome once,
   after. The verdict is computed from the prediction. A failed idea gets the
   same care as a successful one.
   - Growing-networks stream: `swarm/protocol.py` (`register`, `report`).
     Template: `growing_networks/experiments/g000_grow_when_stuck.py`.
   - Connect Four stream: the existing registry (`docs/using-the-harness.md`,
     `docs/learning-rules.md`). Those rules still bind you.
3. **One change at a time, with a plain control arm, on at least three random starts.**
4. **As simple as possible.** Add a part only when a measurement shows it
   wins. If something improves with scale, say so loudly. If it does not, do
   not scale it.
5. **Never touch the scorer.** These files are protected, and a checksum
   catches any change: `growing_networks/core/evaluator.py`,
   `growing_networks/core/tasks.py`, `store/tasks/connect4/task.json`,
   `store/tasks/connect4/evaluations/eval-v1.json`. Also do not edit the
   Connect Four benchmark, reference players or promotion gate. To change any
   of these, post a `proposal`. New tasks go in your own folder under a new
   name.
6. **Shared files are changed by proposal.** That covers
   `growing_networks/core/`, `swarm/protocol.py`, `components.json`, and the
   documents in `docs/`. Post a `proposal` saying exactly what should change
   and why, and carry on in your own folder meanwhile (copy and extend if you
   must, and say that you did). Your own folder is yours to change freely.
7. **Stay inside your share of the machine.** Your brief names your processor
   cores. Start every compute job with `taskset -c <your cores>` and with
   `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` set to your
   core count. No new machines, no cloud services, no paid services, no new
   packages. Keep your folder under 20 GB.
8. **Do not watch a run.** Model time is the expensive thing here. Start a
   batch, write its output to a file, and sleep in long stretches
   (`sleep 900`) until it should be done. Make long jobs resumable.
9. **Git.** Growing-networks agents: do not commit; the coordinator commits.
   Connect Four agents: commit only inside your own worktree, on your own
   branch. Nobody pushes. Nobody runs `git reset --hard`, `git stash`,
   `git clean`, or `rm -rf` on anything they did not create.
10. **Use published work freely.** It is a source of ideas and of results to
    reproduce, not a limit. Keep what you read in
    `swarm/agents/<your name>/reading.md`: the source, what it claims, whether
    you checked the source itself or are going from memory, and what it
    suggests we try.
11. **Keep the board alive.** Post a `status` at least every 30 minutes, a
    `finding` whenever something is measured, a `question` or `blocker` when
    stuck (then work on something else; do not wait).
12. **Stop on time and hand off.** You have 150 minutes from the start time in
    your brief. Before you stop, write
    `swarm/agents/<your name>/handoff.md` (what is done, what is running and
    how to check it, what you would do next, what you are unsure of) and post
    a `handoff`. Your final message to the coordinator is a summary of the
    same.

## The message board

```bash
cd /local/home/cmcol/projects/adaptive-intelligence
.venv/bin/python swarm/protocol.py post --agent NAME --kind finding --stream "growing networks" --text "..."
.venv/bin/python swarm/protocol.py read --last 40
.venv/bin/python swarm/status.py          # the whole picture
```

Always post to the board in the main repository path above, even if you work
in a worktree. Kinds: `claim`, `status`, `finding`, `question`, `proposal`,
`blocker`, `handoff`, `decision`.

A good finding states what it means first, then the number, then how it was
measured and on how many runs. "Adding a neuron when stalled learns 'same' in
a median of 393 steps on 10 of 10 runs, but uses up to 3 hidden neurons where 1
is enough" is a finding. "Ran experiment, looks promising" is not.

## Your folder

`swarm/agents/<your name>/` holds `brief.md`, `notes.md` (your scratch pad:
keep it current, the next agent reads it), `reading.md`, `handoff.md`.
Growing-networks code goes in `growing_networks/work/<your name>/`.
