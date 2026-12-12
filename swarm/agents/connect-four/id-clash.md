# Two experiments that both begin `exp-030`

## What happened

Two agents each took the next free number on their own branch, because neither
could see the other's registration.

| Full id | Branch | What it is | State |
|---|---|---|---|
| `exp-030-search-budget-on-champion` | `swarm/verdict` | What thinking buys the champion at 50, 200 and 800 positions | registered 2026-12-12 01:17 UTC, verdict `supported` at 02:21 |
| `exp-030-random-openings` | `swarm/openings` | Random opening moves against plain self-play, 3 seeds per arm, 18 cycles | registered 2026-12-12 01:16 UTC (one minute before the other) on its own branch; six runs still going, no verdict yet |

A third, `exp-031-faster-loop` (branch `swarm/faster-loop`), took the number
after the first one and is unaffected.

## What the clash does and does not break

I checked the code: the registry (`harness/experiment_registry.py`) looks an
experiment up by its **whole id string**, never by the number. Two ids that
share the first ten characters are two different records. Nothing is
overwritten and no verdict can land on the wrong experiment, as long as every
command is given the full id. `harness verdict --experiment-id exp-030-random-openings`
is what the openings handoff already prescribes.

What it does break is people. Every handoff and note that says "exp-030" on its
own is ambiguous: the faster-loop handoff means the openings run, the verdict
handoff means the search-budget measurement. A person reading `STATE.md` or the
board will guess wrong half the time. Ids also appear in file names
(`experiments/exp_030_search_budget_on_champion.py` and
`experiments/exp_030_random_openings.py`), which do not collide, but sort next
to each other as if they were one thing.

## How the merge should present both

1. **Rename nothing.** Records are never rewritten, and the openings runs have
   the id in their stores, lineage names and rubric notes.
2. **Keep both registration lines, in time order**, as the registry already
   does on `swarm/connect-four` after the first merge. The openings branch will
   add its own lines (one registration now, one verdict later). Merging that
   branch will conflict in `store/registry/experiments.jsonl` exactly as
   `swarm/faster-loop` did; the resolution is the same: keep every line from
   both sides, order by the `registered_at` or `at` time. A short script that
   does it is `swarm/agents/connect-four/merge_registry.py`.
3. **Say it once, in the merge commit and in `STATE.md`**, with the table above.
   From then on write the full id, or a short name: "search-budget" and
   "random-openings".
4. **Prevent the next one (a proposal for a shared file, not done here):** when
   an agent registers, `register` should refuse an id whose number already
   belongs to another id in the registry, and agents should post a board `claim`
   with the number they take before registering. Only the first helps when the
   other branch is invisible, so the board claim is the real fix: the board is
   the one place every agent sees.

## Numbers already taken in this swarm

`exp-029` (extended run, verdict recorded), `exp-030` (twice), `exp-031`
(faster loop), `exp-032` (`exp-032-two-head-thinking-path`, this branch),
`exp-033` (`exp-033-flush-denormals`, prepared, not registered). The first free
number for the next agent is `exp-034`.
