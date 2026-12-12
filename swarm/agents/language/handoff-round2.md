# Handoff, round two: `language`

Started 03:05 UTC, written 03:57 UTC. Nothing is running. Core 14 only. The round-one handoff (`handoff.md`) is unchanged.

## The three answers

1. **Best simple schedule: practise again only the tasks that are in trouble** (any task that slipped or is not mastered), bring in the next task when the newest is mastered.
   Six tasks, 40 paired sequences: 0.958 of tasks mastered at about 4,000 examples. Practising every task at every step: 0.967 at 21,900. Mastering each task once and never returning: 0.600 at 6,500
   (forgetting: 5.8 tasks were mastered at some point, 3.6 at the end). A search of 84 schedules found nothing cheaper at the same mastery; bring-in-only-when-all-stable keeps a little more (0.971 to 0.979) for about 5,300 to 5,900 examples.
   The ranking held under three other settings of the network rule (l015).
2. **Order matters little once old tasks are revisited.** Only without revisiting: easy first 0.81 against hard first 0.64 at four tasks (paired +0.16, interval +0.09 to +0.23). With the slipped rule +0.06 (4 tasks) and +0.02 (6 tasks, interval -0.01 to +0.05).
   Related neighbours against far apart: no effect anywhere.
3. **Learned task descriptions put similar tasks close together (rho +0.33 against a shuffled null of 0.00; nearest neighbour 2.18 differing answers of 8 against 4.10 for a random partner), but a new task's
   description cannot be found** with the network frozen, from 4 or from all 8 answered questions; more training tasks and training for findability did not help.

## Records (all registered before the run; a pilot on other seeds set each prediction)

| Id | Question | Verdict | Numbers |
|---|---|---|---|
| `l007-simple-schedules` | 7 schedules x 2, 3, 4, 6 tasks, 40 sequences, paired | supported | table in `docs/formal-language.md` 13.5 |
| `l008-order-of-tasks` | easy/hard first; near/far; 3 schedules; 40 sets x K=4, 6 | refuted (one of four parts, by 0.006: near vs far at four tasks is +0.006, not -) | 13.5 |
| `l009-introduction-speed` | next task every T steps, 3 schedules, 40 sequences of 6 | supported | 13.5 |
| `l010-learned-task-descriptions` | closeness | supported | rho 0.33; nn 2.18 vs 4.10 |
| `l011-new-task-description-from-examples` | find a new task | refuted | 0.66 vs 0.80 (fresh network) from 4 questions |
| `l012-more-training-tasks` | scale | refuted | 0.88, 0.79, 0.77, 0.69, 0.77 for 8 to 36 training tasks |
| `l013-schedule-space-search` | cheaper than slipped first? | refuted | best screened = slipped first |
| `l014-trained-to-be-findable` | train for findability | refuted | 0.69 vs 0.80 |
| `l015-schedule-result-under-other-network-rules` | robustness | supported | slipped first 0.95 to 0.99 vs master once 0.51 to 0.62 |

Raw rows: `growing_networks/work/language/l0NN_runs.jsonl` (and `l013_screen.jsonl`, `l013_picks.json`, `l013_confirm.jsonl`). Unregistered: `check_description_confound.py` (closeness is not just a count of True answers: rho +0.32 among pairs with equal counts).

## Code (`growing_networks/work/language/`)

`sched_harness.py` (network rule + schedules as functions), `sched_tasks.py` (40-task pool, distance, orders), `sched_space.py` (84 schedules as dictionaries; 8 named; a test shows they reproduce the hand-coded runs exactly),
`descr.py`, `descr_meta.py` (description network, gradient checked), `paired.py`, `l007` to `l015` scripts, `test_sched.py` (10 tests). Upkeep: `grammar.py` 0.4 (family `protect_then_align`, `grammar_v03.py` kept),
`gnlang.TableRNG`, quantity `tasks_seen`. Tests: `test_language.py` 49 and `test_sched.py` 10 pass (`PYTHONPATH=. taskset -c 14 .venv/bin/python -m pytest ...`).
Design: `docs/formal-language.md` version 0.3, sections 13 (schedules) and 14 (descriptions).

## Verified and assumed

Verified by running: every number above is a recorded run; gradients of the description network against finite differences; named schedules as dictionaries against the hand-coded ones (identical runs); the harness's arithmetic is the protected core network's own;
tests pass; the table-fed interpreter run equals the seeded run when fed the same numbers.
Assumed or not checked:
- **The harness is a separate implementation of the network rule and is not bit-checked against `gnlang`.** The interpreter does the gradient step before growing in the same step and tests a stall on the current task only; the harness tests the total error over introduced tasks. I did not align them.
- Looking at every task's score and error is free in the example counts.
- One network rule family (add nodes when stalled, no protection, no removal). Master-once forgets a lot here (5.8 tasks mastered at some time, 3.6 at the end at six tasks); `growth` found plain training forgets little in its skills once an ordering slip was fixed (gr011), so a protecting rule may shrink the gap between master-once and the rest. Not tested.
- Mastery means every answer has the right sign. Tasks: 40 functions of three inputs, 7 needing a hidden node alone, half of each sequence from those 7. Two-input tasks were too easy (every schedule mastered everything) and random three-input functions too hard (one task blocks all schedules), which is why the pool is what it is.
- 40 sequences per cell and one network seed each; l013's pick is the best of 84 noisy means, confirmed on new sequences.
- Reading is from memory (`reading.md`).

## What should happen next

1. Add `gain`, `idle`, `mastered_for` and a stall test over `seen` to `gnlang`, write the 8 schedules as strategies, and check the harness against the interpreter on a sample (the one unchecked link).
2. Repeat l007 with `growth`'s protecting rule and `search`'s best network rule as the fixed rule (the schedule question may change when old nodes are protected). `search` can use `sched_space.py` as its schedule family; the genome is a small dictionary.
3. A schedule that pays for looking (every observation of a task costs its questions) would test whether the cheap rules stay cheap.
4. Descriptions: only worth pursuing with a different shape (a code that modulates the network, or tasks built from parts the network can recombine). With the plain extra-input form, the result is closeness without access to new tasks.
5. Proposal posted for the coordinator: update `docs/components.md` (task schedule component to the version in `docs/formal-language.md` 0.3 section 13).

## Unsure

- Whether the plateau near 4,000 examples per six tasks is a property of schedules or of this network rule and this task pool.
- The distance between tasks (answers that differ, an answer and its opposite counted as different) is one choice; the folded version (opposites equal) showed no closeness (0.03).
- The fastest-improving schedule may deserve a fairer version (a task that stops improving is never chosen again).
