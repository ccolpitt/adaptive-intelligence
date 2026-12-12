# Handoff, round three: `language`

Started 10:28 UTC, written about 12:20 UTC. Nothing is running. Core 13 only. Design: `docs/formal-language.md` version 0.4. Rounds one and two files are unchanged except `gnlang.py` (now language 0.4; the old file is `gnlang_v02_backup.py`).

## The two answers first

1. **Is "go back only to a slipped task" still the cheapest good schedule once looking costs work?** Yes without protection, with one condition: look every few steps, not every step. Six tasks, 40 paired sequences, signed representation, one output per task (`l016`, supported 4 of 4):
   slipped-first looking every 5 steps masters 0.950 for 178k connection uses; practising everything 0.950 for 896k (5 times more); never going back 0.617 for 193k; looking every step 0.971 for 371k (+0.021 mastery, CI +0.004 to +0.046, for 2.1 times the work); every 25 steps 0.942 (at four tasks 0.050 worse than every 5, CI +0.013 to +0.100). Free looking would have said 117k, so round two's cost was understated 1.5 times at a look every 5 steps and 3.2 times at every step.
   **With old skills protected the answer changes.** Freezing every hidden node's incoming strengths at each arrival lifts never-go-back from 0.617 to 0.896 (+0.279, CI +0.225 to +0.333) at 147k; slipped-first is then 0.912 at 264k (mastery gap +0.017, CI -0.021 to +0.050). Nothing slips, so looks find nothing, and never-go-back is the cheapest. Protection costs the best schedule some mastery (slipped-first 0.950 to 0.912, -0.037, CI -0.079 to 0.000) because frozen nodes cannot be shared. Dependence-based freezing (paid) gave 0.929 and 0.900. So: look rarely, or protect and do not look; never look every step.
2. **What the language can now say that it could not:** (a) numbers kept per connection or per node between steps (`memory`, `remember`), so the per-connection step rule that mastered the brackets is written as data; (b) one small local rule applied at every place (`kernels`, `apply`), checked to read only local things, with a size that does not grow with the network, plus a fast path that applies it everywhere at once; (c) work as the unit of cost, tests included, in every result; (d) the schedule observations (`gain`, `mastered_for`, "once mastered", stall over all tasks so far, `again`, `end_step`), so all eight round-two schedules are strategies run by the interpreter.

## Records (all registered before the run)

| Id | Question | Verdict | Numbers |
|---|---|---|---|
| `l016-schedules-with-work` | schedules x look rate x protection, work as cost | supported (4 of 4) | table in formal-language.md 13.9; `l016_paired.txt`; raw `l016_runs.jsonl` (3,600 rows) |
| `l017-step-rule-as-data-on-brackets` | step rule as data reproduces `tasks`' bracket result | refuted (the bound of 100 steps on every seed failed) | mastered 5/5, scorer 5/5; steps 15050, 9400, 5900, 7400, 7650 against 13550, 9550, 5850, 7300, 7600; strengths equal to 1e-15 after 300 steps |
| `l018-schedules-inside-the-interpreter` | interpreter agrees with the harness | refuted | slipped_first 0.575; others 0.925 to 1.000. A real language fault found and repaired |
| `l019-schedules-inside-the-interpreter-with-else` | the same after the `end_step` repair, fresh sequences | supported | all eight 0.975 to 1.000 (n=40, six tasks) |

Idea log: 60 ideas loaded from the eleven handoffs (about 30 growth/search/tasks/language ideas, about 14 Connect Four ideas, a few cross-stream), then 5 of my own (i078 to i082). None merged or ranked.

## Code (`growing_networks/work/language/`)

`gnlang.py` 0.4; `work_harness.py` (+ `test_work.py`); `l016_work_schedules.py`, `l016_paired.py`; `make_local_strategies.py` -> `strategies/local-*.json` (gradient descent as a kernel, per-connection step rule, momentum, Oja's rule); `test_local.py` (10 tests); `l017_bracket_step_rule_as_data.py`, `check_adam_drift.py`; `make_schedule_strategies.py` -> `strategies/sched-*.json`, `check_sched_inside.py`, `l018_*`, `l019_*`. Tests: `test_language.py` and `test_sched.py` pass on the changed interpreter, `test_work.py` and `test_local.py` pass (`PYTHONPATH=. taskset -c 13 .venv/bin/python -m pytest growing_networks/work/language/test_local.py ...`).
Strategies for `search` to start from: `strategies/local-*.json`, `strategies/sched-*.json`.

## Verified and assumed

Verified by running: look-free `work_harness` equals `sched_harness` on all eight schedules (test); a kernel form of gradient descent equals the written-out rule bit for bit; the fast path equals item-by-item application to 1e-12 on three rules; the step rule as data equals `tasks`' Adam to 1e-15 after 300 steps on the 128-node bracket network and masters it 5 of 5 (scorer-checked); locality is enforced; trace replay works with the bulk entries; l019 agreement.
Assumed or not checked:
- **A look costs questions x connections per task**, though the six tasks here share the same eight inputs; one joint look would cost a sixth. Looking is therefore overstated, which favours schedules that look little. A joint-look version is not measured.
- Protection = freezing hidden nodes' incoming strengths and bias; no other protection (the rethink rule that shares nodes) was combined with a schedule.
- The stall test and growth use only what has been looked at; the final exam that ends a run is free; failed runs pay the full 600-step tail.
- l016's three "protection" arms use the same sequences and seeds as each other but the harness network rule is round two's, with a cap of 6 hidden nodes (which limits the frozen arms).
- l017's step differences come from rounding growth; I checked agreement at 50 and 300 steps, not at every step.
- Local rules reach only one step (the item, its two ends, the connections touching a node). Growth and removal are still not local.
- Memory is not charged in work.
- `reading.md` was not updated this round (nothing read from outside).

## What should happen next

1. `search`: a search over kernels (idea i081), scored on mastery then work then size, with a reward for nodes used by several skills. The genome is a small expression over `slope`, `coactivity`, `weight`, `at(...)`, `memory`, `age`; seeds: gradient descent, momentum, per-connection step rule, Oja.
2. Make growth and removal local (idea i078): the main gap for the "one small rule everywhere" theme. A kernel action that adds a node or drops a connection under a local test.
3. Repeat l016 with a protection that allows sharing (the rethink rule, or graded freezing) and with looks charged jointly (ideas i079, i080).
4. The interpreter is slow for big networks (0.04 s a step at 128 hidden nodes, the core network's node-by-node pass). A matrix form of the core network, checked against it, would let the same strategies run Connect Four sized networks; that is a proposal for `core/`, not made.
5. Proposal posted: update `docs/components.md` (teaching strategy to 0.4, task schedule to sections 13.7 to 13.9), report `work` in every record.

## Unsure

- Whether "look every 5 steps" generalises beyond six three-input tasks and this stall rule; it was the best of 1, 5, 25 only.
- Whether freezing hurts because of the six-node cap or because frozen nodes cannot be shared; a run with a cap of 10 would separate them.
- The per-seed step counts for brackets differ by up to 1,500 from `tasks`'; the rule is the same to 1e-15 at 300 steps, but I did not find at which step the two paths separate.
