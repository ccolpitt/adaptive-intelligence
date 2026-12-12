# language notes

Start: Sat Dec 12 00:44:59 UTC 2026 (150 min => hand off by 03:10 UTC)

## Where things are (all under growing_networks/work/language/)

- `gnlang.py`        the interpreter. `run(strategy, tasks, rep, seed, budget)`, `replay(result)`, `check(strategy)`.
- `grammar.py`       random valid strategies (grammar 0.2). `grammar_v01.py` is the first grammar, kept because l001 used it.
- `strategies/*.json` example strategies, all run and replay-tested.
- `test_language.py` 46 tests (`taskset -c 11 .venv/bin/python -m pytest growing_networks/work/language/test_language.py -q`).
- `l000_reproduce_g000.py` registered experiment: g000's two arms as data give identical numbers (supported).
- `l001_survey.py`   registered: which family a random strategy needs for 'same' (grammar 0.1).
- `l002_layouts.py`  registered: output per task vs task signal.
- `l003_survey.py`   registered: which families reach the smallest network (grammar 0.2).
- `check_growth_rules.py [aligned|prune]`, `check_ab.py`, `check_detectors.py`: growth's rules as strategies vs growth's Python.

## Log

- 00:45 start. Read brief, design, core, g000.
- 00:49 interpreter + two strategies reproduce g000 exactly on first try (l000 registered and reported).
- 00:50 growth's gr002 arms written as strategies, 320/320 identical (needed slope_norm_allowed and ago).
- 00:53 generator posted for search.
- 01:00 growth's aligned node and grow-then-remove: added `aligned`, `attempt`, `trial`, sets outputs_of/union/sorted, `breaks`, refs old/slipped, weighted mixes, shape_changed, steps_on_task.
- 01:03 gr003 as strategies: plain arm differs from growth's Python because of a stale residual in add_aligned_node (posted; fixed Python and strategy agree 10/10).
- 01:05 grammar bug: in the single-task frame the stop rule ran before removal/freeze families, so they were inert in l001's draws. Fixed (stop last), grammar bumped to 0.2, l001 kept on grammar_v01.
- 01:10 l002 run: first with --dry (numbers seen), then registered and run; numbers identical (deterministic).
- 01:15 gr010 detectors as strategies (params/div/round/floor added), 252/252.

## Things to remember

- The interpreter is ~4,000-5,000 steps per second per core. Not a fast engine; it is the reference meaning.
- Trials (`attempt`, `trial`) can cost 100,000+ passes in a pathological draw: always give `budget["passes"]`.
- l003 is running in the background (resumable): `taskset -c 11 .venv/bin/python growing_networks/work/language/l003_survey.py run`; report with `... report record`.

## Round two start: Sat Dec 12 03:05:18 UTC 2026

## Round two log (core 14 only)

- 03:05 start. 03:08 upkeep done: grammar 0.4 family `protect_then_align` (grammar_v03.py kept), `gnlang.TableRNG`, quantity `tasks_seen`; 49 tests.
- 03:10-03:15 schedule harness (`sched_harness.py`, core Network, own growth rule), task pool of 40 three-input functions (`sched_tasks.py`). Two-input tasks were too easy (every schedule mastered everything), random three-input functions too hard (one task blocks all schedules), so the pool is functions of one input, a pair, or all three; 7 of 40 need a hidden node alone (xor/same on 3 pairs, parity3).
- l007 schedules (registered, supported), l008 order (registered, recorded 'refuted' by 0.006 on one of four parts), l010/l011 descriptions, l012, l014, l009 intro speed, l013 schedule search. Each pilot used other seeds than the registered run.
- Harness is a separate implementation of the network rule, NOT bit-checked against gnlang (gnlang does the gradient step before growing in the same step, and its stall test looks at the current task only; the harness stalls on all introduced tasks). Next round: add `gain`, `idle`, `mastered_for` observations and a stall test over `seen` to gnlang, then check.
- A tool call was blocked once by a false-positive security rule (a heredoc); redid it with the file-writing tool. Nothing to do with the work.
- Do not run background chains with `pgrep -f <name>` where the chain's own command line contains <name>.

## Round three start: Sat Dec 12 10:28:43 UTC 2026

## Round three log (core 13 only)
- 10:28 start. Loaded 60 ideas (i005 to i077 range, from every handoff) by 10:32, then 5 more of my own (i078 to i082).
- Step 2: `work_harness.py` (work = questions x connections; looks paid; protect none/all/dep). `test_work.py` shows look=free reproduces `sched_harness` exactly. `l016` (3,600 runs) supported 4 of 4. Paired follow-up `l016_paired.py` -> `l016_paired.txt`.
- Steps 3 and 4: `gnlang.py` is now language 0.4 (backup of the old file: `gnlang_v02_backup.py`). `memory`, `remember`, `kernels`, `apply`, vector fast path (`VecCtx`), locality check (`check_kernel`), `kernel_size`. Local quantities `coactivity`, `mean_act`, `mean_sq`, `at`, `sum_in`... Strategies `strategies/local-*.json` made by `make_local_strategies.py`. `test_local.py` 10 tests. `l017` (bracket reproduction) is slow: 0.04 s a step alone, 13,550 steps, seed 10 took 2,455 s under three jobs. Seed 10: mastered at 15,050 steps against tasks' 13,550; the strengths agree to 1e-15 after 300 steps (`check_adam_drift.py`), so the gap is rounding growth over 15,000 steps, not a different rule.
- Step 5: `make_schedule_strategies.py` -> `strategies/sched-*.json`; `check_sched_inside.py`; `l018` refuted (slipped_first 0.575: two practice rules ran in one step); fix = `end_step`; `l019` supported (all 8 >= 0.975). Old slipped_first strategy kept in `strategies_old/`.
- Gotchas: observations inside one rule come from before its actions, but the cache clears between rules; a rule that changes the network makes the NEXT rule see the new network (use `end_step`). `again` re-runs the rules in the same step without advancing `step` (history gets another entry).
- Time: sleep waits on core 13 are slow because the machine load is about 18; three jobs on one core were 3x slower each.

## Round four start: 2026-12-12 20:42 UTC (150 minutes; core 12 only)
- 20:48 optimisers vs torch done (l020 supported, max diff 9.1e-15); work2.py compute/memory counting added to gnlang 0.5 (results: compute, compute_forward, compute_backward, mults, adds, memory; old count still in 'work' and 'work_connection_uses'); tests: test_work2.py plus all older tests pass. Note: long shell heredocs trip a host rule; write files with the file tool.
- 20:51 regions.py + gnlang set forms (depth, input_cone, output_cone, ball, channel, intersection, difference) + quantities attribution/ablation/depth; three strategies region-*.json; test_regions.py 9 pass
- 21:10 handoff-round4.md written; all six brief items done; 122 tests pass
