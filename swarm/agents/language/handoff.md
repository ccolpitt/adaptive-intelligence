# Handoff: `language`

Started 00:45 UTC, written 02:30 UTC. Nothing is running.

## What it means

Strategies for growing networks can now be written as plain data, run by one
interpreter, and rebuilt from their trace. The first experiment's two arms,
written that way, reproduce its numbers and final networks exactly, and every
rule `growth` wrote by hand in this round is writable and reproduces that
agent's Python exactly. A generator draws random valid strategies (grammar 0.3).
The design is `docs/formal-language.md` version 0.2.

## What exists (all under `growing_networks/work/language/` unless noted)

| File | What |
|---|---|
| `gnlang.py` | The interpreter: `run(strategy, tasks, rep, seed, budget)`, `replay(result)`, `check(strategy)`, `fingerprint(strategy)`. About 4,000 to 5,000 steps per second per core. |
| `grammar.py` | Random strategies: `draw(seed, max_rules, frame)`, `from_genome`, `describe`, `count`, `table`. Grammar 0.3. `grammar_v01.py`, `grammar_v02.py` are earlier versions kept because surveys used them. |
| `strategies/*.json` | Example strategies (both g000 arms, gate and big start, aligned node, grow-then-prune, two tasks, sequence with protection). |
| `test_language.py` | 46 tests, about 15 seconds: `taskset -c 11 .venv/bin/python -m pytest growing_networks/work/language/test_language.py -q` |
| `l000_reproduce_g000.py` | Registered `l000-interpreter-reproduces-g000`: supported. 6 tasks x 10 seeds x 2 arms x 4 checks, 0 mismatches. Re-run with `--dry` at 02:28 on the final interpreter: still 0. |
| `l001`..`l006` | Registered surveys and a layout comparison (below). |
| `check_growth_rules.py [aligned\|prune]`, `check_ab.py`, `check_detectors.py` | `growth`'s rules as strategies against `growth`'s Python. |
| `docs/formal-language.md` | Design 0.2. |
| `swarm/agents/language/reading.md`, `notes.md` | Reading (all from memory, none checked) and the log. |

## Proof

- **Exact reproduction of the first experiment** (`l000`): steps to mastery, hidden
  nodes, connections, the final network bit for bit, trace replay, and the
  numbers `g000` recorded; all equal on every task, seed and arm.
- **Replay**: `replay(result)` rebuilds the final network from the trace using only
  the ten operations. Tested on every strategy file, on random draws from both
  frames, on a dual-rail representation, and with a deliberate 1e-9 change to one
  operation (the replay then differs, so the test has teeth).
- **`growth`'s rules, bit-identical to growth's Python**: gr002 arms 320/320;
  gr005 aligned node 40/40; gr007 grow-then-remove 48/48; gr010 detectors 252/252
  (fired or not fired). gr003 second-skill arms: protect-by-freezing and
  grow-frozen match on all runs; the plain arm differed on 8 of 12 because of a
  flaw in growth's Python (stale residual in `add_aligned_node`), and with that
  flaw fixed it matches bit for bit on 10 of 10.

## Findings (recorded)

- `l002`: one output per task masters two tasks on 60/60, signal input on 45/60.
- `l001`/`l003`: for one task only the growth family is necessary; removal by trial
  lifts "smallest network" from 75% to 88%; naive weakest-connection removal hurts.
  Smallest grammar for one task: 28,800 strategies.
- `l004` (supported but misleading, see `l005`): a flaw in the first sequence
  grammar made removal destroy old skills. `l005` (supported) shows the fix. `l006`
  (refuted): on three-input tasks random freezing does not help; the aligned node does.

## What the language still cannot say (full list in section 11 of the design)

State inside a strategy (counters, momentum); choosing which questions to show;
training on a copy with an objective other than the error (so `aligned` is a
built-in recipe); changing a node's squashing function or the representation
mid-run; writing new tasks; recurrent connections.

## Verified and assumed

Verified by running: everything under "Proof". Assumed: (1) the single random
stream and draw order of section 4 of the design; (2) the survey results hold for
the tasks and budgets named in each record, nothing more (one task, or two
three-task sequences; 3 seeds per strategy; 400 to 1,500 strategies); (3) the
survey's "smallest network" counts only hidden nodes and connections as the
tasks agent's yardstick does; (4) `search`'s own family has not been run through
the interpreter (its random numbers come from pre-drawn tables, so bit-equality
is impossible); I only checked by reading that every one of its 15 choices maps
to a construct here (reuse of hidden nodes, the five old-task modes, freeze
factor, thaw, three removal levels).

## What I would do next

1. Give `search` the grammar and ask it to confirm its fast engine against
   `gnlang.run` on a sample of drawn strategies (same seed, same `network` dict).
   It needs its random numbers to come from the same stream, or a "table" source
   added to the interpreter.
2. Add a family for the careful protection rule (freeze only nodes with a positive
   dependence for an old task, then add an aligned node at once) and rerun `l006`.
3. Add the three recipes `growth` and `search` may want: split a connection with a
   node, copy a node (function-preserving growth), and a way to train a copy with
   another objective, so `aligned` can be written out instead of built in.
4. Proposal for the coordinator (posted on the board): update `docs/components.md`
   (teaching strategy to version 0.2, task schedule to 0.2, pointing at
   `docs/formal-language.md` and `growing_networks/work/language/`).
5. Record `gnlang.fingerprint` of the strategy files in every new experiment record.

## Unsure

- The cost unit: I recommend questions (passes times questions per pass). Not tested
  against how the others count examples.
- `dependence` for several old tasks is the drop of the mean score, so one task's
  drop can hide another's gain. `breaks` is the stricter test.
- The three-input survey is small (9 and 51 strategies in the arms the verdict
  compares). Its refutation says "not shown", not "shown not to help".
