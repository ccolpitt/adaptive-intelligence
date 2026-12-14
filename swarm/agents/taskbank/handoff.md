# 20261213 Handoff: `taskbank` (round eleven)

Started 23:20 UTC, written about 00:35 UTC on 13 December 2026 (clock of this machine). Nothing is running.

## What it means

The bank of skills and tasks was **61 tasks in 12 skills** and is now **130 tasks in 24 skills** (2.13 times). 69 of the 101 tasks whose questions are written out in code build on at least one other task, and the code checked each such relation on every question (58 of the 69 new tasks; 11 of the 32 older tasks regenerated). 15 more older tasks (games, ball world, pictures, sounds) are declared to build on another task but were not rechecked. 5 tasks are special cases (same answers as part of another task) and are not counted.

## What was added and where

- `growing_networks/work/taskbank/bank.py`: every task's complete question list, the "builds on" edges, coding for learners, `to_core_task(name)` for the core scorer.
- `growing_networks/work/taskbank/check_bank.py` (result in `check_report.txt`: ALL CHECKS PASSED): completeness; answers worked out two ways agree; the 32 older tasks regenerated here equal the project's own files; no two tasks identical; all 77 edges hold on every question; no loop; core scorer accepts every task with an oracle.
- `growing_networks/work/taskbank/measure.py` and `measure_results.json`: rough smallest one-layer network per task (at least 4 of 5 starts, up to 64 hidden neurons, 3,000 steps). 100 tasks measured, every one learned. Hardest in this setting: `right4`, `next_pos_pushed`, `mid4`, `B3`, `B4` (24 hidden neurons). `B5` (2,160 questions) was not measured.
- `wiki/The task bank.md`: tables of all 130 tasks, Mermaid map, three orders, how to run. Map picture and source: `swarm/agents/taskbank/task_map.png`, `task_map.mmd`. Regenerate with `build_page.py`.
- Four ideas in the idea log (i302 to i305).

## The rule of no outside hands

No network was run except the small measurement, which is plain PyTorch trained by Adam with no outside intervention; nothing here switches neurons by task. The bank is data only.

## What I left out, and why

- Tasks that need memory over a stream, answers made of several numbers (sorting, the next ball state), and noisy seeing and hearing: each needs a change in how answers are scored or shown. Proposal for the owner to decide.
- `n_plus_one_check` does not build on `n_plus_one` (successor of 7 is not a question of the latter); no edge recorded.
- Edges for the 29 external older tasks are declared from their design, not checked.

## Things the owner should decide

1. Whether the bank should also hold the external tasks as generated question lists, so that their edges can be checked.
2. Whether "g is simpler than the task" should be measured (idea i303); it is only judged now.
3. Whether the take-away `stones_move2`/`stones_move3` (identical to the remainder) should stay.

## One command that would show me wrong (under 10 minutes)

`cd /local/home/cmcol/projects/adaptive-intelligence && taskset -c 8 .venv/bin/python growing_networks/work/taskbank/check_bank.py` (about 20 seconds; writes only `check_report.txt`). To try other random starts for the difficulty guide, change `SEEDS` in `measure.py` and run it on a few tasks, for example `measure.py parity6 add4 right4`, after moving `measure_results.json` aside (it does not overwrite other registered files, but it skips tasks already in its results file).

## Not done

No experiment was registered (this is a bank, not a hypothesis). The measure is one setting and five starts.
