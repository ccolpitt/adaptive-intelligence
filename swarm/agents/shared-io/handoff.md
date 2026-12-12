# Handoff: `shared-io` (round four)

Started 20:42 UTC, written about 21:45 UTC. Nothing is running. All code and raw rows are in
`growing_networks/work/shared_io/` (about 6 MB, no weights saved). The protocol (channels, codes, arms,
how work is counted) is written at the top of `growing_networks/work/shared_io/sio.py`.

## The plain answer

**Can one set of outputs serve many tasks?** Yes. One question channel, one task-naming channel and
**one** shared yes/no output node learned 8, 16 and 40 logic tasks, and 8 logic plus 8 number-comparison
tasks together, on every run once the hidden layer was large enough (4, 8 to 12, 8 to 12, and 16 hidden
nodes). A shared 7-node number output learned six number tasks (add, one more, double, max, min,
absolute difference) with 16 hidden nodes. Going from 8 to 40 tasks needed about 2 to 3 times as many
hidden nodes, not 5 times.

**Which way of naming the task made it work?** A **multiplier on each hidden node that can be negative**
(a "signed gate": the node's output times tanh of a learned number for the task). With 8 tasks and only
4 hidden nodes it learned all 8 on 10 of 10 runs; naming the task by extra inputs did so on 4 of 10; a
multiplier limited to 0 to 1 did so on 0 of 10. A node that cannot be turned negative cannot be "same" for
one task and "different" for another. Costs: at 16 tasks the signed gate cost 1.2 times the work of an
output per task (0.6 compute + 0.4 memory, relative); the other ways cost 1.8 to 2.9 times.

**Mastery on tasks the network was never trained on.** Depends entirely on how the task is named.
- A **free label** (a learned vector or gate row per task) found from half of a held-back task's
  questions predicts its other questions at **0.52 accuracy**, no better than guessing (the majority answer
  scores 0.61). Mastery is at chance.
- A **structured instruction** (7 nodes: which of four base functions, and which of the three inputs are
  negated) answers combinations never trained on, with no fitting at all, at **0.83 to 0.86 accuracy**
  (majority answer 0.35; copying the trained task with the nearest instruction 0.62). That is
  with 26 of 32 combinations trained; it falls to 0.65 with 6 trained (so mastery rises with the number of
  tasks trained on: 0.65, 0.80, 0.82, 0.86 for 6, 12, 18, 26 trained, signed hard gate). Multiplying
  helps when training tasks are few: at 12 trained combinations 0.80 against 0.70 for the same
  instruction fed as extra inputs. All of a held-back combination's questions were right for 2.7 of 6
  combinations (hard gate), so this is not full mastery.

**Do gates protect old tasks on their own?** No. Taught one after another with nothing frozen, the signed
gate keeps 3.1 of 8 (6.0 of 16) tasks, the same as one output per task (3.0 and 5.8). Exactly zero
gradient for switched-off nodes (hard gates) did not change that (3.6 of 8). Freezing the nodes a finished
task switched on keeps more (7.3 of 8, 14.7 of 16) but freezing the whole hidden layer and adding an
output column per task still keeps more (8 of 8, 15.5 of 16) and is cheaper.

## Experiments (every one registered before it ran; verdicts computed from the prediction)

All headline figures are means or medians over 10 runs with different seeds (0 to 9); settings were chosen on
seeds 100 to 103. "Learned" means every question right with nodes whose multiplier is at most 0.5 treated as
truly switched off. Reproduce each with `taskset -c 11 .venv/bin/python growing_networks/work/shared_io/<file> --table`.

| id | file | question | verdict | headline |
|---|---|---|---|---|
| s001-name-the-task | e1_naming.py | which way of naming the task works with one shared output | refuted (2 of 8 parts) | signed gate 10/10 at 8 tasks, 4 hidden; inputs 4/10; 0-to-1 gate 0/10. Refuted parts: the control also failed once at 4 hidden (9/10), and the signed gate got 7/10 at 16 tasks and 6 hidden |
| s002-mastery-held-back-tasks | e2_mastery.py | find a held-back task by changing only its own numbers | supported | with all questions every arm gets 1.00 (nearly empty test); gate needs 3.2k connection uses against 11.5k from nothing; unseen-question accuracy at chance |
| s003-gating-protects-old-tasks | e3_sequential.py | does gating alone protect | refuted | kept 3.1 of 8 (see above) |
| s004-two-skills-one-output | e4_twoskills.py | do two skills use different parts | supported | skills separate (selectivity 0.22 against 0.11 shuffled) but task-as-inputs separates most (0.37) because skills read different inputs |
| s005-mastery-structured-family | e2_mastery.py --setting struct | free labels on a structured family | refuted | 0.52 on unseen questions against 0.61 majority |
| s006-hard-gates | e5_hard.py | 0/1 and -1/0/+1 gates, exact zero gradient | refuted | learn like soft gates, protect no better |
| s007-shared-number-output | e6_numberout.py | shared 7-node number output | refuted (relatedness part) | all arms learn all 6 at 16 hidden; memory 368 against 832 numbers; compute 1.6 against 0.7 million; related tasks add~one more share FEWER nodes (overlap 0.02) than unrelated ones (0.15) |
| s008-structured-instruction | e7_instruction.py | zero-shot on unseen combinations | refuted (gate did not beat inputs at 26 trained) | 0.83 to 0.86 zero-shot |
| s009-instruction-scale | e8_scale.py | does it rise with trained combinations | supported | 0.65 to 0.86 for 6 to 26 trained |
| s010-forty-tasks | e9_manytasks.py | 40 tasks | refuted (output-per-task and inputs did not fail at 8 hidden) | all 40 learned at 12 hidden by 4 arms |
| s011-fewshot-instruction | e10_fewshot.py | few questions to correct an instruction | refuted | offsets do not beat zero-shot |

`s000` in the list is another agent's. Unregistered, tuning only: `tune1.py` to `tune4.py` and `tune2.log` (seeds 100 to 103).

## What to be careful about

- **Tasks are tiny.** A logic task has 4 or 8 questions. Showing "all questions" is nearly an empty test (a
  new output column fits any labelling), and the 40-task result is weak evidence about capacity. The
  honest generalisation test is unseen questions or zero-shot combinations.
- **Run budgets were cut to fit the time.** s001 uses at most 1000 steps (registered 2000) and five sizes were
  trimmed to four per task count; `e1_runs_2000steps_partial.jsonl` holds the 55 rows of the first attempt.
- **s004's "used" measure** (cutting one hidden node lowers the task's accuracy) shows almost no dependence for
  logic tasks, because other nodes cover. I added a second, loss-based definition (cut raises loss by more
  than 0.05) in the same rows (`used_loss`), but the registered verdict uses the accuracy-based one. Neither shows clean regions.
- **Hidden-reads-hidden was not used.** One hidden layer only; the new default was not needed at this size.
- **Work for gates** counts a node with multiplier at most 0.5 as off and counts the forward pass of the
  hard check; training accuracy is checked each step with that hard pass (counted). Adam's extra numbers are left out of memory for every arm.
- **Single-seed outliers** are not in the headline numbers; all tables are over 10 runs.

## Terms I introduced (for the glossary)

- **Signed gate**: each hidden node's output is multiplied by tanh of a learned number for the task; it can be negative.
- **0-to-1 gate / soft gate**: multiplied by a sigmoid instead; cannot flip a node.
- **Hard gate**: forward pass uses exactly 0 or 1 (or -1, 0, +1), gradient passes straight through to the learned number.
- **Task vector gate**: the multiplier is the match between a learned vector for the task and a learned vector for the node.
- **Structured instruction**: task named by a code with parts (base function, input negations) rather than a free label.
- **Zero-shot**: asking about a task with only its instruction, nothing fitted.
- **Selectivity** of a node: difference between the share of one skill's tasks and the other skill's tasks that use it.

## What I would do next

1. Make the structured instruction part of node growth: when a new base function appears, add an instruction node and grow hidden nodes
   with their gate rows reading it (idea i135 area). Test zero-shot on a new combination of old parts after teaching a new part.
2. Protection: send a new task to nodes no old task uses (gate rows as a penalty) and compare with freezing (idea i137).
3. Redo s004 with group cuts instead of single cuts (idea i138), then ask whether regions form once the tasks have many questions.
4. Redo the held-back test where tasks have many questions each (for example 6-input logic or two-digit arithmetic), so that "learned" is not trivial.
5. Make related number tasks share nodes by giving them one instruction with an argument (idea i139).
6. The vectors agent's record of attribution per node and task could replace my single-cut ablation in s004; `growing_networks/work/shared_io/e4_runs.jsonl` has the gate rows to compare.

## Ideas logged

i134 (tested: s011), and five more in the log from `shared-io`: group cuts, free-label vectors pulled together, gates sent to unused nodes, growing the instruction channel, number tasks with an argument.
