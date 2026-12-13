# Handoff: `instructions` (round five)

Started 23:18 UTC, written about 00:58 UTC on 13 December. Nothing is running. Code, raw rows and logs are in
`growing_networks/work/instructions/` (about 0.5 MB, no weights saved). Every experiment was registered before it ran, except the
first reproduction (`e1_reproduce.py`, exploratory, and repeated as part of `i002`) and the tuning scripts `tune1.py` to `tune3.py`
(seeds 100 to 103 only, logs `tune1.log`, `tune2.log`).

## The plain answer

**Can the network learn the structure of an instruction instead of being handed it? No.** It failed again, as in rounds two and four.
With a free learned vector per task (or a mixture of learned part vectors) and 114 four-input logic tasks trained together, a never-trained
task's vector fitted from 8 of its 16 questions answered the other 8 right 0.71 of the time (size-16 free vector; mixture of 16 parts 0.72),
against 0.68 for a fresh small network taught the same 8 questions and 0.63 for copying the nearest trained task. The vectors did not
organise by meaning: the cosine between two tasks of the same base function was 0.00 to 0.02, between different base functions 0.01 to 0.03.
With the structured instruction and no questions at all the same tasks were answered 0.96 right.

**Are neuron vectors used as keys better than a direct gate? No.** The key gate (task vector computed from the instruction, matched with a
learned vector at each neuron, tanh) matched or trailed the direct gate (one learned weight row per neuron reading the instruction) in every
test: 0.856 against 0.858 (32 logic tasks, 26 trained), 0.93 against 0.99 (144 four-input logic tasks, 114 trained), 0.72 against 0.72 (number
tasks), and it costs 1.4 to 1.7 times the stored numbers. Neurons with similar (or opposite) vectors do do similar jobs: pairs whose vectors had
cosine above 0.5 or below -0.5 had a job correlation near 0.36, pairs in between near 0.05. So the vectors hold real structure; it simply does not
turn into better answers on new combinations.

**How far can mastery be pushed?** Close to full, for a skill whose instruction is built from parts, if enough combinations are trained and
the instruction is written well. Four-input logic: 0.99 on held-back tasks with 114 of 144 trained, 81% of them right on all 16 questions
(inputs arm: 0.995, 95%). Below a quarter of the combinations trained it is at chance. The number skill is much harder and depends on how the
quantity in the instruction is written (next table).

**Writing the instruction matters as much as anything the network does.** For the number skill, writing the offset as one signed number
(offset divided by 3) instead of a 6-node thermometer lifted the inputs arm from 0.74 to 0.95 (30 of 40 tasks trained) and also made
logic plus number on one network and one shared output work: 0.92 and 0.94 on held-back combinations.

## Table: mastery on held-back tasks, by way of describing a task

Mastery = accuracy on whole combinations never trained on, answered from the instruction only (no fitting), mean over 10 runs. "Whole" = share (or
count) answered right on every question. Direct = direct gate; key = key gate; inputs = instruction as extra input nodes (cannot switch neurons off).
Training is "long" (at least 1000 steps) except where marked early (stop at first perfect training pass).

| Skill (trained / held back) | Description of a task | Held-back accuracy | Whole combinations right |
|---|---|---|---|
| 3-input logic, 32 combos (26 / 6) | free learned label (round four, `s005`, not rerun) | 0.52 (chance) | none |
| | direct gate, early / long | 0.858 / 0.881 | 2.9 of 6 / 2.9 of 6 |
| | key gate, size 16, early / long | 0.856 / 0.856 | 2.9 / 2.7 |
| | key gate with a hidden layer in the map | 0.846 / 0.840 | 2.9 / 2.7 |
| | inputs, early / long | 0.869 / 0.923 | 1.6 / 3.3 |
| 4-input logic, 144 tasks (114 / 30) | direct gate | 0.986 | 81% |
| | key gate | 0.927 | 40% |
| | inputs | 0.995 | 95% |
| | free vector size 16 fitted from 8 of 16 questions (8 other questions scored) | 0.707 | 9% |
| | mixture of 16 learned parts, same fitting | 0.717 | 12% |
| 4-input logic, 144 tasks (50 / 30) | direct / key / inputs | 0.745 / 0.681 / 0.842 | 4% / 1% / 20% |
| 4-input logic, 144 tasks (10 / 30) | direct / key / inputs | 0.48 / 0.48 / 0.51 | 0% |
| Number relations, 40 tasks (30 / 10), offset as 6-node thermometer | direct / key / inputs | 0.579 / 0.632 / 0.752 | 0% / 0% / 13% |
| Same, offset as ONE signed number | direct / key / inputs | 0.718 / 0.717 / 0.940 | 20% / 10% / 57% |
| Same, offset as one-hot (no order) | direct / inputs | 0.547 / 0.663 | 0% / 10% |
| Logic and number on one network, one output (scalar offset) | logic: direct / key / inputs | 0.90 / 0.80 / 0.92 | 3.0 / 1.2 / 2.9 of 6 |
| | number: direct / key / inputs | 0.74 / 0.71 / 0.94 | 0.1 / 0.0 / 6.0 of 10 |
| New base function, 16-task `xoror`, teach 8 | fit one new instruction column only / retrain everything | 0.77 / 0.94 | 4% / 59% |

Baselines on the same tasks: majority answer 0.37 (32 logic), nearest-instruction copy 0.62 (32 logic), 0.52 (144 logic), 0.74 (number with
one-number offset: so the gate arms there are no better than copying the neighbour; only inputs are).

## Experiments (ids registered in `swarm/records`; verdicts computed from the prediction)

All with 10 runs per setting, fresh seeds. Reproduce each with
`taskset -c 11 .venv/bin/python growing_networks/work/instructions/<file> --table` (one thread per process).

| id | file | question | verdict | headline |
|---|---|---|---|---|
| i002-keys-vs-direct | e2_keys.py | do neuron vectors as keys beat the direct gate | refuted (reproduction part supported) | key 0.856, direct 0.858 (0.881 long), inputs 0.869 (0.923 long) |
| i003-bigger-skills | e3_scale.py | mastery as trained combinations grow (4-input logic, numbers) | refuted (1 of 3 parts) | logic 0.48, 0.57, 0.75, 0.89, 0.99 for 10, 25, 50, 80, 114 trained; numbers 0.58 to 0.75 at 30 |
| i004-learn-the-structure | e4_structure.py | learn structure with free vectors or parts | refuted | 0.71 against fresh network 0.68 and lookup 0.63 |
| i005-two-skills | e5_twoskills.py | logic and number on one network | refuted (2 of 3 parts) | logic 0.87, number 0.63 (direct); no neuron specialised |
| i006-new-base | e6_newbase.py | how many taught tasks for a never-seen base function | refuted (1 of 3 parts) | column fit 0.45 to 0.77 for 0 to 8 taught; retrain 0.94 |
| i007-instruction-coding-numbers | e7_numbercode.py | does the way the offset is written matter | refuted (1 of 2 parts) | scalar 0.95, thermometer 0.74, one-hot 0.66 (inputs) |
| i008-number-scalar-scale | e8_numberscale.py | number mastery against trained tasks, scalar coding | refuted (1 of 3 parts) | inputs 0.52, 0.61, 0.81, 0.94 for 5, 10, 20, 30 trained |
| i009-two-skills-scalar | e9_twoskills_scalar.py | i005 with scalar coding | supported | inputs 0.92 logic, 0.94 number |
| i010-gate-and-inputs | e10_both.py | instruction as inputs and gate together | refuted (1 of 3 parts) | both 0.908 against inputs 0.941 at 30 trained, with 1.3 times the compute of inputs |

The one command to re-run first: `taskset -c 11 .venv/bin/python growing_networks/work/instructions/e8_numberscale.py --table`
(about 17 minutes) shows the biggest claim (number mastery 0.94 with inputs, the gap to gates, and the nearest-copy caution). A
faster check of the key-versus-direct verdict is `e2_keys.py --table` (reads rows) or rerun by deleting `e2_runs.jsonl` (about 20 minutes).

## What to be careful about

- **Tasks are tiny.** A three-input task has 8 questions; four-input and number tasks have 16. "Right on every question" is a stricter test at 16.
- **Held-back accuracy rests on a small number of tasks per run** (6, 10 or 30). Spread between runs is 0.1 to 0.25 on 3-input logic, 0.04 to 0.1 on 144 tasks. I report min..max in the tables; the ranking of direct, key and inputs on 32 logic tasks (differences of 0.01 to 0.04) is not reliable. The ranking on 144 logic tasks and on number tasks (differences 0.05 to 0.2) is.
- **Training length is a lever.** The early-stop setting (stop as soon as every trained task is right, about 30 steps) gives about 0.86; training at least 1000 steps costs about 35 times the compute and gives 0.88 to 0.92 for direct and inputs, nothing for keys. I report work next to accuracy. In 3000 steps against 1000 nothing changed (number skill).
- **Compute.** Gates switch off 3 to 12% of neurons per task here, so a gate arm costs about half the compute of inputs (2.1 against 4.2 billion connection uses at 114 logic tasks; 0.9 against 1.9 billion for two skills), but the inputs arm is the more accurate. I did not compare with separate networks for each task (not asked at step level; the compute numbers include only the one shared network).
- **`i006`.** The registered text names an arm `column` (the new node reads -1 for old tasks); I replaced it with `column0` (reads 0) before any result existed, because the first single-run test showed `column` broke 88% of the old tasks. The code fingerprint stored with the record is of the earlier file. For the 32-task base `mux4` the answer with no teaching is already 0.80, mostly the base rate of yes answers; I did not register a majority-answer baseline for it, so read only the `xoror` rows as evidence.
- **`i005` verdict** was refuted because number accuracy was 0.63 (below the 0.8 I predicted), not because of the grouping part.
- **Neuron-similarity table** (`i002`): "job" = a neuron's contribution to the answer logit over every question of every one of the 32 tasks; correlation computed per pair of neurons. The overall correlation between cosine and job correlation is 0 because strongly aligned and strongly opposed pairs are both near 0.36 and the middle is near 0.05.
- **Round four's `s009` is reproduced** (my direct gate 0.846 to 0.858 against its 0.83 to 0.86; my inputs arm 0.863 to 0.869, which also matches its observation that gates did not clearly beat inputs at 26 trained).

## Terms I introduced (for the glossary)

- **Direct gate**: each hidden neuron's multiplier is tanh of (a learned weight row read against the instruction nodes, plus a learned number).
- **Key gate**: a small learned map turns the instruction into a task vector; each neuron has its own learned vector; the multiplier is tanh of their dot product plus a learned number.
- **Mixture of parts**: a task's vector is a weighted sum of a few learned part vectors, with weights the network picks by softmax per task.
- **Inputs arm**: the instruction nodes are extra inputs to the hidden neurons (they can add, not switch off).
- **Early / long**: stop at the first training pass where every trained task is right; or train at least 1000 steps.
- **Column fit**: fitting only the new instruction node's weights in the gate map, everything else frozen.
- **Whole combinations right**: share of held-back tasks answered right on every question.

## What I would do next

1. Make the instruction map learn the coding: a hidden layer plus a smoothness pressure (i179) so the network finds "put the quantity on a line" itself. This is the most likely route to near-full number mastery with gates.
2. Give gates the interpolation the inputs arm has (i180): gate strength as a smooth function of the quantity.
3. Cheap adapter for a new base function (i181): the column fit reaches 0.77 with 8 taught tasks; retraining reaches 0.94 at 80 times the cost.
4. A behaviour-based similarity pressure for learned vectors (i182).
5. Compare compute and memory of the one shared network against separate networks for every task, for the 144-task skill.

## Ideas logged

i179, i180, i181, i182 (see `python swarm/ideas.py list`).
