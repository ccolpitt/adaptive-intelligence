# 20261214 Handoff, `experts`, round eleven: can parts of one network serve different tasks by themselves?

Written 2026-12-14 for a reader who was not there. Experiment record: `e001-switches-from-instruction` (registered before the runs, result written by the protocol).

## The plain answer

Partly. Yes, a network with nothing reaching in from outside does come to use only about 6% of its neurons per task (8 of 128), related tasks use the same neurons more than unrelated tasks (16% overlap against 1.7%), each used neuron serves 2.35 tasks (round seven: 1.4), and the saving is real in code: choosing the open neurons first made answering 16 times faster than computing every neuron and masking. No, answering a question does not take fewer multiplications than on a separate network for each task. It takes 1.13 times as many in the neuron loop (a ratio of two counts of multiplications; below 1 would be good), 1.29 times once the cost of working out the switches is spread over a task's 256 questions, and about 39 times as many if the switches are worked out afresh for every single question. The reason is the same as in round seven: a task opens about 8 neurons, and a separate network for it needs about 7.

## What was designed and what was found

Designed: the network (below), the 30-task bank (24 trained, 6 held back), the real answering code, and four teaching set-ups. Found: everything under "Results". The earlier round-seven and round-eight code (`growing_networks/work/router/`) was imported, not changed.

## How the network switches parts of itself off, exactly

Code: `growing_networks/work/experts/exlib.py`. Everything is ordinary PyTorch.

- **Inputs.** The question is 8 bits (as +1 or -1). The instruction is 14 numbers on ordinary input neurons: three for the skill (product residue, sum residue, or parity of chosen bits), then either which modulus m (five numbers) and a thermometer for the threshold k (six numbers), or which 8 bits count. A thermometer code means "k = 3" is written as +1,+1,+1,-1,-1,-1.
- **Controller.** A small part of the network reads only the instruction: 16 tanh neurons, then one output per hidden neuron (the gate logit). The gate is exactly 1 if the logit is above 0, otherwise exactly 0. The gate multiplies that hidden neuron's output. So a hidden neuron is switched off only by another neuron.
- **How the exact 0 or 1 is trained.** Forward pass: the true step function (exactly 0 or 1). Backward pass: the slope of a sigmoid of the logit instead (a "straight-through estimator", the standard trick for training through a step). Adam, learning rate 0.03.
- **Cost on switches.** The loss has 0.01 times the soft number (sigmoid values) of open gates of each task, added only for tasks already right on all 256 questions, ramped in after 800 steps. Without it nothing closes.
- **What the instruction also sets.** The same 16 controller neurons set, by linear maps, each hidden neuron's bias, its outgoing weight and the answer bias. This is what lets one neuron serve two tasks with different thresholds.
- **Keeping the best.** During training a copy of the weights is kept in memory whenever every task is right, with the fewest open gates (+0.1 per neuron ever opened). That copy is restored at the end. This is a rule inside the training code, not a person choosing.
- **Real saving** (`answer_selected`): the controller gives the open neurons' indexes, the columns of the weight matrix for those neurons are selected first, and only those are multiplied. The test that it works: same answers as the masked version, and 16 times less time.

## Results

Set-up: 30 tasks (three skills of ten: product residues "(a times b) mod m is at least k", sum residues, parity of 6 or 7 of the 8 bits); 24 trained, 6 held back (two per skill). Every number is the median over 3 random starts (seeds 100, 101, 102) that were not used for choosing settings (I tuned on seed 0 only, in `grid1.log` to `grid3.sh`). Separate networks were given every trick of the earlier rounds: one network per task, smallest hidden size in a grid of 1 to 24, both activations, two learning rates, three restarts, every try charged. They learned all 24 tasks on every seed with a mean of 7.1 to 7.5 hidden neurons, 65 to 67 multiplications per question.

"Right" means right on all 256 questions. A ratio is the shared network's figure divided by the figure of 24 separate networks; below 1 is good.

| Set-up | Tasks right of 24 | Open neurons per task | Neurons ever opened | Tasks per opened neuron | Overlap, same skill / different skill | Answering ratio, neuron loop only | Answering ratio, switches spread over 256 questions | Teaching ratio, against separate final runs only | Teaching ratio, against separate runs including size search | Memory ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| base: 128 neurons | 24 | 8.2 | 84 | 2.35 | 0.16 / 0.017 | 1.13 | 1.29 | 8.9 | 0.15 | 3.0 |
| ever: base plus a cost on neurons ever used | 24, 24, 24 | 9.0 (one seed collapsed to 84 open) | 80 (one seed 128) | 2.7 | 0.19 / 0.022 | 1.26 | 1.42 | 9.7 | 0.16 | 2.9 |
| small: 48 neurons | 24 (18 on one seed) | 14.2 | 48 | 7.1 | 0.36 / 0.13 | 1.91 | 2.0 | 10.1 | 0.18 | 1.7 |
| curr: one skill at a time first | 16 (15 to 17) | 7.8 | 76 | 2.5 | 0.17 / 0.019 | 1.06 (0.97 on one seed) | 1.20 | 6.6 | 0.11 | 2.6 |

Notes on the columns. "Open neurons per task" counts neurons whose gate is 1. Firing: only 6.4% of the 128 neurons fire per question in the base network (29% in the small one). "Teaching ratio against final runs only" counts multiplications and additions in teaching, tests and practice for the shared network against only the last successful run of each separate network; "including size search" charges the separate networks for every size they tried, as is fair, since the shared network also needed a search for its settings (that tuning is not charged to it, so 0.15 is flattering). Memory counts stored numbers, only neurons some task opens, and includes the controller; each neuron carries 59 numbers against 10 in a separate network.

- **Three ratios, answered.** Answering ratio: 1.13 to 1.29 in the base network, never below 1 except on one of three seeds in the curriculum set-up (0.97 loop only, 1.11 with switches). Teaching ratio: 0.15 against the full separate search, 8.9 against final runs only. Memory ratio: 3.0.
- **Time (one core, 25,600 questions at once for one instruction, mean over 20 tasks).** Selected-columns code 2.8e-8 seconds per question; the masked version computing every neuron 4.5e-7 (16 times slower); separate dense networks 1.4e-8. So the shared network, answering for real, is 1.9 times slower per question than separate networks (the gather of columns and the work of the controller cost more than they save at this size). Answering one question alone is 6 times slower (8.6e-5 against 1.4e-5 seconds). Counted multiplications, 39 times, for one single question with switches worked out afresh.
- **Repaying the teaching.** Against separate networks charged for their size search, shared teaching is already cheaper, so nothing is to be repaid. Against final runs only, answering is never cheaper, so the extra teaching is never repaid.
- **Do parts form, and do related tasks share them?** Yes. Skill-level parts form with no extra pressure: same-skill tasks overlap 10 times more than different-skill tasks. Sharing per neuron (2.35 tasks) is 1.7 times round seven's.
- **Pressures toward sharing.** A network too small (48 neurons) does share far more (7.1 tasks per neuron) but a neuron then serves tasks only by taking part in bigger, denser sums: 14 open neurons per task, answering twice as dear. The cost on neurons ever used did not help (it either changed nothing or, on one seed, made the network keep everything open). Teaching a skill at a time first made teaching cheaper and the open count lower, but left 8 or 9 tasks wrong on all three seeds: it never returned to all right. Not tuned further.
- **Held-back tasks.** A held-back task's instruction opens about 10 neurons, mostly (83%) neurons already used by its skill's trained tasks, but the answers are poor: 0.70 of questions right on average (no held-back task fully right, 0 of 18 on 3 seeds). Baselines: "copy the trained task with the nearest instruction" gets 0.75, "commonest answer of the trained tasks of that skill" 0.56, "always give the task's own commonest answer" 0.67. So 0.70 is above two baselines and below the nearest-instruction copy; the network has not learned a rule for new tasks, only a weak guess.

## The rule of no outside hands

Met on answering: the only things given are the question and the instruction, on ordinary inputs; the gate is computed by neurons from the instruction; no table by task number, no program picking neurons. Met on the real saving: the selection of columns is done by code that runs on the network's own gate values, in the same PyTorch program. Training rules (cost on open gates, keeping the best all-right state, the curriculum order set by a fixed schedule) are written in the code and run with their compute counted. One weakness to state: the curriculum arm's schedule (which skill first) was fixed by me in the script, not chosen by a learner; the round's third core idea (a learner picking its own order) was not used. The "cached switches for a task" in the 1.29 figure assumes the instruction stays the same for 256 questions in a row, which is a use of the network, not an intervention.

## How sure I am

Sure: the base network keeps all 24 tasks with 8 open neurons of 128 on 3 of 3 new seeds, and the answering ratio stays above 1 (1.12 to 1.19 on the loop, 3 of 3 seeds). Fairly sure: the time result (16 times against masking; 1.9 times against separate). Less sure: the curriculum set-up result (one of three seeds below 1 in the loop, but it never got all tasks right, so its 0.97 does not count). Not tested: more than 128 neurons, deeper hidden layers, per-neuron cost that makes a neuron cheaper than 9 multiplications, and training the controller on more skills so that held-back tasks could be answered. Three seeds are few.

## What I would do next

1. Held-back tasks: the controller is linear on thresholds, which are not linear in the instruction. Teach many more tasks per skill (the task bank is doubling) and check whether new tasks reach the nearest-instruction baseline.
2. A hidden neuron that serves two thresholds by being cheaper than 9 multiplications, for example by sharing the sum across tasks that differ only in k (ideas i212 in the log).

## The command that would show me wrong

Under a minute, other random start, writes no file:

```
cd /local/home/cmcol/projects/adaptive-intelligence && taskset -c 3 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python growing_networks/work/experts/pilot1.py 128 0 0.01 7 6000
```

Expect 24 tasks right, about 8 open neurons per task, about 85 neurons ever used, about 2.3 tasks per used neuron. Fewer than 6.5 open neurons per task with all 24 right would show me wrong (the answering ratio could then fall below 1). The full check, `e001_experts.py 200,201,202 --dry`, takes about 10 minutes per seed because of the separate-network search, so I did not name it as the quick one.

## Files

`growing_networks/work/experts/`: `exlib.py` (network, training, real answering, timing), `e001_experts.py`, rows in `e001_rows.json`, log `e001.log`, cached separate-network searches `sep_100..102.json`, tuning pilots `pilot1.py`, `grid1-3`. No weights saved. Nothing running.
