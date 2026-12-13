# Handoff from `world`, round nine

## The answer to the question in the box

**Yes to both parts, with one important qualification.** A small network grown from one neuron (about 10 hidden neurons) learns the next state of a tiny ball world exactly on every question it is taught, and is right on about 70% of states it was never shown; and a learner that first watches random pushes, learns that predictor and plans inside it solves a reach-and-stop control task from every start with a median of 150 real steps of the world, against 2,660 for a table learned by trial and error (18 times fewer, 5.9 to 31 times on the ten seeds). **The qualification:** a plain memory of the transitions seen, with no network, solves the same task with a median of 175 watched steps. So most of the saving comes from having any model to plan in. The grown predictor matters for plans that reach the goal in the fewest steps from every start (median 650 watched steps; the memory fails to get there within 1,200 on 9 of 10 seeds), and it costs about 19,000 times the compute of the table.

## What the world is, and what was built

The world is a ball on a line of 16 positions with a whole-number velocity from -3 to +3. In each step a push of -1, 0 or +1 is added to the velocity (the result cut off at -3 and +3), the ball moves by the new velocity, and at either end it bounces (it comes back as far as it would have gone past the end and its velocity changes sign). A **state** is a (position, velocity) pair (112 states). A **question** is a state with a push (336 questions). The answer is the next state. Everything is whole numbers and exact. The written definition as a channel and a task family, with three proposed next rungs toward force and mass, is `swarm/agents/world/world_definition.md`.

The prediction ladder has three rungs, each a set of questions: **r1** constant velocity (100 questions where the ball stays on the line), **r2** the same with bounce (112), **r3** with push as well (336). The control task asks, from every start state, for pushes that put the ball at position 11 with velocity 0 in as few steps as possible (111 start states).

All networks are one hidden layer of tanh neurons, cross-entropy or squared error as the answer code needs, Adam (full batch, learning rate 0.03), weight decay 0.003 on the first layer, grown from one neuron by the round-nine rule (add one neuron when the loss has not fallen 1% in 100 steps and a training question is wrong; stop at the first size where every training question is right). The code is private (torch), in the style of `growing_networks/work/squeeze/sq.py`, not the shared network 0.3.

**Held-back states.** A random third of the 112 (position, velocity) states is held back. For questions with a push, a question is held back when its *pushed* state (position, and velocity after the push but before the move) is held back; otherwise a held-back question would have a twin with no push in the training set and the result would flatter the network. A held-back question counts as right only if both the next position and the next velocity are exactly right. The two baselines of `swarm/ROUND6.md` (always give the commonest answer; copy the answer of the nearest trained question) are both right on **0%** of held-back questions on every rung, because the next position differs between neighbouring questions.

## Results, experiment by experiment

Every experiment was registered before it ran (`growing_networks/records/experiments.jsonl`), on seeds 0 to 9, with settings tuned only on development seeds 100 to 102. Numbers are medians over the ten seeds. Result files are `growing_networks/work/world/<id>_results.json`.

### w001: how to show the state and write the answer (verdict: refuted; 4 of 7 clauses held)

Share of held-back questions exactly right, with the number of runs (of 10) that fitted every training question:

| Input code | Answer code | r2 held back | r3 held back | Fitted r2 / r3 |
|---|---|---|---|---|
| ordered (thermometer) | one yes/no neuron per step between values | 0.39 | 0.37 | 10 / 10 |
| ordered | one neuron per value | **0.08** | **0.05** | 10 / 10 |
| ordered | one number per quantity (rounded) | **0.68** | **0.70** | 10 / 10 |
| one neuron per value | one yes/no per step | 0.42 | 0.38 | 10 / 10 |
| one number per quantity | one yes/no per step | (did not fit) | (did not fit) | 0 / 0 |
| one number per quantity | one number per quantity | (did not fit) | (did not fit) | 0 / 0 |

- **An answer with one neuron per value cannot name an answer no training question had**: it is right on 8% of held-back states with no push, against 39% for ordered yes/no answers and 68% for one number. This is the round-seven finding about number codes, met again on the output side.
- **Giving the position and velocity as plain numbers does not work**: no run fitted the training questions within 40 neurons, because the bounce is a fold that a network cannot make from one number.
- **Contrary to the prediction, one-hot input was not worse than ordered input** (0.42 against 0.39 on r2): inside the spread. The ordered input is cheaper on r3 (10 hidden neurons for one-hot input, 6 for ordered).
- **Reading velocity from two positions one step apart costs held-back accuracy**: 0.39 against 0.64 when velocity is given, on the constant-velocity rung. After a bounce the two positions no longer say the velocity at all (the ball has turned), so the pair cannot be used on r2 or r3. The state is therefore shown as position and velocity.
- Refuted clauses: the ordered yes/no answer beat the one-neuron-per-value answer by 4.8 times, not the 5 times predicted; ordered input did not beat one-hot input; r3 held-back accuracy of the yes/no answer was 0.37, not above 0.6.

### w002: the ladder of prediction tasks (verdict: refuted by one clause, interior held-back 0.71 against the predicted 0.8)

Ordered inputs, one number per quantity as the answer (in larger units than w001: position divided by 3; chosen after w001 because on development seeds the w001 units failed to fit the full 336 questions on 3 of 3 development seeds, while the larger units fitted on 3 of 3, at a held-back accuracy near 0.6 on those seeds):

| Rung | Hidden neurons | Training steps | Held-back right | Of held-back, bounce questions | Of held-back, other questions |
|---|---|---|---|---|---|
| r1 constant velocity | 3 | 1,030 | 0.94 | not applicable | not applicable |
| r2 with bounce | 7 | 3,330 | 0.65 | **0.00** | 0.71 |
| r3 with push | 10.5 | 4,380 | 0.70 | **0.03** | 0.80 |

- **Every rung was learned to every training question right on 10 of 10 seeds**, growing from one neuron.
- **A bounce is harder: it wants about twice the neurons** (3, then 7), and it is where unseen states fail. Held-back bounce questions are right 0% (r2) and 3% (r3) of the time, held-back questions that do not bounce 71% and 80%. Fewer than 20 held-back questions bounce per seed, so the bounce is the part the network does not infer from what it has seen.
- **A push is cheap** (7 to 10.5 neurons) and was learned mainly by adding neurons.
- **How many questions are needed**: held-back r3 accuracy rises 0.40, 0.51, 0.70, 0.71 as the share of states taught goes 33%, 50%, 67%, 83%. It does not reach 100% at any share, because the bounce states are never inferred. Every question must be taught for every answer to be right.

### w003: does an earlier rung help a later one? (verdict: supported)

One network taught r1, then r2, then r3, weights left open, growing as needed, against each rung from one neuron, against the earlier rungs taught with shuffled answers. Medians over 10 seeds:

| | r2 steps | r3 steps | Three rungs, steps | Hidden neurons at the end | Compute (multiply-adds) |
|---|---|---|---|---|---|
| each rung from nothing (separate networks) | 3,330 | 4,380 | 8,775 | 20.5 across three networks | 5.6e8 |
| ladder, true answers | **2,125** | **3,170** | **6,180** | **11 in one network** | 5.3e8 |
| ladder, shuffled earlier answers | 1,185 | 4,695 | 10,830 | 17 | 1.4e9 |

- **The earlier rungs helped by about a quarter in steps**: r3 took 0.72 times the steps (ratio of the medians; 0.84 as the median of per-seed ratios; below 1 on 8 of 10 seeds), and the three rungs together 0.70 times (0.77 per seed; below 1 on 10 of 10 seeds). The shuffled control needed 4,695 steps for r3, more than from nothing, so this is reuse and not a warm start.
- **One network of about 11 neurons does the work of separate networks of 20.5 neurons in total**, which is 0.54 times the neurons.
- **Compute is about even**: the ladder spent 0.95 times the multiply-adds of separate networks (median of per-seed ratios 1.1; below 1 on 4 of 10 seeds). This is the project's one-network milestone in miniature, and it is not yet reached on compute, only on size and steps.

### w004: several steps ahead (verdict: supported)

The r3 network feeds its own rounded answer back in, with random pushes, from every one of the 112 starts (3 push sequences each):

| Steps ahead | Two thirds of states taught | Five sixths taught | All taught |
|---|---|---|---|
| 1 | 0.90 | 0.96 | 1.00 |
| 2 | 0.83 | 0.91 | 1.00 |
| 3 | 0.76 | 0.88 | 1.00 |
| 5 | 0.62 | 0.81 | 1.00 |
| 8 | 0.48 | 0.73 | 1.00 |

- **A path that stays on taught questions is exact at every depth (100%)**, as expected; the loss is entirely paths that touch a question that was not taught. Over eight steps, 96% of paths do so when two thirds are taught.
- **Compounding is mild**: of paths that touched an untaught question, 69% are still exact after one step and 47% after eight.

### w005 and w006: the control task and new tasks (verdicts: w005 supported; w006 refuted by one clause)

Real steps of the world needed until the greedy policy reaches the goal from every start. The table learner is tabular Q-learning (-1 per step, random starts, epsilon-greedy; learning rate 1 and epsilon 0.1 tuned on seeds 100 to 105, where results were flat). The predictor learner watches random pushes from random starts (8 steps per try), grows a predictor on the distinct questions seen, and plans by searching its 336 answers for the fewest steps to the goal; the watching size is checked every 25 steps up to 300, then every 50 up to 600, then every 100 up to 1,200. Both learners stop at the first size that a test in the world (not counted as tries) shows solves every start. Medians over 10 seeds:

| Learner | Tries to solve every start | Tries to solve every start in the fewest steps | Multiply-adds |
|---|---|---|---|
| (a) table, trial and error | 2,660 (880 to 5,420) | 6,620 (4,940 to 8,900) | 2.6e4 |
| (b) watch, predictor, plan | **150** (75 to 275) | **650** (400 to 1,100) | **4.9e8** (8.6e7 to 2.9e9) |
| (c) plan with the true rules | 0 | 0 | 6.0e3 |
| memory of seen transitions, no network (w007) | 175 (75 to 350) | not within 1,200 on 9 of 10 seeds | small |

- **Tries.** (b) needed 5.9 to 31 times fewer tries than (a) on every one of the ten seeds (18 times from the medians, 16 as the median of per-seed ratios); to reach fewest-step plans from every start, 10 times fewer.
- **Compute**: the predictor learner costs about 19,000 times the multiply-adds of the table (median), counting every predictor trained along the watching schedule. A table update is a handful of operations; training a network on a few hundred questions for thousands of steps is not. Tries and compute point in opposite directions in a world this small. The ratio would shrink only if real tries cost far more than a multiply-add, which is the case for a real robot and not for this simulation.
- **A caution about "solved"**: the control task counts a start as solved if the goal is reached within 40 steps, while the fewest steps from any start is at most 8. This is lenient for both learners (in one seed the table's policy "solved" a new task after 20 tries by a poor policy). The fewest-step column is the strict criterion.

**New tasks (w006).** The same predictor, with no new real tries, was used to plan three new tasks in the same world: a new target (position 4, stop), reaching position 11 at velocity +2, and reaching 11 and stopping while never entering position 7. The table starts again from nothing for each:

| New task | Table: tries from nothing | Predictor: extra watching beyond the base task | Share of starts the base predictor already solves |
|---|---|---|---|
| target 4 and stop | 2,020 | 0 (max 25) | 0.99 |
| reach 11 at velocity +2 | 2,370 | 0 (max 175) | 1.00 |
| reach 11, avoid position 7 | 2,190 | 12.5 (max 175) | 0.99 |

- The new task needed almost no new tries: the median extra watching was 0, 0 and 12.5 steps against about 2,000 to 2,400 for the table. Nine of the ten seeds needed at most 50 extra steps on each of the first two new tasks, and eight of ten on the avoid task. Refuted clause: the prediction was a median of 0 on all three; for the avoid task it was 12.5.

### w007: is it the predictor, or just having a model? (verdict: supported, a close call)

The same watching and planning, but the model is a memory of the transitions seen (a question never seen goes nowhere). It solved every start with a median of 175 watched steps (the predictor 150), and reached fewest-step plans from every start within 1,200 watched steps on 1 of 10 seeds (the predictor on 10 of 10, median 650). For the avoid task it needed 575 steps against 212 for the predictor. So the grown predictor's generalisation shows where the plan needs exact answers for questions never watched. The prediction (memory needs more than 150 steps and more than 650 for the fewest-step plan) held by a narrow margin on the first and clearly on the second.

### w008: a constant pull (gravity) (verdict: refuted; two clauses held)

Every step the velocity drops by 1 toward position 0 before the push; no node tells the network. Same 336 questions, answers recomputed:

| | Steps | Hidden neurons | Held-back right |
|---|---|---|---|
| from one neuron | 6,225 | 12 | 0.65 |
| after the plain-world network, weights open | **1,235** | 12.5 | 0.70 |
| after the plain-world questions with shuffled answers | 1,230 | 29 | 0.04 |

- **The plain-world network nearly knows the pulled world**: 5 times fewer steps than from nothing, with 2.5 more neurons. This is real reuse for the whole network, but **it is not more than a shuffled warm start in steps** (1,235 against 1,230): the shuffled network got there in the same steps by using 29 neurons and answering unseen states 4% of the time, so only the true-answer network is useful. Refuted clauses: the pulled world needed 1.5 more neurons than the plain world (prediction: more than 2); steps after the plain world were not below 0.9 times the shuffled arm.

## What was designed and what was found, briefly

**Designed:** the world and its three-rung ladder; the held-back rule based on the pushed state; the answer code in larger units (`number2`); the three control learners and the memory control; the check that a start is solved; the compute count (3 multiply-adds per connection per training question per step, plus 336 queries, plus the planning sweeps); the written definition.

**Found:** the answer code decides whether a network can name unseen states; a bounce, not a push, is what makes the world harder and what unseen states fail on; an earlier rung helps by reuse; a world model gives about 18 times fewer real tries on a control task at about 19,000 times the compute, most of that saving available from a plain memory, and the grown predictor adds fewest-step plans; new tasks in the same world need almost no new watching; gravity is nearly free for a network that knows the plain world.

## How sure I am

- **High** that the table needs thousands of tries and the model-based learner a few hundred, and that the model learners need more compute (the ratio is 5.9 to 31 on every seed, and the multiply-add ratio is above 1,000 on every seed).
- **High** that one neuron per value fails on unseen states and that numbers given as single plain numbers do not fit.
- **Moderate** that the ladder helps by 0.7 times in steps (8 to 10 seeds of 10 below 1, but a small effect on small networks) and nothing definite on compute.
- **Moderate** on w007 (175 against 150 is inside the seed spread; the fewest-step comparison is clear).
- **Low** on the held-back accuracies as a measure of how well the network "understands" the world: 33 to 111 held-back questions per seed, and only 5 to 18 of them bounce.
- Not tested: a second dimension; a table learner that is itself helped (for example by remembering its own transitions and replaying them, which would make it a model-based learner); a small network learning from reward as the model-free learner; product neurons for the bounce; other worlds. The table is a strong, tuned baseline for 112 states, and a network learning from reward would almost certainly need more tries, not fewer.

## One command that would most quickly show me wrong

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python growing_networks/work/world/w005_control.py --seeds 30 31 32 33 --dry --out $KIROCREW_SCRATCH/w005_other.json
```

It takes about 7 minutes, accepts any seeds, registers nothing and does not overwrite the registered result files. It would show the headline wrong if, on other seeds, the median tries of the predictor learner were not under a quarter of the table's, or if the predictor learner failed to solve every start within 1,200 watched steps. (I ran it on seeds 20 to 23 before handing off: see below.)

**Result of that check on seeds 20 to 23 (not used before):** the table needed a median of 2,570 tries to solve every start and 5,960 to solve every start in the fewest steps; the predictor learner 87.5 and 675 watched steps (29 and 8.8 times fewer), with 7 hidden neurons and about 1.2e8 multiply-adds against 2.4e4 for the table (about 4,900 times). The predictor solved every start within 225 watched steps on all four seeds. The new-task result repeated: extra watching was a median of 12.5, 0 and 62.5 steps for the three new tasks, against 2,140 to 2,620 tries for the table, and again the clause 'median extra watching is 0' failed for the new target and for the avoid task. The headline held.

## What I would do next

1. Make the table learner stronger in the ways a model-free learner can be (a small network learning from reward, and a longer horizon), to see whether the tries gap stays.
2. Give the bounce its own part (a neuron that folds, or a product neuron) and see whether held-back bounce questions rise from about 0%.
3. The first of the proposed rungs toward force and mass: velocity change equal to force divided by mass, with (force, mass) pairs held back (see `world_definition.md`).
4. Choose which questions to watch instead of watching at random (idea log).

## Files

- Code: `growing_networks/work/world/wlib.py` (world, codes, grown network), `control.py` (control task, learners), `h.py` (registration harness), `w001_codes.py` to `w008_gravity.py` (experiments), `chain.sh`, pilots `pilot*.py` and `tuneq.py` (development seeds only).
- Results: `growing_networks/work/world/w00*_results.json`, `growing_networks/records/experiments.jsonl`.
- Notes: `swarm/agents/world/notes.md`; world definition: `swarm/agents/world/world_definition.md`.
- Nothing is running. No weights or checkpoints were written.
