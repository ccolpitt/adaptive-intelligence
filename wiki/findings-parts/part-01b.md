### The one-network milestone

The one-network milestone is the first test we can run of conviction 1 (that skills sharing one set of neurons are learned faster, and with fewer neurons, than skills that each have a network of their own): one network taught several tasks one after another must use less compute (the multiplications and additions done in training and in tests) than a separate small network for each task, with every task still answered correctly. It is measured by the ratio of the shared network's compute to the separate networks' compute, so a ratio below 1 means that the shared network was cheaper. The ten findings below follow the milestone in time: it was reached on four nested bracket tasks ([finding K1](#k1)) and on the whole 16-task ladder ([finding L4](#l4)) against separate networks of fixed size, it was found to hold only when each task contains the one before ([finding L6](#l6), [finding M7](#m7)), and it was then corrected twice, to "about even" once the separate networks may use product neurons ([finding M4](#m4)) and to "not reached" once the separate networks are grown from small with a short warm-up ([finding N4](#n4)).

<a id="k1"></a>
### Finding K1. One network taught the four bracket tasks one after another used 0.71 times the compute of four separate networks, with every task learned, and the coordinator's check put the margin nearer 0.85.

| | |
|---|---|
| **When** | 13 December 2026, about 02:55 UTC (the agent's report; the coordinator's check was in the record by 03:11 UTC); round six |
| **Outcome** | Supports conviction 1 |
| **How sure** | Fair: the ratio was below 1 in 20 of 20 runs on two sets of random starts, but the coordinator's check with each side at its own best learning rate gave 0.85 with 3 runs in 10 above 1, and [finding M4](#m4) and [finding N4](#n4) later showed that the answer depends on how cheaply the separate networks are trained. |

**Where the research stood.** Until this point the whole 16-task ladder had cost more on one network than on separate networks. Round five's learner, which locked old neurons and added new ones, cost 1.6 to 2.2 times as much ([finding J7](#j7)), because reusing old neurons saved neurons but not training steps, and steps are what cost compute. A larger network that chose its own next task had come down to about 1.03 times ([finding K3](#k3)). [Finding J7](#j7) had named the next step: try the smallest slice of the ladder, the four bracket tasks, with weights left open.

**Hypothesis.** If any weight may change while a new bracket task is learned (this is called leaving weights open), an earlier bracket task can shorten the training of a later one, and since the three large bracket tasks are 99% of the ladder's compute ([finding J7](#j7)), one network should cost less than four separate ones. This rested on the earlier measurement that bracket task 3 took 362 training steps after bracket tasks 1 and 2, against 1,300 alone ([finding J5](#j5)).

**Experiment.** A bracket task is the work of evaluating an expression with brackets; bracket tasks 1 to 4 are nested, meaning each contains the one before. They have 27, 243, 486 and 432 questions (a question is one set of inputs with its right answer). A network is made of neurons, and a hidden neuron sits between the inputs and the answer; the network had two hidden layers of tanh neurons (tanh is the S-shaped curve each neuron applies to the sum of its inputs, called its activation function), was trained with cross-entropy (a loss that is small when the answers are right and confident) and Adam (a standard rule for changing the weights, the numbers on the connections), and had at most 8,000 training steps per stage. One network was taught bracket task 1, then 2, 3 and 4. Each step trained the new task together with the two earlier tasks that had done worst at the last test (these are called lessons), and every task was tested every 10 steps. The comparison was four separate networks, one fresh network per task. Compute counted every multiplication and addition in training, lessons, tests and failed attempts, on one count for both sides. The size of each side was chosen the same way: sizes from 4 to 96 hidden neurons were tried on ten runs (a run is one training from one random start, fixed by a number called the seed), and the size with the lowest median compute was kept. The cheapest separate networks had 12, 44, 56 and 64 hidden neurons, and the shared network had 44. The coordinator (the AI session that briefs the agents and repeats one main result of each from random starts the agent did not use) then re-ran the comparison and tried other learning rates (the size of each weight change per step).

**Result.** Each number below is the compute of the one network divided by the compute of the four separate networks, as a median over ten runs with the range in brackets. All four tasks were answered correctly on every question in every run.

| Comparison | Ratio, one network over four separate networks |
|---|---|
| Agent, ten runs | 0.71 (0.59 to 0.90) |
| Agent, ten other runs | 0.74 (0.66 to 0.95) |
| Coordinator, ten runs from random starts the agent did not use | 0.73 (0.47 to 0.90) |
| Coordinator, each side at its own best learning rate | 0.85, below 1 on 7 of 10 runs |
| The same, with lessons given only to tasks that have slipped | 0.78, below 1 on 8 of 10 runs |

The agent had used one learning rate, 0.03, for both sides. The coordinator found that the separate networks are cheaper at 0.1 (2.61 thousand million operations, against 3.48 at 0.03) and the one network is cheapest at 0.05 (2.23 thousand million). That is why the ratio fell from 0.71 to 0.85. The one network stores 2,168 weights against 8,739 for the four separate networks (0.25 times).

The agent also ran controls, each on ten runs:

- **Order.** Teaching in the reversed order (bracket task 4 first) cost 1.42 times the separate networks (range 1.13 to 1.87). Teaching all four together from the start cost 2.32 times.
- **Size is not the reason.** Four fresh networks of the shared network's size cost 3.31 thousand million operations, the same as the cheapest separate networks (3.11).
- **Room is needed.** A shared network of 24 hidden neurons cost 4.3 times the separate networks.
- **It is reuse of real earlier tasks.** After bracket tasks 1 to 3 learned together with their real answers, bracket task 4 took 263 steps. After the same tasks learned with shuffled answers it took 1,013 steps, slower than a fresh network (500 steps).
- **Lessons are 42% of the one network's bill.** Giving lessons only when a test shows that an old task has slipped (is no longer answered correctly) lowered the ratio from 0.71 to 0.58 (0.47 to 0.84).

**So what.** For the first time, learning four tasks one after another on one network cost less than learning each alone, with nothing forgotten, and this supports conviction 1 on nested tasks. Leaving weights open let an earlier task shorten the training of a later one, which round five's locking of old neurons had not done. The margin was smaller than first reported, and it was corrected twice later: the comparison changes when the separate networks may use product neurons ([finding M4](#m4)) and when they are grown from small with a warm-up ([finding N4](#n4)). Whether the saving reaches tasks that are not nested was the next question ([finding L4](#l4) and [finding L6](#l6)).

**Records.** `ms001-milestone-bill-b1-b4`, `ms002-milestone-controls`, `ms003-cheaper-lessons`, `ms004-warm-start-versus-reuse`; scripts `growing_networks/work/milestone/ms_final.py`, `ms_extra.py`, `ms_verify.py`; handoff `swarm/agents/milestone/handoff.md`. The coordinator's audit of the learning rate has no script of its own that I could find.

<a id="k4"></a>
### Finding K4. When neurons can be exactly silent, each task fires about 8% of a shared network's hidden neurons and watching which neurons fire identifies a task's neurons, but compute stays above separate networks and the neurons a task uses do not group by skill.

| | |
|---|---|
| **When** | 13 December 2026: the experiments ended about 03:15 UTC, before the machine restarted at 03:27, and the agent's report was written at about 14:40 UTC; round six |
| **Outcome** | Mixed: the sparse firing was reached, and the cost part of conviction 1 was not yet |
| **How sure** | Solid for the firing shares (they repeated to within 0.03 across 22 runs) and for the watching scores; Fair for the cost ratios, which are on tiny six-input tasks where separate networks are at their cheapest; Thin for anything about skills, where the gap is 0.02 to 0.07. |

**Where the research stood.** After [finding K1](#k1), the open question was whether the shared network's compute could fall further if each task used only a small part of it. The project owner had asked whether too much of the network fires on each question and whether sparse firing should be rewarded. In round five, watching which hidden neurons fire had failed as a way to find a task's neurons, because tanh neurons are never silent ([finding J2](#j2)).

**Hypothesis.** If neurons can be exactly silent, then each task will fire few of them, watching which fire will find the neurons a task depends on, and compute per question could fall below that of separate networks. The first two parts rested on [finding J2](#j2), which blamed the failure of watching on neurons that are never silent.

**Experiment.** One shared network with one shared answer neuron was given 32 tasks on six true-or-false inputs. The task was named to the network by a one-hot instruction (a list of numbers with a 1 for the task being asked). The tasks were either three skills of logic and arithmetic that read different inputs (logic on the first three inputs, logic on the last three, arithmetic on all) or 32 random tables of answers. Five kinds of hidden neuron were compared, on ten runs each: tanh; ReLU (a neuron whose output is zero when its sum is below zero, so it can be silent); ReLU with a small penalty on activity; a hard gate per task (a switch, exactly 0 or 1, that multiplies the neuron's output, set per task) on tanh neurons; and ReLU with the gate and the penalty together. A neuron "fires" when its output is not zero. The comparison was separate networks of the smallest hidden size that learns each task. Three experiments were run: the ways to be silent; whether watching works (ten runs, on the last kind of neuron); and teaching the 32 tasks one after another (ten runs, 48 hidden neurons). After the restart a second agent repeated one headline of each experiment, and the coordinator repeated two on other seeds.

**Result.** All 32 tasks were learned on 10 of 10 runs for every kind of neuron on the three-skill set.

| Kind of hidden neuron | Share of hidden neurons firing on a question, three-skill set | Hidden neurons used |
|---|---|---|
| tanh | 99% | 16 |
| ReLU | 48% | 16 |
| ReLU with the activity penalty | 10% | 32 |
| Hard gate per task, on tanh neurons | 90% | 16 |
| ReLU, gate and activity penalty together | 8% (5% on random tables) | 24 (64 on random tables) |

On random tables ReLU with the penalty alone learned all 32 tasks in only 7 of 10 runs. The coordinator's rerun of the last row on three other seeds gave 6.4%, 6.8% and 9.7%, with all 32 tasks learned. The second agent's two repeat runs gave 6.9% and 4.6%, but all tasks were learned in only 1 of 2 runs on random tables.

- **Watching works now.** Each neuron was ranked for each task by whether it fires, and the ranking was scored against switching the neuron off (it "matters" if switching it off makes 8 or more questions wrong). The score is the chance that a neuron that matters is ranked above one that does not: 0.5 is a coin toss and 1.0 is perfect. Watching scored 0.97, a stored vector at every neuron 0.88, and a recomputed gradient probe 0.87. On tanh networks watching had scored 0.51 to 0.60. The coordinator's rerun on five other seeds gave 0.97, 0.87 and 0.87.
- **Compute per question is above separate networks.** Counting only neurons that fire, one shared network cost 1.76 times the separate networks on the three-skill set and 1.12 times on random tables. Counting also the sum that a ReLU neuron must compute to find that it is silent, the figures are 5.9 and 4.8 times. Training compute was about 32 times that of separate networks (7.7 times if the search for each separate network's size is counted), because each of these tasks needs less than one hidden neuron alone.
- **Neurons do not group by skill.** Two tasks of one skill shared 27% of their neurons, and two tasks of different skills shared 20%. Taught one after another, a new logic task landed mostly inside the region of earlier logic tasks (85% of its firing neurons), but a new skill took almost none of the unused neurons (0.8% of those it used, against 76% expected by chance), so it reused neurons already in use.

**So what.** A cost on activity, not a reward for sparseness, is what makes firing sparse: ReLU alone gave 48% and the gate alone 90%. Once neurons can be silent, watching which fire is better than any stored or recomputed vector, which is the third result against storing a vector at every neuron after [finding C9](#c9) and [finding J2](#j2). Sparse firing alone does not reach the milestone, because a silent ReLU neuron still costs the sum that found it silent. Only a gate decided before the sum is computed makes a silent neuron free, which is what [finding L5](#l5) tried. The next step suggested was to give the separate networks harder tasks of 12 or more inputs, so that the shared network has something to save.

**Records.** `sp001-ways-to-be-silent`, `sp002-does-watching-work-now`, `sp003-teach-in-sequence`; scripts `growing_networks/work/sparse/sp001_arms.py`, `sp002_watching.py`, library `splib.py`; handoff `swarm/agents/sparse/handoff.md`.

<a id="l4"></a>
### Finding L4. One network taught all 16 tasks of the task ladder in turn used about 0.85 times the compute of 16 carefully tuned separate networks, with every task learned, a margin that was later corrected in findings M4 and N4.

| | |
|---|---|
| **When** | 13 December 2026, about 17:33 UTC; round seven |
| **Outcome** | Supports conviction 1, narrowly, against separate networks of fixed size |
| **How sure** | Fair: 33 of 40 runs were below 1 against a carefully tuned separate side, but the margin of about 15% is small, and the shared side was tuned on only three random starts. Later corrected by [finding M4](#m4) and [finding N4](#n4). |

**Where the research stood.** [Finding K1](#k1) had reached the milestone on the four bracket tasks only. The task ladder is 16 tasks, easiest first: copy, not, and, or, same, different, a three-term expression, equal, less, one more, add, a calculator task, and the four bracket tasks. Its other twelve tasks are tiny, so the question was whether the bracket result carried over to the whole ladder. The coordinator had put the ladder near 1.03 with a larger network ([finding K3](#k3)).

**Hypothesis.** The ladder's compute is almost all in bracket tasks 2 to 4 ([finding J7](#j7)), so the bracket saving of [finding K1](#k1) should carry over to all 16 tasks, giving a ratio below 1.

**Experiment.** One network was taught the 16 tasks in easy-to-hard order with weights left open, and a task already learned was not trained again. An earlier task received a lesson (practice while the new task is learned) only when a test showed that it had slipped, meaning it was no longer answered correctly. The other side was 16 separate networks, one per task. Compute counted every multiplication and addition, in training, lessons, tests and failed attempts, on one count for both sides. The separate side was made as cheap as it honestly could be: for each task alone the agent tried one and two hidden layers, sizes from 2 to 128 hidden neurons and learning rates from 0.01 to 0.3, and took the cheapest setting that learned the task on 3 tuning runs and 20 further runs. That tuning cut the separate bill to 0.73 of an untuned recipe. The best sizes and rates lay inside the ranges tried (the coordinator checked). The shared side was tuned over 6 sizes and 4 rates on three runs and came out as one hidden layer of 64 neurons with one group of answer neurons shared by the four bracket tasks.

**Result.** Each ratio is the compute of the one network divided by the compute of the 16 separate networks. Every task was answered correctly on every question in all forty runs.

| Runs | Median ratio | Runs below 1 |
|---|---|---|
| Agent, ten runs not used for tuning | 0.79 | 8 of 10 |
| Agent, ten more runs | 0.90 | 9 of 10 |
| Coordinator, twenty runs from random starts the agent did not use | 0.86 (range 0.58 to 1.21) | 16 of 20 |
| All forty runs | about 0.85 | 33 of 40 |

The one network stores 5,086 weights against 14,372 for the 16 separate networks (0.35 times). Each variant below was tuned again before it was measured.

| Variant of the shared network | Median ratio |
|---|---|
| The headline network above | 0.79 |
| Lessons on the two worst earlier tasks at every step, slipped or not | 0.80 |
| The four bracket tasks each with their own answer neurons | 0.94 |
| Two hidden layers | 1.66 |
| Tasks taught in a random order | 2.24 |
| Half the hidden neurons (32) | 3.83 |

- **What pays.** Easy-to-hard order, a network with room to spare, and one group of answer neurons shared by the bracket tasks. Lessons only on slipped tasks did not matter here (0.79 against 0.80), unlike in [finding K1](#k1).
- **Where the one network pulls ahead.** After bracket task 3, and it stays ahead. Bracket tasks 2 to 4 are 98% of the bill on both sides. The shared bill is 58% on the new task, 37% on lessons and 5% on tests.
- **Product neurons did not help.** A product neuron multiplies two sums of its inputs where an ordinary neuron only adds. With half the hidden neurons as product neurons the one network cost 1.5 times more, and a network of product neurons alone did not learn the calculator task or bracket tasks 2 to 4 in one layer.

**So what.** The milestone was reached on all 16 tasks: learning one task after another on one network cost less than learning each alone, with nothing forgotten and about a third of the memory. The ratio on this ladder has moved from 5.7 (round three, [finding B4](#b4)) to 2.2 (round five, [finding J7](#j7)), 1.03 (round six, [finding K3](#k3)) and 0.85. What moved it was leaving weights open, teaching in order, giving the network room, not retraining what is known, and sharing answer neurons. The saving comes almost wholly from the nested bracket tasks, and whether it holds for tasks that are not nested was the next question ([finding L6](#l6)). **Correction:** [finding M4](#m4) found that the like-for-like ratio is better (0.62 to 0.68) but that separate networks allowed product neurons come out about even, and [finding N4](#n4) found that separate networks grown from small with a warm-up are cheaper than the shared network.

**Records.** `l16-001-separate-bill-tuned`, `l16-002-ladder-ratio`, `l16-003-which-part-matters`, `l16-004-product-neurons`; scripts under `growing_networks/work/ladder16/` (`final.py`, `sweep_sep.py`, `sweep_shared.py`, `verify.py`); handoff `swarm/agents/ladder16/handoff.md`.

<a id="l5"></a>
### Finding L5. A task can switch off 96% of a shared network before anything is computed and tasks then group by skill, but each task keeps as many neurons as it would need alone, so compute per question stays at 1.2 times that of separate networks.

| | |
|---|---|
| **When** | 13 December 2026, about 17:39 UTC; round seven |
| **Outcome** | Mixed: not yet (conviction 1) for compute per question, supports the hypothesis for gating and for grouping by skill |
| **How sure** | Solid that gates close to about 4% with every task right (13 runs). Fair that compute per question stays above separate networks (12 runs, none below 1). The training figure that counts the separate side's size search (0.60) depends on how wide that search was, and the best shared size, 256 hidden neurons, was the largest tried. |

**Where the research stood.** [Finding K4](#k4) showed that sparse firing is easy to get, but a silent ReLU neuron still costs the sum that found it silent, so compute per question did not fall. [Finding L4](#l4) had reached the milestone on the whole ladder, but every hidden neuron still computed on every question. In [finding K4](#k4) the tasks were so small that separate networks cost almost nothing, so this round used larger tasks.

**Hypothesis.** A hard gate decided before a neuron's sum is computed makes a closed neuron cost nothing, so compute per question could fall below that of separate networks ([finding K4](#k4)), and tasks that need different features should use different neurons.

**Experiment.** The agent built 24 harder tasks on eight input bits, read as two four-bit numbers. There were three skills of eight tasks each: whether a product of the two numbers, taken modulo a number, is at least a threshold; the same for the sum; and whether an odd number of six or seven chosen bits is on. Alone, each task needs a median of 7 hidden neurons, so separate networks are no longer almost free. The shared network had one hidden layer of up to 256 tanh neurons. Each task had its own bias on each neuron, its own outgoing weight and a hard 0-or-1 gate per neuron, and a neuron whose gate is closed for the task is never computed. The gates were closed by prune-and-retrain: close the 20% least useful open gates of every task, retrain for up to 1,500 steps, reopen the gates of any task that has become wrong, and repeat. Compute counted multiplications on one count for both sides. The final test used ten runs from random starts not used for tuning. The agent also tried a gate computed from a description of the task, and teaching the tasks one after another.

**Result.** All 24 tasks were learned on every run, on both sides.

| Measure | One shared network of 256 hidden neurons against 24 separate networks |
|---|---|
| Share of the shared network that a task leaves open | about 4% (a median of 9.2 neurons) |
| Multiplications per question, shared over separate | 1.23 (range 1.10 to 1.35), below 1 on 0 of 10 runs |
| The same, the coordinator's two reruns on other seeds | 1.09 and 1.17 |
| Training compute, final runs only | 7.2 times |
| Training compute, if the search for each separate network's size is counted | 0.60 times |
| Open neurons shared by two tasks of one skill, and of different skills | 3.9%, and 0.6% |

- **Why it stops just above 1.** After pruning, each task keeps about as many neurons (9.2) as its own separate network has (7.5), and each costs the same. The 24 tasks use 145 of the 256 neurons, about 1.4 tasks per neuron. Tasks are not sharing neurons, they are each renting their own.
- **Neurons now group by skill**, with no extra pressure: tasks of one skill overlap six times more than tasks of different skills, where [finding K4](#k4) had 27% against 20%. The overlap is still small in absolute terms.
- **A gate computed from a description of the task** kept the trained tasks right but did not answer tasks held back from training (a held-back task is kept out of training and used only for testing): 0 of 6 were fully right, with accuracy 0.62 to 0.67, below copying the nearest trained task (0.71 to 0.75).
- **Closed gates alone do not protect old tasks.** Teaching eight new tasks with no lessons kept 0 of 16 old tasks. When the weights leading into the neurons that old tasks use were also frozen (locked so that they cannot change), 16 of 16 old tasks were kept and all 8 new tasks were still learned.

**So what.** The project owner asked whether too much of the network would fire, and whether sparse firing should be rewarded. Firing can be made as sparse as wanted and it then costs nothing extra, but sparse is not the same as shared: a wide network with closed gates behaves like separate networks stored in one place. To use fewer multiplications than separate networks, one neuron's sum has to serve several tasks, as happened on the nested bracket tasks ([finding L4](#l4)) and did not happen here. The milestone therefore depends on tasks having parts in common and on the learner finding them, which [finding L6](#l6) tested next. Freezing the incoming weights of neurons that old tasks use is a protection that needs no lessons, and it reappears in [finding M6](#m6).

**Records.** `r001-separate-larger-tasks`, `r002-gates-that-close`, `r003-milestone-ratio`, `r004-gate-from-instruction`, `r005-sequence-with-gates`; scripts `growing_networks/work/router/r001_separate.py` to `r005_sequence.py`; handoff `swarm/agents/router/handoff.md`. The text of the old finding gives 12 runs for the per-question check, the handoff gives 10 plus the coordinator's 2.

<a id="l6"></a>
### Finding L6. One network taught tasks in turn was cheaper than separate networks only when each task contained the one before it; for tasks sharing inputs, an operation or nothing, it cost 2 to 49 times as much, and the cost rose as tasks were added.

| | |
|---|---|
| **When** | 13 December 2026, about 17:46 UTC; round seven |
| **Outcome** | Not yet (conviction 1): the milestone holds for nested tasks and for no other kind of relatedness tried |
| **How sure** | Solid for the direction (10 of 10 runs in each family, and the coordinator's rerun). The size of the large ratios depends on this learner and on size searches with few runs. Product neurons, gates and freezing were not tried here. |

**Where the research stood.** The milestone had been reached on four nested bracket tasks ([finding K1](#k1)) and on the whole ladder ([finding L4](#l4)), where almost all the saving comes from nested bracket tasks. Conviction 1 says that tasks sharing neurons should be cheaper on one network, with no mention of nesting, so the question was how much relatedness is needed.

**Hypothesis.** The saving should shrink as tasks share less, from nested tasks down to tasks that share only their inputs, and should still be below 1 when tasks share inputs and answer neurons. We could not cite a finding that predicted where it would stop, so this was a measurement of a dial of relatedness.

**Experiment.** The agent built families of tasks that share different amounts and measured the ratio for each: the compute of one network taught the tasks in turn, divided by the compute of one network per task, for the same random start. The one-network learner was that of [finding K1](#k1): weights left open, lessons on the two most recent earlier tasks for the first ten steps and afterwards only on earlier tasks that had slipped, up to 4,000 steps per task. Both sides were tuned on four runs (seeds 100 to 103) and measured on ten others. A separate network was given only the input columns of its own task, so that the comparison was not unfair to it. The shared network was given all the columns and a one-hot selector for the task. Every task was learned on every run on the shared side.

**Result.** Each cell is the median ratio over ten runs. A cell is empty where the family was not run at that number of tasks.

| Family | What the tasks share | Ratio at 2 tasks | Ratio at 4 tasks | Ratio at 8 tasks | Ratio at 16 tasks |
|---|---|---|---|---|---|
| Nested bracket tasks | Each contains the one before | 0.64 | 0.83 | | |
| Different operations on the same two numbers | The inputs and the answer neurons | 2.3 | 4.7 | 13 | 49 |
| Random tables of answers on the same two numbers | Only the format | 2.0 | 8.7 | 26 | |
| Different skills (number relations, logic, brackets) | Nothing by design | | 8.8 | 25 | |
| The same sum on different pairs of inputs | The operation, not any input | | about 25 | | |

For the last row the ratio fell to 4.7 when the separate networks were also given all the input columns, so most of the 25 comes from the shared network's wide input. The coordinator's rerun on ten other random starts gave 0.79 for nested tasks (below 1 on 10 of 10 runs) and 4.60 for different operations (below 1 on 0 of 10). The agent's check on five more gave 0.63 and 4.4.

- **Order matters for nested tasks.** Taught hardest first, they cost 1.28 (2 tasks) and 1.63 (4 tasks).
- **A later task of a skill is not cheaper than the first.** Once other skills had come in between, a second task of a skill cost more, not less (5.6, 71 and 187 times its cost alone for the first, second and third task of one skill), because each stage also pays for tests and lessons on every earlier task.
- **No cheap test predicted the cost.** How far a new task's loss fell in its first 20 steps did not predict the ratio (rank correlation -0.2, where 0 means no relation).
- **What the neurons show.** In the nested family each task relies on 6.5% of the hidden neurons (a task relies on a neuron if switching it off alone costs 0.05 or more of its fully right questions), and tasks overlap far more than chance (0.36 against 0.02). With different operations each task relies on 86% of the neurons, and everything is entangled with everything.

**So what.** The savings of [finding K1](#k1) and [finding L4](#l4) are real and rest on nesting: the answer to each task is built on the answer to the one before. Where tasks only share inputs, an operation or nothing, the shared network pays for a larger size, for lessons on old tasks and for tests on every old task, and that bill grows faster than the number of tasks. This is against conviction 1 only for this learner. Set beside [finding L5](#l5) (gated neurons cost about the same as separate networks whatever the tasks, and freezing the neurons old tasks use kept them with no lessons), the next step is a learner that reuses neurons where a new task builds on old ones and takes fresh, protected neurons where it does not. [Finding M6](#m6) and [finding M7](#m7) took that step.

**Records.** `ur001-relatedness-dial-four-tasks`, `ur002-more-tasks` (inconclusive: the 8-task runs for two families were not made), `ur003-mixed-curriculum`, `ur004-cheap-predictor`, `ur005-which-neurons`; scripts under `growing_networks/work/unrelated/` (`run_fam.py`, `ur_verify.py`); handoff `swarm/agents/unrelated/handoff.md`. Nested tasks at 8 and 16 could not be run, because the nested family has four members.

<a id="m4"></a>
### Finding M4. Correction to the milestone on the whole ladder: against separate networks made of the same kind of neuron, one network costs about 0.65 times as much, but when the separate networks may use product neurons the two are about even (0.95 to 1.01), and this was itself corrected in finding N4.

| | |
|---|---|
| **When** | 13 December 2026, about 19:36 UTC; round eight |
| **Outcome** | Mixed: a correction to [finding L4](#l4). |
| **How sure** | Fair for both rows: fifty runs on five sets of random starts. Single runs range from 0.41 to 1.5, and the product-neuron network was tuned on a thin grid. |

**Where the research stood.** [Finding L4](#l4) reported 0.85 for the whole ladder, against separate networks made of ordinary (adding) neurons. [Finding L2](#l2) had shown that two layers of product neurons learn the large bracket tasks with half the neurons, so the question was whether giving the shared network product neurons would push the ladder clearly below separate networks.

**Hypothesis.** If both sides may use product neurons in two layers and both are tuned, the shared network on the whole ladder will cost less than 0.8 times the separate networks, and be below 1 on at least 9 of 10 runs. This rested on [finding L2](#l2), and it was registered before the runs.

**Experiment.** A product neuron multiplies two weighted sums of its inputs where an ordinary neuron only adds. The agent let both sides use adding or product neurons in one or two layers, and tuned both sides (three tuning runs, then a check on twenty validation runs for the separate settings). Only the three large bracket tasks of the separate networks were retuned with product neurons, since the other 13 tasks are under 1% of the bill. The shared network was taught the 16 tasks in easy-to-hard order, with weights left open and lessons only on slipped tasks. Results were measured on three sets of ten runs not used for tuning (30 runs), and the coordinator reran the comparison on twenty other runs.

**Result.** Each ratio is the compute of one network divided by the compute of 16 separate networks. Every task was learned on every run.

| Shared network | Separate networks | Agent, 30 runs | Coordinator, 20 other runs |
|---|---|---|---|
| One layer of 80 adding neurons, tuned more widely than in round seven | Adding neurons only (round seven's tuned bill) | 0.68, below 1 on 30 of 30 | 0.62, below 1 on 20 of 20 |
| The same | Product neurons and two layers allowed | 0.95, below 1 on 22 of 30 | 1.01, below 1 on 10 of 20 |
| Two layers of adding neurons | Product neurons and two layers allowed | 2.3 | not rerun |
| Two layers with product neurons in various arrangements | Product neurons and two layers allowed | 2.8 to 4.7 | not rerun |

The registered prediction failed for the product-neuron shared network by a factor of about 4.7 (3.81 against below 0.8).

- **Product neurons cut the separate bill** to 0.85 of its adding-only figure (0.65 on the coordinator's runs), because bracket tasks 2 to 4 alone are much cheaper with them ([finding L2](#l2)).
- **Product neurons did not help the shared network.** The shared network must be larger to hold 16 tasks, and the second layer then costs more than it saves. Lessons are 35% to 42% of compute in every variant, so they are not the cause.
- **Better tuning of the shared side** (80 neurons, a learning rate of 0.07, lessons on up to three slipped tasks) lowered its bill, which is why the like-for-like ratio is 0.62 to 0.68 and not round seven's 0.85. With round seven's settings the same runs gave 0.78.
- **Where the saving comes from.** Bracket task 3 costs 0.40 times its cost alone when taught in sequence, bracket task 2 costs 0.85 times and bracket task 4 costs 1.07 times. Nearly every neuron that bracket task 2 needs is also needed by tasks 3 and 4.
- **Answering afterwards costs more on the one network:** 1.2 to 1.9 times the multiplications per bracket question and 7 to 9 times per question of a small task. The saving is in training.

**So what.** [Finding L4](#l4) stands in its own terms and is stronger than reported: with the same kind of neuron on both sides, teaching 16 tasks in sequence takes about two thirds of the compute. But a better kind of neuron for the separate networks removes the gap. The careful claim is therefore that sharing saves about a third of the training compute for a given kind of neuron on these nested tasks, and has not yet beaten the best separate networks that can be built. [Finding N4](#n4) corrected the milestone a second time. The open step named here was a shared network that can use product neurons without paying for a large second layer.

**Records.** `dl-001-separate-bill-products`, `dl-002-ladder-with-products`, `dl-003-tuned-adding-only-ladder`, `dl-004-why-products-lose-shared`; scripts under `growing_networks/work/deepladder/` (`final.py`, `report_all.py`); handoff `swarm/agents/deepladder/handoff.md`.

<a id="m6"></a>
### Finding M6. Three ways of putting a new task on one network each win on one kind of task and no simple rule picks the right one; fresh, protected neurons keep unrelated tasks at about the cost of separate networks, however many tasks are added.

| | |
|---|---|
| **When** | 13 December 2026, about 19:39 UTC; round eight |
| **Outcome** | Mixed |
| **How sure** | Solid for the direction in each cell. The size of the fresh-and-protected saving is not to be trusted (see below), and the separate networks' size search stopped at 64 neurons, where the largest tasks sit. |

**Where the research stood.** [Finding L6](#l6) found that with weights left open the cost of unrelated tasks grows without bound, and [finding L5](#l5) found that freezing the incoming weights of the neurons old tasks use keeps old tasks right with no lessons. Conviction 1 needed a learner that reuses where tasks are related and does not blow up where they are not.

**Hypothesis.** A learner that gives each new task fresh neurons and locks old ones would hold the cost level on unrelated tasks ([finding L5](#l5)), a learner that lets the new task read the answers of old tasks would be much cheaper on tasks that build on each other ([finding L6](#l6)), and a short trial could choose between them.

**Experiment.** The agent built one learner that can treat a new task in three ways and measured each on the task families of [finding L6](#l6), plus a new chain of eight nested tasks in which each answer is computed from the one before. Every ratio is compute over separate networks of one hidden layer tuned per task, medians over ten runs, with every task learned on every run unless said.

| Way of adding a new task | What it does |
|---|---|
| Share everything | Weights are left open, with lessons on old tasks, as in rounds six and seven |
| Fresh and protected | The task gets new neurons, and the neurons of old tasks are frozen (their incoming weights locked) and not read |
| Read old answers | The task reads the frozen answer neurons of old tasks, and gets new neurons only if that is not enough |

The learner grows a block of 16 neurons by half again whenever the loss stalls, and gives every task a short warm-up on 32 questions. For the choice, a short trial of each way ran for 10 steps and the way with the best fall in loss for its work continued.

**Result.**

| Family | Share everything | Fresh and protected | Read old answers |
|---|---|---|---|
| Different operations on the same numbers, 8 tasks | 18 | 0.67 | 1.17 to 3.1 |
| The same, 16 tasks | 69 | 0.73 | not run |
| Mixed (bracket tasks among number and logic tasks), 8 tasks | 54 | 0.75 | 1.45 |
| Chain of eight nested tasks | failed on 5 of 5 runs | 1.91 | 0.18 |
| Nested bracket tasks 1 to 4 | 1.36, or 0.83 against round seven's dearer separate networks | 0.67 | 2.7 |

The coordinator's rerun on five other random starts gave 0.18 for reading old answers on the chain and 2.08 for fresh and protected, 0.69 for fresh and protected on 8 different operations, 1.44 to 3.08 for reading old answers, and 19 for sharing everything.

- **Fresh and protected is flat as tasks are added:** 0.61, 0.68, 0.67 and 0.73 at 2, 4, 8 and 16 different operations. It needs no lessons.
- **Read the 0.6 to 0.8 with care.** By construction, this learner is separate networks kept in one place, so it should cost about 1. About a third of its saving comes from the warm-up that the separate networks were not given (fresh networks with the warm-up cost 0.6 to 0.7 of the same without it). The fair reading is "about even", not "cheaper".
- **Reading old answers is very cheap where each task builds on the last** (0.18 on the chain, and 10 of 10 runs below 1) and costly where it does not. After training, it stores 0.25 times the numbers of separate networks on the chain, but answering one question costs about 1.03 times.
- **No rule chose well.** A short trial of each way reused old answers almost never on nested bracket tasks or on different operations. A later version that always tried the cheap way reused on the chain and about as readily on different operations, so it was not choosing by relatedness. The trial's cost also rose with the number of tasks, because each trial runs every old network.
- **Freezing beat lessons** in this learner on every family: lessons with open weights cost 2.4 to 56 times on different operations, failed on 10 of 10 runs on four nested bracket tasks and failed on 5 of 5 runs on the chain.

**So what.** The two halves of the wanted learner now exist. For tasks with nothing in common, protected fresh neurons hold the cost level with separate networks however many tasks are added, which removes the blow-up of [finding L6](#l6). For tasks that build on earlier ones, reading old answers is far cheaper. What is missing is the choice between them, and a short trial is not a good enough signal. The hard gate of [finding M5](#m5), which learned by itself which inputs to ignore, was the candidate tried next ([finding N2](#n2)). On freezing against open weights, which the project owner wants settled by evidence: for unrelated tasks freezing wins clearly (this finding and [finding M7](#m7)), and on the nested bracket tasks open weights win ([finding K1](#k1) and [finding M4](#m4)).

**Records.** `d001-two-extremes-one-code-base`, `d002-hybrid-ratio-as-tasks-added`, `d003-what-did-it-choose`, `d004-cost-per-question-and-memory`, `d005-freezing-against-lessons`, `d006-choose-cheap-read-of-old-answers`; scripts under `growing_networks/work/decide/` (`run_main.py`, `agg.py`); handoff `swarm/agents/decide/handoff.md`. The old finding gave 0.83 for share everything on nested tasks beside figures counted against the cheaper separate networks; the handoff shows 0.83 is against round seven's networks and 1.36 against the ones used here.

<a id="m7"></a>
### Finding M7. With weights left open, the cost of keeping old tasks right grew faster than the number of tasks because old tasks slipped again and again; the best recipe cut the bill four times and it still rises.

| | |
|---|---|
| **When** | 13 December 2026, about 19:40 UTC; round eight |
| **Outcome** | Not yet (conviction 1) for unrelated tasks on open weights |
| **How sure** | Solid for the direction and the rough sizes on this family: the order of the three recipes held on all 15 random starts tried. The sizes were tuned for the first recipe only, and only one family of tasks was used. |

**Where the research stood.** [Finding L6](#l6) showed that 16 different operations on the same two numbers cost 49 times separate networks on one network with weights left open, and [finding M6](#m6) showed that freezing avoids this. The project owner wanted to know whether the growth was a fault of the recipe that could be repaired or a property of open weights.

**Hypothesis.** The cost grows because lessons and tests on old tasks are expensive, so cheaper or rarer lessons and tests, or less damage to old tasks, should flatten it. This followed [finding E1](#e1) (going back only to a task that has slipped matches practising everything at a fifth of the work) and [finding E2](#e2) (testing is not free).

**Experiment.** The agent took apart the bill for teaching 16 different operations on the same two numbers to one network with weights left open, and tried to make it flat. A slip is a test that finds that an old task, right at the last test, is no longer right. The parts of the bill were the new task, the lessons on old tasks and the tests. Recipes tried were rarer or sampled tests, lessons only on the questions an old task gets wrong, a larger network, ReLU neurons, a smaller step for weights that old tasks rely on, a penalty on moving them, and a fixed pool of questions drawn from all old tasks and added to every step. Ten runs for each arm, ratios against separately tuned separate networks, all tasks learned on every run unless said.

**Result.**

- **The cause is slipping.** In the fourth stage old tasks slipped about 8 times, and in the sixteenth about 100 times. The sixteenth task needed a median of 510 steps against 90 alone, 5.9 times as many, so the new task is not harder and the repair work grows.
- **The bill at 16 tasks** was 57 times separate networks: 57% lessons on old tasks, 30% the new task and 13% tests. From 4 to 16 tasks the separate bill grew 2.8 times, lessons 40 times and tests 98 times.
- **What failed:** rarer or sampled tests (2.46 to 2.57 times the baseline's bill, or tasks not learned), lessons only on the questions an old task gets wrong (2.85 times, no task set learned), a network of twice the neurons (1.47 times), ReLU neurons (1.37 times), and a penalty on moving weights that old tasks rely on (no run learned all tasks). More lessons helped: on up to four old tasks, 0.85 of the baseline.
- **What worked** was training the new task at every step together with a fixed pool of 256 questions drawn from old tasks, rotating the tests over a few old tasks, charging each task only for the answer neurons it uses (alone, 0.66 of the baseline), and starting the network small and growing it.

| Number of tasks | Lessons on the two weakest old tasks | With a pool of old questions | With the pool, and the network grown from 8 neurons |
|---|---|---|---|
| 4 | 4.2 | 2.9 | 2.1 |
| 8 | 15.3 | 8.5 | 6.5 |
| 16 | 57.6 | 18.7 | 13.4 |

Each cell is the compute of one network over the compute of separate networks. The coordinator's rerun at 16 tasks on five other random starts gave 59, 17 and 13. Each doubling of the number of tasks multiplied the best recipe's ratio by 3.1 and then by 2.1, against 3.6 and 3.8 for the first recipe: rising slowly, not flat.

- **It does not carry over.** On the whole task ladder, the pooled recipe cost 1.20 where the first recipe cost 0.73; on four different skills 9.97 against 6.16. It helps where old tasks conflict and wastes lessons where they do not.

**So what.** Open weights are not a way to hold many unrelated tasks in one small network: each new task disturbs the old ones, and the more there are, the more there is to disturb. Mixing old questions into every step is the best recipe found, and it is still 13 times separate networks at 16 tasks and rising. Together with [finding M6](#m6) this gives the working answer to the project owner's question about freezing: open weights where a new task builds on old ones, protection where it does not. The next test was whether a learner can make that choice itself ([finding N2](#n2)).

**Records.** `sc001-bill-taken-apart`, `sc002-cheaper-tests-and-lessons`, `sc003-less-damage`, `sc004-wider-replay`, `sc005-best-recipe-curve`, `sc006-does-it-carry-over`, `sc007-grow-the-network`; scripts under `growing_networks/work/scaling/` (`verify.py`, `curve.py`); handoff `swarm/agents/scaling/handoff.md`.

<a id="n2"></a>
### Finding N2. Letting a new task read old neurons through switches that cost something to leave on did not make the choice between reusing old neurons and using fresh ones, because no single cost worked for both nested and unrelated tasks.

| | |
|---|---|
| **When** | 13 December 2026, about 20:51 UTC; round nine |
| **Outcome** | Against the hypothesis that a cost on switches makes the choice; the choice that conviction 1 needs is still missing |
| **How sure** | Solid for the direction: ten runs per cell, and the worst family was above 1 in every one of 30 run-and-cost cells. Fair that no design works, since only three tuning runs and a few families were used. |

**Where the research stood.** [Finding M6](#m6) found that a new task can read what old neurons compute, which is very cheap when the new task builds on old ones (0.18 times a separate network on a chain of nested tasks), or can ignore them and use fresh neurons, which costs about the same as a separate network whatever the task, and that no rule picked between them. In round eight a hard gate (a switch that is exactly on or off) with a small cost for each gate left on learned by itself which inputs to ignore ([finding M5](#m5)).

**Hypothesis.** The same trick should make the reuse-or-not choice: give a new task a hard gate on every old neuron, charge a cost for each gate left on, and the gates should stay open only where old neurons help. This rested on [finding M5](#m5).

**Experiment.** Each new task was given 16 fresh neurons and could read the frozen neurons of old tasks, each through one hard gate. Every gate left on added a cost to the loss. The gates were decided in a short warm-up of 25 steps on 32 questions, and a closed gate was then never computed. Ratios are compute against separate networks of one hidden layer tuned per task, medians over ten runs. The costs per open gate were 0.002 (small), 0.008 and 0.03 (large). The families were a chain of eight nested tasks, eight different operations on the same numbers, four nested bracket tasks and a mix. A later version also put a price on the new task's own fresh neurons (0.1 each, with 0.02 per old gate).

**Result.**

| Cost for each gate left on | Chain of eight nested tasks | Eight different operations on the same numbers |
|---|---|---|
| Small (0.002) | 0.69 | 1.95 |
| Large (0.03) | 2.14 | 1.00 |
| The best fixed way for that family, for comparison | 0.18 (always read old answers) | 0.67 (always fresh neurons) |

The coordinator's rerun from five other random starts gave the same picture: 1.7 to 2.0 on different operations at the small cost and 0.95 to 1.03 at the large one.

- **No setting was below 1 on every family.** With a small cost the gates stay open on unrelated tasks and waste compute. With a large cost they close on the chain, where they were needed. The gated reader, picked with hindsight for each family, was 3.95 times the best fixed way on the chain and 1.56 times on different operations.
- **The gates lean the right way, but not enough.** At the small cost, 0.36 of the old answer neurons stayed open on the chain against 0.21 on unrelated tasks.
- **Why one cost cannot work.** On 32 questions the 16 fresh neurons memorise them, so closing any one old gate costs only 0.003 to 0.03 in loss. The chain's saving is in compute (fewer fresh neurons to grow), which a cost in loss cannot see, and screening the gates costs as much as learning a cheap task.
- **Pricing the fresh neurons as well** took the chain to 0.35 on all ten runs, without anybody saying which tasks are nested (the coordinator's rerun: 0.29 and 0.36), but made different operations cost 7.5 times.
- **Reading old hidden neurons, not just old answers, did not help the bracket tasks:** 1.93 against 0.80.

**So what.** The gates did what [finding M5](#m5) suggested, in the right direction, but testing whether old neurons are useful costs about as much as learning a small task from nothing, so the choice has to be almost free. It has to come from something known about the task before training, rather than from trying. This is the open step for conviction 1 on unrelated tasks, and [finding N4](#n4) took a different route to cheaper reuse.

**Records.** `gr001-gates-open-by-family`, `gr002-ratio-low-cost-per-gate`, `gr003-ratio-high-cost-per-gate`, `gr004-no-single-cost-works`, `gr005-against-best-fixed-way`, `gr006-hidden-neurons-nested-brackets`, `gr007-price-fresh-neurons-too`; scripts under `growing_networks/work/gatedreuse/` (`gr.py`, `gr2.py`, `verify.sh`); handoff `swarm/agents/gatedreuse/handoff.md`.

<a id="n4"></a>
### Finding N4. A changeable copy of old neurons keeps the saving in training steps and protects old tasks but costs far too much, and against separate networks grown from small with a warm-up the shared network is not cheaper, a second correction to the milestone.

| | |
|---|---|
| **When** | 13 December 2026, about 21:04 UTC; round nine |
| **Outcome** | Mixed: a second correction to [finding K1](#k1), [finding L4](#l4) and [finding M4](#m4); not yet (conviction 1) in compute |
| **How sure** | Solid for the ordering of the five ways and for the 2.0 to 2.55 figure in this way of counting (ten runs, and the coordinator's five). The two ways of counting compute (round eight's and this round's) charge slightly different things, so the rows of the correction table are not exactly comparable, but the direction is not in doubt. |

**Where the research stood.** On the nested bracket tasks, leaving weights open lets an earlier task shorten the training of a later one ([finding K1](#k1)), but open weights damage old tasks, which then need lessons ([finding M7](#m7)), and freezing protects old tasks but gives a smaller saving ([finding M6](#m6)). The gates of [finding N2](#n2) had not found a cheap choice.

**Hypothesis.** If a new task is given its own copy of the old neurons, which it may change, and the originals are locked, the new task starts from what was learned, old tasks cannot be damaged and no lessons are needed; the price is memory, since neurons are duplicated. The saving in steps rested on [finding K1](#k1), and the protection on [finding M6](#m6).

**Experiment.** The agent compared ways of teaching the four bracket tasks on one network, from ten random starts each, against separate networks given every trick the shared learner had: each separate network is grown from small and given a short warm-up on a few questions, which makes it 0.63 times the cost of the tuned fixed-size separate networks of [finding M6](#m6) on these tasks. Steps are training steps for one task, compute is multiplications and additions on the count of [finding M6](#m6), and memory is the numbers that must be stored. The copy ways copy all old neurons, or only those that the most related old task relies on. A new answer block started as the answer block of the most related old task, which turned out to matter more than the copies.

**Result.** Each row gives the steps needed for bracket task 3. The last two columns are the cost against the grown separate networks, where 1 means equal.

| Way of adding each new task | Steps to learn bracket task 3 | Compute over separate | Memory over separate |
|---|---|---|---|
| Separate networks, grown, with warm-up | 475 | 1 | 1 |
| Weights left open, with lessons on old tasks (the milestone recipe) | 80 | 2.0 | 1.3 |
| Old neurons read but locked, plus fresh neurons | 235 | 2.6 | 2.4 |
| A changeable copy of all old neurons | 160 | 10.0 | 7.4 |
| A changeable copy of only the neurons the nearest old task relies on, reading only them | 410 to 470 | 1.46 to 2.2 | 1.36 to 1.6 |

The coordinator's rerun from five other random starts gave bracket task 3 in 70 steps with open weights, 160 with a full copy and 525 for a separate network, with open weights at 2.55 times the compute of separate networks and the full copy at 11.6 times. All tasks were right on every run.

- **The copy does what was hoped, in steps.** Bracket task 3 is learned in a third of the steps of a separate network, old tasks stay exactly right, and no lessons are needed. If the earlier tasks are taught on shuffled answers the gain vanishes (485 steps), so it is real reuse.
- **It costs far too much.** Every step runs a network many times larger. Copying less removes the cost and the gain together.
- **On unrelated tasks** a copy does nothing or slight harm, and the cost of choosing what to copy grows with the number of tasks (2.5, 4.8 and 14.7 times at 4, 8 and 16 tasks), because every old task is probed.
- **On the whole ladder** no copy arm got near the separate networks: the best was 2.5 times, and two arms did not finish.

**The correction to the milestone.** Findings [K1](#k1), [L4](#l4) and [M4](#m4) reported one network at 0.62 to 0.85 times the compute of separate networks. Those separate networks had a fixed size, tuned per task. Measured in this round's count against the tuned fixed-size separate networks of one hidden layer, the open-weights recipe costs 1.23 times (and round eight's count gave 1.36 on the same tasks), and against the grown separate networks 2.0 to 2.55 times. On the whole ladder, round eight's own count still gives 0.81 (10 of 10 runs right, memory 0.40 times).

| Separate networks used for the comparison | One shared network costs, in times the separate compute |
|---|---|
| Fixed size, tuned per task, ordinary neurons ([finding L4](#l4), [finding M4](#m4)) | 0.62 to 0.85 (reached) |
| The same, allowed product neurons ([finding M4](#m4)) | about 1 (even) |
| Fixed size, one hidden layer per task, round eight's learner | 1.23 to 1.36 on bracket tasks 1 to 4 (not reached) |
| Grown from small with a warm-up | 2.0 to 2.55 on bracket tasks 1 to 4 (not reached) |

What survives every version is the saving in training steps: on one network the later bracket tasks need a fifth to a third of the steps. What does not survive is the cost per step, because the shared network is larger and also pays for lessons and tests. Each time we have learned to train a single task more cheaply, the separate networks have benefited and the shared network has not.

**So what.** Sharing reliably saves steps on nested tasks and does not yet save compute against the best separate networks we know how to build, so for now the milestone stands as "not yet" and conviction 1 is unrefuted: the shared network has not yet been given the tricks that made the separate ones cheap. The obvious next step is to grow the shared network from small as tasks arrive, with a warm-up, instead of fixing a large size at the start. A round-ten agent has been started on exactly this.

**Records.** `cp001-brackets-four-arms`, `cp002-reuse-or-warm-start`, `cp003-ladder-copy`, `cp004-copy-less`, `cp005-unrelated-copy`, `cp006-copy-only-what-is-read`, `cp007-same-step-size-for-fresh-neurons`, `cp008-cheaper-choosing`, `cp009-charge-only-what-is-used`; scripts under `growing_networks/work/copyadapt/` (`ccopy.py`, `crun.py`, `verify.py`, `final_tables.py`); handoff `swarm/agents/copyadapt/handoff.md`.
