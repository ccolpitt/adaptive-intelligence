## Part 1. Sharing neurons between tasks

This part is about the project owner's first conviction ([conviction 1](#convictions), stated on 13 December 2026): if several skills share one set of neurons, the skills will be learned faster, and with fewer neurons, than if each skill had its own network. A skill is a family of related tasks, a task is one member of the family, and a question is one set of inputs with its right answer. This first half covers rounds one to five (12 and 13 December 2026), when we asked whether one network can hold many tasks taught one after another, and what that costs in neurons and in compute (the multiplications and additions actually performed). So far the answer is split. One network can hold many tasks, and it needs far fewer neurons than one network per task, but until the end of round five it spent more compute than separate networks, and the round-five findings [J4](#j4) and [J7](#j7) say why. The second half of the part ([findings K1, L4, L6, M4 and N4](#k1)) shows the milestone reached when each task contains the one before it, and shows that it is not reached for other kinds of related tasks. Read [A2](#a2), [A5](#a5), [B4](#b4) and [J7](#j7) first.

<a id="convictions"></a>The two convictions are: **conviction 1** (above) and **conviction 2**, the project's central hypothesis that a network that has learned related tasks learns the next related task with less work than a network starting from nothing. An experiment that goes against a conviction is read as "this way of doing it does not work yet", not as "the idea is wrong". Everything else is a working hypothesis that we will drop if the evidence goes against it.

<a id="a2"></a>
### Finding A2. Four tasks that can share three hidden neurons were taught one after another to exactly three hidden neurons, but only by a rule that re-teaches all tasks together before adding a neuron.

| | |
|---|---|
| **When** | 12 December 2026, about 11:02 UTC (experiment `gr022`; the same rule was first found on 12 December at 03:55 UTC and repeated at 04:17 and 04:22 UTC); rounds two and three |
| **Outcome** | Supports conviction 1 (on the number of neurons; the cost is in [finding A3](#a3)) |
| **How sure** | Solid, because the result was found in several experiments of 10 to 20 runs each and the coordinator re-ran one of them. |

**Where the research stood.** Until then every task had been learned by a network of its own, and the first attempts at sharing in sequence kept each task safe by locking weights, which used one hidden neuron per task. We did not know whether a smaller shared network was even possible for the tasks we were using, or whether a teaching rule could find it. A neuron is a unit of a network; a hidden neuron sits between the inputs and the answer, and network size is counted in hidden neurons.

**Hypothesis.** We expected that a rule which, before adding a neuron, re-teaches all tasks so far together would find the smallest network, because teaching tasks together lets one neuron serve several of them. This rested on the exhaustive search described below, which showed that a three-neuron network exists. It did not rest on an earlier numbered finding.

**Experiment.** The four tasks were all about three true-or-false inputs, called a, b and c. Three tasks ask whether two of the inputs are the same (a with b, b with c, a with c), and the fourth asks whether the number of true inputs is odd (parity). A separate search, which tried every on-or-off layout of hidden neurons, showed that no network with two hidden neurons can answer all four tasks and that a network with three hidden neurons and 31 connections can, so the aim was three. Each task has its own answer neuron. Several teaching rules were then tried, each on 20 runs from different random starts. "Freezing" means locking the weights that lead into hidden neurons which an earlier task depends on, so learning a new task cannot change them. A "rethink" means: when the newest task stops improving, unlock everything, train all tasks so far together for a while, and keep the result only if every task is then learned. If the rethink fails, the old weights are restored and a hidden neuron is added. A cap of three hidden neurons was used in some tests, and the rethink was also tried without being told the cap, and with the four tasks in a random order.

**Result.**

| Teaching rule | Runs (out of 20) that ended with three hidden neurons and all four tasks learned |
|---|---|
| Freezing alone, with the cap at three hidden neurons | 0 of 20 in each of two experiments, because freezing keeps one task per neuron and refuses the fourth |
| A rethink before adding a neuron (`gr022`) | three hidden neurons on 19 of 20 runs; all four tasks kept on 20 of 20 |
| The same rethink with the four tasks in a random order (`gr017`) | three hidden neurons on 20 of 20 runs; all four tasks kept on 19 of 20 (one run left one task at half its questions right) |
| All four tasks taught together from the start | three hidden neurons on 20 of 20 runs |

In `gr017`, freezing with the cap at three learned all four tasks on 0 of 20 runs. The network the rethink finds has 36 connections, against 31 in the proven smallest. The coordinator re-ran `gr017` and it agreed.

**So what.** A network with fewer neurons than tasks can hold the tasks even when they arrive one at a time, which is the neuron half of conviction 1. The price is large and is the subject of [finding A3](#a3). The result is for one set of four tasks, so [finding A1](#a1) checks how the neuron count behaves with 8, 16 and 32 tasks.

**Records.** `gr009`, `gr012` (freezing at the cap, 12 December 01:08 and 03:55 UTC), `gr016` (first rethink without the cap), `gr017` (random order), `gr022`; the proof of the smallest network is in `growing_networks/work/tasks/multi_yardstick.py` and `multi_k3.py`; rule code in `growing_networks/work/growth/`.

<a id="b4"></a>
### Finding B4. One network taught the 16 tasks of the task ladder in turn kept all of them, but used 5.6 to 6.5 times the work of 16 separate networks, because every task was connected to every old neuron.

| | |
|---|---|
| **When** | 12 December 2026, about 11:03 UTC (verdict) and 11:06 UTC (details); round three |
| **Outcome** | Not yet (conviction 1) |
| **How sure** | Fair, because it is three runs per number code by one agent's code, and the protected scorer (the fixed program that scores tasks the same way every time) had not yet been used on it. |

**Where the research stood.** Findings from the first two rounds, such as [finding A2](#a2), were all about tasks on three to five true-or-false inputs. We had never put the whole task ladder on one network. The task ladder is 16 tasks, easiest first: copy, not, and, or, same, different, a three-term expression, equal, less, one more, add, a calculator task, and four bracket tasks (tasks of working out expressions with brackets).

**Hypothesis.** We expected one network to hold the whole ladder, and to need less work than 16 separate networks, because later tasks could use neurons built for earlier ones. This expectation is conviction 1 and conviction 2 applied to the ladder, and it rested on the protection that freezing gave in [finding A4](#a4).

**Experiment.** One network started with no hidden neurons and learned the tasks in order. A task's weights were trained by gradient descent (the standard method of adjusting weights to lower the loss). When a task stopped improving, a hidden neuron was added. When a task was learned (every one of its questions answered correctly), the weights leading into every hidden neuron were frozen. Each new task got its own answer neurons, connected to the inputs and to every hidden neuron so far. After each task, every earlier task was tested again. The run was repeated for three ways of showing numbers to the network (one neuron per value, one neuron holding the size, and binary digits), three runs each, and each was compared with 16 separate networks, one per task. Work is compute and memory together; here it was counted as the number of connections used by every question.

**Result.**

| Number code | Tasks still learned at the end | Hidden neurons, one network | Hidden neurons, 16 separate networks added up | Work of one network divided by work of 16 separate networks |
|---|---|---|---|---|
| One neuron per value | 16 of 16 on 3 of 3 runs | 216 to 246 | 298 to 310 | about 5.7 |
| Binary digits | 16 of 16 on 3 of 3 runs | 219 to 237 | 270 to 333 | about 5.6 |
| One neuron holding the size | 16 of 16 on 3 of 3 runs | 490 to 527 | 433 to 449 | about 6.5 |

Carry-over showed on one task. The first bracket task asks the same questions as the calculator task with smaller numbers. It needed 0 new hidden neurons and 123 to 188 training steps in the climb, against 4 to 9 new neurons and 1,700 to 2,900 steps from nothing (one neuron per value and binary digits). With the size code it needed 0 new neurons but no fewer steps.

**So what.** Holding many tasks on one network is shown. Getting cheaper with each task is not, and the cause was the cost of connecting every new task to every old neuron, as [finding B7](#b7) and [finding J7](#j7) then showed. This is "not yet" for conviction 1, not a failure of it. The whole ladder on one network was later taught for less compute than separate networks by [finding L4](#l4), and the correction to that figure is in [finding M4](#m4).

**Records.** `t014-one-network-ladder` (table in `growing_networks/work/tasks/t014_table.txt`; seeds 10 to 12); see also `wiki/The ladder climb.md`.

<a id="a1"></a>
### Finding A1. When tasks share hidden neurons, the network grows far more slowly than the number of tasks, and later tasks need fewer steps but not less work.

| | |
|---|---|
| **When** | 12 December 2026, about 11:50 UTC; round three |
| **Outcome** | Supports conviction 1 (on the number of neurons) |
| **How sure** | Fair, because it is one agent's code, ten runs per setting, and two ways of coding true and false. |

**Where the research stood.** [Finding A2](#a2) showed one network can hold four tasks in three hidden neurons. We needed to know whether this keeps working as the tasks multiply, or whether the network would grow one neuron per task after all.

**Hypothesis.** We expected the number of hidden neurons to grow much more slowly than the number of tasks when neurons are shared, because related tasks reuse each other's neurons ([finding A2](#a2)). We also expected the last tasks to cost less than the first ones, which is conviction 2.

**Experiment.** One network was taught 8, 16 and 32 random tasks. A task here is a table of 32 questions, one for each way of setting five true-or-false inputs, with a random answer for each, and each task has its own answer neuron. Four ways of teaching were compared, on 10 runs each from different random starts: each task given its own new hidden neurons; freezing the weights into hidden neurons that old tasks depend on and letting each new task read every hidden neuron; a rethink (training all tasks so far together) before a neuron is added; and all tasks taught together from the start. A control that used squared error as the loss instead of cross-entropy was run on a reduced setting with four inputs and a cap of 40 hidden neurons.

**Result.** The table shows the median number of hidden neurons at 8, 16 and 32 tasks, on tasks with five inputs.

| Way of teaching | Hidden neurons after 8 tasks | After 16 tasks | After 32 tasks |
|---|---|---|---|
| Each task given its own neurons | 16 | 32 | 66 |
| Freezing, new tasks read every neuron | 11 | 16 | 19 |
| A rethink before adding a neuron | 9 | 12 | 15 |
| All tasks taught together | 6 | 8 | 9 |

Every task was kept on every run. The squared-error control learned all tasks on 0 of 10 runs and hit the cap of 40 neurons. Going from 16 to 32 tasks added 34 neurons with one task per set of neurons, and 3 with freezing. With four inputs (16 questions per task) the same ways gave 9, 19 and 37; 6, 8 and 8; 4, 6 and 7; 3, 5 and 5. Tasks 28 to 32 took 29 steps (four inputs) or 83 steps (five inputs), against 112 and 249 for tasks 2 to 4, and needed a new neuron for 0 to 20% of tasks against 67 to 167%. But the work (multiplications and additions, counted as connection uses) to teach 32 tasks at five inputs was 1.2e8 for one set of neurons per task, 1.25e8 for freezing, 3.8e8 for the rethink and 3.6e7 for teaching together, and the work per late task was higher than for early ones, because checking which neurons old tasks depend on costs a pass per old task.

**So what.** The count of neurons is far below the count of tasks when tasks share. Limits: the tasks were random with no relation between them, and with only 32 possible questions the curve must flatten whatever the rule. The step saving for late tasks is conviction 2 on neurons and steps, but not yet on work. The gap between teaching together and teaching in turn is the subject of [finding A3](#a3).

**Records.** `gr023-nodes-against-skills` (seeds 3000 to 3009); script in `growing_networks/work/growth/`.

<a id="a3"></a>
### Finding A3. Teaching tasks one after another to a shared network cost far more work than teaching them together, and the rethink that finds the smallest network cost 5.8 times the work of giving each task its own neurons.

| | |
|---|---|
| **When** | 12 December 2026, about 11:50 UTC; round three (earlier figures from 04:17 UTC, round two) |
| **Outcome** | Not yet (conviction 1) |
| **How sure** | Fair, because it rests on a few experiments by one agent. |

**Where the research stood.** [Finding A2](#a2) found a rule that gets a shared network down to the smallest size, and [finding A1](#a1) showed the neuron count stays low. The open question was the price of learning over time, because conviction 1 says sharing should make learning faster, not slower.

**Hypothesis.** This was a measurement, not a test of a hypothesis. We measured the work (connection uses, that is, multiplications and additions) of the rethink rule and of teaching together, against one set of neurons per task.

**Experiment.** The same tasks and runs as in [finding A2](#a2) (four tasks on three inputs, 20 runs) and in [finding A1](#a1) (32 random tasks on five inputs, 10 runs), with work counted for each way of teaching.

**Result.** For the four tasks, the rethink cost 5.8 times the work of giving each task its own neurons. In round two an earlier version of the rethink cost up to 121 times as many training examples as one task at a time (`gr016`), mostly because about two of every three rethink attempts failed (3.3 attempts per run, 1.0 succeeded). For 32 tasks of five inputs, teaching together took 9 hidden neurons and 36 million connection uses. Teaching in turn took 15 to 19 hidden neurons and 125 to 380 million connection uses.

**So what.** The gap between teaching together and teaching in turn is the price of learning over time, and closing it is the central open problem for conviction 1. Freezing (in [finding A4](#a4)) and open weights ([finding A5](#a5)) are two ways of paying that price differently. Compute was brought down later, as [finding J4](#j4) and [finding J7](#j7) show.

**Records.** `gr022-cheap-sharing-four-skills`, `gr016-rethink-before-growing`, `gr023-nodes-against-skills`.

<a id="a4"></a>
### Finding A4. Locking the weights into old neurons protected every old task, but it held the network to one task per neuron and slowed learning of a new game.

| | |
|---|---|
| **When** | 12 December 2026, about 11:56 UTC (last result, `exp-052`); first results at 01:01 UTC; rounds one to three |
| **Outcome** | Mixed |
| **How sure** | Solid that it protects, because it held on 20 of 20 runs in several experiments. Fair that it blocks, because the blocking results are from single experiments. |

**Where the research stood.** When a network learns a new task, the weights that old tasks rely on can change, so old tasks can be forgotten. We tried freezing (locking the weights that lead into any hidden neuron that an old task depends on) as the first protection.

**Hypothesis.** We expected freezing to keep every old task safe, and we expected it to cost something in how tightly tasks could share, because a frozen neuron cannot adapt to a new task. This is a working hypothesis, not a conviction.

**Experiment.** Freezing was tested over five and six tasks on three inputs (`gr008`, `gr013`), over 32 random tasks (`gr023`), and over the 16-task ladder (`t014`). It was also tested at a fixed network size (`gr009`: the number of hidden neurons capped at 2, 3 and 4 for four tasks); with a schedule for practising old tasks (`l016`: six tasks, 40 paired sequences); and with two games (`exp-052`: a network that had learned tic-tac-toe was then trained on drop-three, a 4 by 4 game where three in a row wins and pieces fall).

**Result.** With freezing, every task was kept on 20 of 20 runs over five and six tasks, over 32 tasks, and over the 16-task ladder. At a fixed size, freezing kept exactly one task per neuron: with caps of 2, 3 and 4 hidden neurons it fully learned 2.00, 3.00 and 4.00 of four tasks, and at caps 2 and 3 it refused the newest task. Freezing lowered the best schedule's share of tasks learned at the end from 0.950 to 0.912 in `l016`, because frozen neurons cannot be shared (the network was capped at 6 hidden neurons). In `exp-052`, the new game needed 17,920 to 21,760 games to reach 0.95 on a frozen body, against 7,680 to 12,800 games from nothing, with tic-tac-toe unchanged.

**So what.** Freezing alone cannot be the final rule when tasks are unlimited and neurons are not. It also shows that protection and sharing pull against each other, and [finding A5](#a5) tests the alternative, which leaves weights open.

**Records.** `gr008`, `gr009`, `gr013`, `gr023`, `t014`, `l016-schedules-with-work`, `exp-052-ttt-to-drop3-carry-over`.

<a id="b5"></a>
### Finding B5. On the task ladder, later tasks really do run on neurons built for earlier ones.

| | |
|---|---|
| **When** | 12 December 2026, about 20:32 UTC; after round three, before round four |
| **Outcome** | Supports conviction 2 |
| **How sure** | Fair for the tasks checked, because it is a check by the coordinator, not a registered experiment, on three runs per number code. |

**Where the research stood.** In the ladder climb of [finding B4](#b4), the task "add" needed one new hidden neuron where a fresh network needs three. The project owner asked whether that was real reuse of earlier neurons or an accident of the table.

**Hypothesis.** We expected real reuse: if "add" runs on neurons built for earlier tasks, then cutting its answer neurons off from those neurons will break it. This is conviction 2 on neurons.

**Experiment.** The coordinator re-ran the climb from "copy" to the first bracket task with the agent's own code, unchanged, for three ways of showing numbers and three runs each. After each task, it cut that task's answer neurons off from the hidden neurons built for earlier tasks, and measured the share of its questions still answered correctly. As a control it cut the task's answer neurons off from the task's own new hidden neurons.

**Result.** With the earlier neurons cut off, the share of questions still answered correctly fell from 100% to 0% for "add", to 2% for the calculator task, and to 7% for the first bracket task (one neuron per value; the other two number codes agree). With the task's own new neurons cut off, "add" fell to 31%, which shows it uses both. The earlier text of this page said that "add" arrived when the network already had 6 hidden neurons. The script's output lists 15, 18 and 17 earlier neurons for the three codes, and 6 is the number of neurons added for "add" under the third code, so the sources disagree about this figure.

**So what.** Reuse is real on the ladder up to the first bracket task. The check stops before the three large bracket tasks, so [finding B7](#b7) measured them.

**Records.** Script: `growing_networks/work/coordinator/reuse_check.py` (output `reuse_check.out`, `reuse_check.json`). Not a registered experiment.

<a id="a6"></a>
### Finding A6. Old tasks move onto newer neurons only when all tasks are re-taught together, and then the network ends smaller.

| | |
|---|---|
| **When** | 12 December 2026, about 21:44 UTC; round four |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because it is one agent's code on ten runs. |

**Where the research stood.** [Finding A4](#a4) showed freezing keeps old tasks exactly where they were. If weights are left open instead ([finding A5](#a5)), the neurons might be used more than once: a neuron built for one task could end up serving older tasks too.

**Hypothesis.** The project owner asked whether, with open weights, old tasks come to depend on hidden neurons that were added later for other tasks. We expected that they would, because open weights let old tasks adjust to new neurons.

**Experiment.** One network learned 32 tasks (random or related truth tables on five inputs) one after another, on 10 runs. After the 32nd task, for each old task we measured the share of its dependence that sits on neurons added after the task was first learned. A neuron's dependence for a task is the number of its questions that turn wrong when that neuron is switched off. Under freezing the share is zero by design. The ways of keeping old tasks were: re-teaching all tasks together every 8 tasks, review of old tasks when they slip, and mixed lessons (practice of old tasks while the new one is learned).

**Result.** With all tasks re-taught together every 8 tasks, 84% of old tasks came to depend on at least one neuron added after they were first learned. On random tasks 0.29 of their dependence sat on newer neurons, and on related tasks 0.12 (related tasks are each built from earlier ones by one logic step). The network ended with 14 hidden neurons against 20 (random tasks) and 8.5 against 10.5 (related). With review or mixed lessons alone the share was 0.02 to 0.06.

**So what.** The multiplication of use that conviction 1 expects, one neuron serving several tasks, does happen, but only under re-teaching of everything together. This costs work (see [finding A5](#a5) and [finding A3](#a3)).

**Records.** `ow004-old-tasks-use-newer-nodes` (seeds 400 to 409); script `growing_networks/work/open_weights/ow004_old_tasks_move.py`.

<a id="a5"></a>
### Finding A5. When the network may keep growing, locking weights is cheaper than leaving them open; when the size is fixed, leaving weights open kept all 32 tasks and locking did not.

| | |
|---|---|
| **When** | 12 December 2026, about 21:58 UTC; round four (the coordinator's re-check: time not recorded) |
| **Outcome** | Mixed |
| **How sure** | Fair, because it is one agent's code, five inputs, ten runs, and one of the coordinator's three repeats did not agree. |

**Where the research stood.** [Finding A4](#a4) showed freezing protects but blocks sharing. A network with finite room facing an endless stream of tasks cannot add neurons forever.

**Hypothesis.** We expected that leaving weights open (any weight may change while a new task is learned, including those old tasks depend on) would let tasks share more tightly, and that it would win when the network could not grow. This is a working hypothesis, resting on [finding A4](#a4).

**Experiment.** One network learned 32 tasks one after another (random tables of 32 questions each on five inputs, 10 runs). Old tasks were either frozen, or left open and kept right by review or by mixed lessons (the new task plus the two old tasks with the lowest accuracy at the last test). It was done twice: letting the network add hidden neurons whenever the count of wrong questions stopped falling for 50 steps, and with its size fixed at what teaching all tasks together had needed (11 hidden neurons).

**Result.**

| Setting | Way of keeping old tasks | Runs (out of 10) that kept all 32 tasks | Hidden neurons | Work (freezing = 1.00) |
|---|---|---|---|---|
| May grow | Freezing | 10 | 21 | 1.00 |
| May grow | Open weights, mixed lessons | 10 | 15.5 | 1.70 |
| Size fixed at 11 | Freezing | 0 (median 20.5 of 32 tasks kept) | 11 | 1.00 |
| Size fixed at 11 | Open weights, mixed lessons | 10 | 11 | 0.88 |

Freezing is cheapest while the network may grow. At a fixed size it runs out of room, and open weights kept every task for 0.88 of its work. The coordinator repeated the fixed-size test on three new random starts: freezing kept 22, 25 and 21 of 32 tasks, and open weights kept 32, 32 and 20. So it held on two of three and failed on one.

**So what.** A network with finite room and an endless stream of tasks is the fixed-size case, so open weights with frequent tests and practice on the weakest old tasks is the better rule there. Testing rarely is a trap: with a test every 50 steps a slipped task goes unnoticed and the network reached 174 hidden neurons. This leads to the combined learner of [finding J4](#j4).

**Records.** `ow001-open-weights-vs-freezing`, `ow006-freeze-then-open-at-cap`, `ow007-confirm-open-wins-at-fixed-size`; `swarm/agents/open-weights/handoff.md`.

<a id="b7"></a>
### Finding B7. The task ladder still cost more compute than 16 separate networks, but about half of the earlier 5.6-times figure came from the way work was counted.

| | |
|---|---|
| **When** | 12 December 2026, about 21:49 UTC (counting) and 22:10 UTC (caching); round four |
| **Outcome** | Mixed |
| **How sure** | Fair, because it is ten runs (binary numbers) by one agent. |

**Where the research stood.** [Finding B4](#b4) gave 5.6 to 6.5 times the work of separate networks, and [finding B5](#b5) said the reuse is real. The two together asked why a network that reuses neurons is so dear.

**Hypothesis.** We expected the work was inflated by counting connections to answer neurons that nobody asked about, and by recomputing frozen neurons at every step.

**Experiment.** The round-three climb was re-run on 10 new random starts (binary numbers), with each task also taught alone for the comparison. Compute was counted four ways: every connection and question, forward only; only connections whose source is not zero, with a backward pass in training; as that, but only the connections on the way to the asked task's own answer neurons; and that, with earlier neurons the task does not depend on also switched off. A fifth test saved the frozen neurons' outputs instead of recomputing them (`l004`).

**Result.** The ratio of the climb's work to 16 separate networks was 5.6 under round three's count, 3.7 counting only non-zero connections, 2.7 (range 2.1 to 3.2) counting only the path of the asked task, and 1.6 when unneeded earlier neurons are also switched off. The climb uses 220 hidden neurons against 322, and stores 1.14 times as many numbers. Saving frozen outputs cut 2.67 to 2.35. No task on the ladder is a point after which the climb as a whole becomes cheaper.

**So what.** Reuse itself is working, as [finding B5](#b5) found, and the cost is each new task being connected to, and trained against, 150 or more old neurons at every step. This pointed to [finding B6](#b6) and [finding J7](#j7).

**Records.** `l001-ladder-reuse-cost-deep`, `l004-cache-frozen-nodes`; code `growing_networks/work/ladder/lcore.py`; `swarm/agents/ladder/handoff.md`.

<a id="b6"></a>
### Finding B6. Letting each new hidden neuron read all earlier hidden neurons halved the neurons the bracket tasks needed, but compute did not fall.

| | |
|---|---|
| **When** | 12 December 2026, about 22:49 UTC; round four |
| **Outcome** | Supports the hypothesis (on neurons); not yet for compute |
| **How sure** | Fair, because it is seven runs by one agent's code and the coordinator did not repeat it. |

**Where the research stood.** In the climb, a hidden neuron could only read the inputs, so the bracket tasks had to build their own deep structure. [Finding B7](#b7) put the cost in connecting tasks to old neurons.

**Hypothesis.** We expected the bracket tasks to need fewer new neurons if a new hidden neuron could read earlier hidden neurons, so structure could be stacked in layers. The coordinator's guess was that having only one layer is why the brackets are so costly.

**Experiment.** The climb was re-run on 7 new random starts (binary numbers), with a new hidden neuron allowed to read every earlier hidden neuron. This was compared with the inputs-only climb, and with reading only the 12 earlier neurons most relied on (`l003`).

**Result.** The three large bracket tasks added 83 new hidden neurons against 199, and the whole network ended at 99 hidden neurons against 219. The third and fourth bracket tasks took 7,326 and 7,219 steps in the climb against 8,285 and 8,972 alone. All 16 tasks stayed exactly right on 7 of 7 runs. Compute did not fall: 2.4 times separate networks against 2.6, because every earlier neuron is read at every step. Reading only 12 earlier neurons gave 150 bracket neurons, far less help.

**So what.** Letting neurons read neurons halves the size, which is the neuron half of conviction 1. Making compute fall needs fewer reads, which was tried in [finding J7](#j7).

**Records.** `l005-read-all-earlier-nodes` (seeds 203 to 209); `l003-how-many-sources`; `swarm/agents/ladder/handoff.md`.

<a id="j4"></a>
### Finding J4. One shared answer neuron, taught one task after another with open weights and mixed lessons, kept every task but needed 10 to 40 times the compute of separate networks.

| | |
|---|---|
| **When** | 13 December 2026, about 00:39 UTC; round five |
| **Outcome** | Mixed |
| **How sure** | Solid that every task is kept, because it held on 10 of 10 runs and in the coordinator's repeat. Fair for the compute figures, which rest on the agent's own count, tiny tasks, and hidden neurons that read only the inputs. |

**Where the research stood.** [Finding A5](#a5) said leaving weights open wins at a fixed size. Round five aimed to put round four's pieces into one learner and to hold it against separate networks.

**Hypothesis.** We expected the combined learner to keep every task and to use less memory than 32 separate networks. We did not expect it to be cheaper in compute on tasks this small. It rested on [finding A5](#a5).

**Experiment.** The agent `combine` built a learner with one answer neuron shared by every task, a gate (a switch that multiplies a neuron's output by a number set by the task, here between -1 and +1), open weights, and mixed lessons (the new task plus the two weakest old tasks). The size was fixed at what teaching all tasks together needs. Tasks were truth tables on five true-or-false inputs, either random or related (each built from earlier ones by one logic step), with 8, 16, 32 and 64 tasks, ten runs per setting. The agent compared it with no mixed lessons, with freezing, and with 32 separate networks.

**Result.**

| Question | Result |
|---|---|
| Does it keep every task? | All tasks on 10 of 10 runs at 16 and 32 tasks, random and related. The coordinator's repeat on five other starts: all 32 on 5 of 5 |
| Without mixed lessons | 1 task of 32 kept (median); the coordinator's repeat gave 1 of 32 on 5 of 5 |
| With freezing instead of mixed lessons | 20 of 32 kept (random), 23.5 (related) |
| Memory at 32 tasks against separate networks | 954 stored numbers against 2,477 (random); 600 against 1,385 (related) |
| Compute at 32 tasks against separate networks | about 40 times (random), 27 times (related) |
| With 1.5 times the minimum size | about 10 times (random), 17 times (related); all 32 kept on 20 of 20 runs |
| Compute to answer one question later | 91 operations against 23 (random); 47 against 12 (related) |
| Growing only after 300 steps of failed lessons | all tasks kept up to 64, with 33 hidden neurons against 51 for growing at the first stall |

**So what.** Keeping every task on one shared answer neuron is now solid, and the memory half of conviction 1 shows (0.4 times the stored numbers). The one-network milestone is not reached: mixed lessons re-teach old tasks at every step, and these tasks are tiny, so a separate network for each is nearly free. A penalty on gates did not make firing sparser, and each task used most of the neurons (21.3 of 27 on random tasks). [Finding J7](#j7) put the same question to the real ladder.

**Records.** `cmb001` to `cmb005`; `growing_networks/work/combine/` (`verify.py` reproduces the saved numbers); `swarm/agents/combine/handoff.md`.

<a id="j7"></a>
### Finding J7. On the task ladder, one network taught the tasks in turn cost at best 1.6 times the compute of separate networks, because the three large bracket tasks are 99% of the compute and reuse does not shorten their training.

| | |
|---|---|
| **When** | 13 December 2026, about 01:22 UTC; round five |
| **Outcome** | Not yet (conviction 1) |
| **How sure** | Firm that no rule here gets below 1. The order of the rules between 1.4 and 2.0 is not reliable. |

**Where the research stood.** [Finding B6](#b6) halved the neurons but not the compute, and [finding B7](#b7) put the cost in each task reading every old neuron. We asked the milestone question directly.

**Hypothesis.** If each task touches only the neurons it needs, one network on the ladder will cost less compute than 16 separate networks. This rested on [finding B7](#b7).

**Experiment.** The agent `ladder` taught the 16 tasks to one network, with cross-entropy loss (a standard loss that punishes confident wrong answers heavily; loss is the number that training tries to lower). Compute counted multiplications and additions only on neurons on a path to the asked task's answer. Ten runs per rule, from different random starts. A rule is how many earlier neurons a task may read: all, or only the 8 it relies on most (chosen after a 300-step trial). Another variant shared one output across tasks with a gate per task.

**Result.**

| Rule | Compute divided by compute of 16 separate networks, median (range) | Hidden neurons at the end | Memory divided by memory of separate networks |
|---|---|---|---|
| Every task reads every earlier neuron | 2.22 (1.67 to 3.37) | 30 | 1.23 |
| Each task keeps only the 8 earlier neurons it relies on most | 1.61 (1.16 to 2.06) | 36 | 1.13 |
| The same with shared outputs and a gate per task | 1.98 | 42 | 1.13 |
| 16 separate networks | 1 | 57 in total | 1 |

No run of any rule came in below the separate networks. The coordinator's repeat of the 8-neuron rule on three other starts gave 1.91, with all 16 tasks kept and 32 hidden neurons against 58. Cross-entropy alone cut the network from 99 hidden neurons to 30. The three large bracket tasks are 99% of the compute in every arm and each takes about 8,000 steps whether or not earlier neurons exist. Shared outputs kept all 16 tasks on 10 of 10 runs. The bracket tasks share a core: bracket task 4 relies on all 30 hidden neurons, bracket task 3 on 26, bracket task 2 on 17 and bracket task 1 on 8, each set inside the next.

**So what.** The milestone will not be reached by trimming connections. It needs reuse to cut the number of training steps on the expensive tasks. One sign that this is possible: in [finding J5](#j5) bracket task 3 took 362 training steps after bracket tasks 1 and 2 against 1,300 alone, with weights left open. This is "not yet" for conviction 1, and the milestone was later reached by [finding L4](#l4).

**Records.** `l006-ce-climb`, `l007-pilot-keep-best`, `l008-shared-outputs-ladder`, `l009-bracket-common-core`; `swarm/agents/ladder/handoff-round5.md`.
