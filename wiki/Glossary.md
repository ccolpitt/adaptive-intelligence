# 20261213 Glossary

*Every technical term used in the project's reports, in plain words. Use it
to look up a word. The reports themselves explain each term where they use
it, so you should not need to open this page to read them. A report that
uses a word that is neither explained where it is used nor here has a fault.
Brought up to date on 13 December 2026, after round ten.*

The page is grouped by subject. Back to [[Home]].

## One name for each thing

*Added 16 December 2026 by the agent `terms`, at the project owner's request
of 15 December: "it has to match across documents". Every document in the wiki,
the README files and the drafts uses the name in the first column for the thing
in the second column, and does not use the names in the last column for it.
Where the field of machine learning has its own name, it is in the fourth
column, and a document gives it once, in brackets, where it first uses the
term. Symbols are those of [[Formal definitions]]. The table does not replace
the entries below; it settles which name is the right one when two entries or
two documents differ.*

| Term | What it means | Symbol in [[Formal definitions]] | The field's name | Names that must not be used for it |
|---|---|---|---|---|
| neuron | One unit of a network: it adds up the signals on its incoming connections, adds its bias, and applies its activation function. | $v$ (section 1) | unit, node | "node" (kept only inside file names, page names, code names and where a sentence says that older files use it) |
| hidden neuron | A neuron between the inputs and the outputs. The size of a network is its number of hidden neurons. | $V_{hid}$ | hidden unit | "hidden node", "hidden unit" |
| activation function | The curve a neuron applies to its total (tanh, sigmoid, ReLU). | $\varphi_v$ | activation function | "squashing function", "squash" (the code settings `hidden_squash` and `output_squash` keep their names) |
| neuron vector | A short list of numbers kept at each neuron that says what the neuron is for: which tasks lean on it. | $e_v$ (section 1) | embedding | "node vector" (the page name [[Node vectors and steering]] keeps its name) |
| gate | A connection that multiplies another neuron's output instead of adding to its weighted sum, so one neuron can switch another on, off or upside down. | section 8 | gating | "switch" as a noun, "steering" (the page name [[Node vectors and steering]] keeps its name). "Switch off" and "switched off" stay as plain verbs for what a closed gate does. |
| task | One member of a skill, given as a complete list of questions and right answers. | $T$ (section 2) | task, dataset | "skill" for a task |
| skill | A family of related tasks. | $S$ | task family | "task" for a family |
| question | One set of inputs together with its right answer. | $(x, y)$ | example, sample | "example" in a count of questions (the word "example" is for a worked illustration in the text) |
| learned | A task is learned when the network answers every one of its questions right. | $\mathrm{learned}(T)$ (section 3) | fit, solved | "mastered" |
| accuracy | The share of a task's questions answered right, from 0 to 1. Higher is better. | $\mathrm{acc}_T$ | accuracy | "score", "share right" (a Connect Four result against the solver ladder is a "solver-ladder score", and is not an accuracy) |
| held back | Kept out of training (or out of a search) and used only afterwards, to test honestly. A task, or some of a task's questions, can be held back. | $H$ (section 3) | held out, test set | "held out", "unseen" for held-back questions (say "never shown" only for something that was never in any training, such as an answer the network has no output for) |
| held-back accuracy | The share of the held-back questions of a task that the network answers right, from 0 to 1. Higher is better. It is compared with the share one gets by always giving the commonest answer. | $\mathrm{Acc}_{\text{held}}(T)$ (section 2a) | test accuracy, generalisation | "unseen accuracy", "share of unseen questions right" |
| mastery of a skill | The mean accuracy over the held-back tasks of a skill. It belongs to a skill and never to a task. | $\mathrm{mastery}(S)$ (section 3) | accuracy on held-out tasks | "mastered" for a task |
| loss | A number saying how wrong the network's outputs are on a task. | $L_T$ | loss | "error" |
| gradient | Which way, and how hard, a task wants one connection's weight to move. | $g_{uv}$ | gradient | "pull", "slope" |
| ablation effect | How far a task's accuracy falls when one neuron is switched off, as a measurement made by the experimenter. | $D(v, T)$ | ablation | "dependence" |
| run | One training of a network from one random start. | | run, trial | "seed" for a run; "run" for a whole experiment |
| random start | The random choices that begin a run, such as the starting weights. | | initialisation | "seed" for the random start itself |
| seed | The number that fixes a random start. A seed is quoted only to say which random starts were used ("seeds 12000 to 12099"). | | seed | "seed" for a run or for a random start; "20 of 20 seeds" (write "20 of 20 runs, from different random starts") |
| experiment | A test written down before it ran: the question, the prediction, the arms, the runs and the exact command. | | experiment | "run" for an experiment |
| exposure | One showing of one question, with its right answer, to the learner during learning. | (section 2) | training example seen, sample | "example" or "step" for an exposure; a step shows every question of the task once |
| exposures to learn | The number of exposures before every question of a task is answered right. Reported beside compute in every experiment. | $N_{\text{exp}}(T)$ | sample complexity | "examples needed", "number of lessons" |
| compute | The number of multiplications and additions actually performed, in training and in tests. A neuron that does not fire costs nothing. | $C$ (section 4) | operations (FLOPs, floating-point operations) | "cost" when a measured quantity is meant (say compute, memory or work) |
| memory | The number of stored numbers needed to keep the network. This is its only meaning. | $M$ (section 4) | parameter count | "memory" for rule state or for state carried between steps |
| rule state | Numbers a learning rule keeps for itself between steps, such as a running average of past gradients. | $s_{uv}$, $s_v$ (section 6) | optimiser state | "memory" |
| work | Compute and memory together, weighted 60% compute and 40% memory, each against a reference arm. Lower is better. Before 12 December 2026 it meant questions times connections; the older reports say so. | Work (section 4) | | "compute" for work, "cost" for work |
| separate networks | One small network for each task, given every trick the shared learner has. What a shared network is compared with. | | single-task baselines | "fresh networks", "bespoke networks", "separate nets" |
| learning compute ratio | The compute spent teaching a set of tasks to one shared network, divided by the compute spent teaching the same tasks to separate networks. Below 1 is good. | section 2 | | "the ratio", "the one-network ratio", "work ratio" |
| answering compute ratio | The compute the shared network spends on one question after training, divided by that of the separate network for the task. Below 1 is good; above 1 is bad but no longer a failure. | section 2 | | "the ratio" |
| memory ratio | The numbers the shared network stores, divided by the numbers all the separate networks store together. Below 1 is good. | section 2 | | "the ratio" |
| task ladder | The ordered list of 16 tasks, easiest first, on which one network is taught one task after another. Each task on it is a rung. | | curriculum | "ladder" alone |
| solver ladder | The Connect Four yardstick: games against solvers that look 1 to 6 moves ahead. Its score runs from 0 to 1, higher is better. It is a measure of playing strength and not a ratio of costs. | | | "ladder" alone, "ladder score" |
| lessons | Practice on old tasks while a new task is being learned: each step trains the new task together with a few old tasks. | | rehearsal, replay | "mixed lessons", "review" |
| slipped | A task that was fully learned and is no longer fully learned after something else was taught. A yes-or-no state of one task. | | forgotten | |
| forgetting | The process by which learned tasks slip, in general. The field's name; the word to use for the general phenomenon, and "slipped" for one task's state. | | catastrophic forgetting | "forgotten" for one slipped task in a table or a rule |
| durability | The share of a task's questions still answered right after a fixed set of later tasks was taught with no practice of the task. Higher is better. | $\mathrm{Dur}(T \mid \mathcal{L})$ (section 2a) | retention, resistance to forgetting | "stability", "retention" |
| relearning saving | After the later tasks, how much cheaper it is to teach the task again: one minus the exposures to relearn over the exposures to learn. | $\mathrm{Relearn}(T)$ | savings in relearning | "savings" |
| forward help | How much cheaper a new task becomes to learn because of tasks taught first: one minus (exposures after the earlier tasks) over (exposures from nothing). | $\mathrm{Help}(B \mid \mathcal{A})$ | forward transfer | "transfer", "carry-over" for the measured number ("carry-over" stays as the plain name of the idea) |
| head start | The share of a new task's questions answered right before it has been shown at all, minus the same share for a network taught nothing. | $\mathrm{Head}(B \mid \mathcal{A})$ | zero-shot transfer | |
| breadth | The mean forward help over a stated set of new tasks, same skill and other skills reported apart. | section 2a | | |
| world-model score | How well a true quantity of the world behind the questions (not the answer itself) can be read from the hidden neurons by a small reader, from 0 to 1. The owner's hypothesis is that a higher score goes with more forward help. | $\mathrm{WM}$ (section 2a) | probing accuracy | "world-model accuracy" |
| task frequency | The share of all questions asked that belong to a task. | $f_T$ (section 2) | | "task probability" |
| expected cost to answer | The compute the network spends to answer one question, averaged over the task frequencies. | $\bar{c}$ | expected inference cost | "answering cost" for the average; "answering compute ratio" is a different number |
| the rule of no outside hands | The owner's rule of 13 December 2026: the network answers by itself, and every change while learning is made by a written rule that runs by itself and has its compute counted. | section 0 | | "no acts of god" outside quotation, "no interventions" |
| output type | The kind of data an answer is written in: a whole number, a yes or no, one of n (n booleans of which one is true), and later a decimal number. It says nothing about what the answer means. | section 2b | datatype | "kind of answer" (that was the meaning: quantity, verdict, choice) |
| output protocol | The rule by which the network says which channel carries its answer and the evaluator reads it. Today: the channel whose answering neuron is highest. | section 2b | | |
| acceptable forms | The set of output types in which the evaluator will accept an answer to a task. Never a specific neuron or a named channel. | $\mathcal{F}(T)$ (section 2b) | | "acceptable channel" |
| Connect Four mastery | The network, choosing each move with one look and no search, scores level (a share of points of 0.5) against a program that plays perfectly as far as 8 single moves ahead. A single move is one move by one player. The owner's definition, settled 16 December 2026. | | parity at depth 8; 8 plies | "8 moves" without "single" |

## The network

**Network.** A set of artificial neurons wired together. Numbers go in at one
side, pass through the neurons, and numbers come out at the other side.

**Neuron.** One artificial unit of a network. It adds up the signals
arriving on its incoming connections, adds its own bias, and passes the
total through its activation function. Older reports and file names say
"node" for neuron.

**Input neuron.** A neuron that only holds a number we put in. A task with
three true-or-false inputs has three input neurons.

**Output neuron.** A neuron whose value we read as the answer. In most
experiments each task has its own output neuron (see "How the network knows
which task is asked" in [[How a network is taught here]]).

**Hidden neuron.** A neuron between the inputs and the outputs. Hidden
neurons are where the network builds the intermediate ideas it needs. "The
network has 19 neurons" in an older report means 19 hidden neurons. **The
number of hidden neurons is how we measure the size of a network.**

**Connection.** A wire from one neuron to a later one. It carries the first
neuron's value, multiplied by the connection's weight.

**Weight (older reports: "strength").** The number on a connection. It can
be positive or negative. Learning mostly means changing weights.

**Bias.** A number each neuron adds to its total before the activation
function: its built-in lean toward being on or off.

**Weighted sum.** What a neuron computes before its activation function:
each input multiplied by the weight of the connection it arrived on, all
added up.

**Activation function.** The curve a neuron applies to its total. Three are
in use. **Tanh** gives a value between -1 and +1. **Sigmoid** gives a value
between 0 and 1. **ReLU** gives zero when the total is negative and the
total itself otherwise. Every hidden neuron in the small growing networks
uses tanh. The Connect Four network uses ReLU. (Earlier reports called this
the "squashing function", and the code's settings are still named
`hidden_squash` and `output_squash`; `hidden_activation` and
`output_activation` now work too.)

**Plasticity.** How easily one connection can be changed, from 0 (frozen) to
1 (free). A change to a weight is multiplied by its plasticity.

**The ten basic operations.** The only ways a network may be changed here:
add or remove a neuron, add or remove a connection, strengthen or weaken a
connection, raise or lower a bias, raise or lower plasticity.

**Product neuron.** A neuron whose output is the product of two weighted
sums of its inputs, where an ordinary neuron only adds. It halved the
networks needed for the calculator and bracket tasks ([[Findings]]: findings
K5 and L2).

**Softmax group.** A group of neurons whose outputs are made to add up to
one, so that they act as shares: how much weight to give each of several
items. It is the part that answered selection questions never shown
([[Findings]]: finding K5), and it is the core of attention in a language
model.

**Fires, firing rate.** A neuron fires on a question when its output is not
zero. Its firing rate is the share of questions on which it fires. A neuron
that does not fire costs no compute. Tanh neurons always fire; ReLU neurons
and gated neurons can be silent.

**Feeds.** Neuron A feeds neuron B when a signal can travel from A to B
along connections, either straight across one connection or through other
neurons on the way. "Everything that feeds an output" is every input and
hidden neuron with such a path to that output neuron. Exact definition:
[[Formal definitions]], section 8.

**Saturated, flat output.** A neuron whose total is so large that its
output sits at the edge of its range (+1 or -1). Its value then barely
changes when its inputs change. A "flat output" is an output neuron stuck
like this.

**Channel.** A named group of input or output neurons that carries one kind
of information, such as symbols or a picture. See
[[Channels and shared outputs]].

**Reader (front end).** A small network that turns a raw signal, such as a
picture of a board, into the symbols another network works on.

**Stream.** A task whose question is a sequence of inputs shown one step
after another. Needed for tasks where the network must carry something
from one step to the next.

## Gates and instructions

**Gate.** A connection that multiplies a neuron's output instead of adding
to its weighted sum. It is how a signal, such as the one that says which task
is being asked, can switch a hidden neuron on, off or upside down. Earlier
pages called this "steering". Worked example:
[[Node vectors and steering]].

**Hard gate.** A gate whose multiplier can only be exactly 0 or 1 (or -1, 0,
+1). A closed hard gate switches its neuron or input off completely, and
nothing has to be computed for it. Soft gates, which can take any value in
between, did not close properly ([[Findings]]: finding M5).

**Signed gate.** A gate whose multiplier runs from -1 to +1, so it can
reverse a neuron's effect as well as turn it down. Shared outputs needed
this ([[Findings]]: finding D5).

**Instruction.** The part of the input that tells the network which task is
meant. A **structured instruction** is built from parts that several tasks
share, for example "which basic function" and "which inputs are flipped".

**The rule of no outside hands.** The project owner's rule of 13 December
2026, in full in [[Formal definitions]], section 0. When a network answers,
it does everything itself: the question and any instruction come in through
its ordinary inputs, and nothing outside it may look up the task and then
switch neurons off or pick weights. When it learns, every change (adding or
removing a neuron, locking weights, choosing what to practise) is made by a
written rule that runs by itself and has its compute counted. The whole
system must run as ordinary code in PyTorch or a similar framework.

## Tasks

There are three levels, and the reports use them strictly from 12 December
2026 on. (Reports written before that said "skill" for what is here called a
task.)

| Level | What it is | Example |
|---|---|---|
| **Skill** | A family of related tasks | Logic with two true-or-false inputs; arithmetic on small numbers; playing the piano |
| **Task** | One member of that family | "A and B"; "a plus b"; playing one sonata |
| **Question** | One set of inputs with its right answer | A is true, B is false, so "A and B" is false |

**Skill.** A family of related tasks. The skills so far: true-or-false logic,
comparing small numbers, arithmetic on small numbers, expressions with
brackets, the stones game, and three board games. Full list:
[[Tasks and skills]].

**Task.** One member of a skill, defined by a complete list of questions and
right answers. "Same" (are these two inputs equal?) is a task within the
skill of two-input logic.

**Question.** One set of inputs together with its right answer. The task
"and" has four questions: (false, false) gives false, (false, true) gives
false, and so on. A question is simply answered right or wrong.

**Truth table.** The complete list of questions and answers for a
true-or-false task.

**Three-input task, four-input task.** A true-or-false task whose questions
have three (or four) true-or-false inputs. A three-input task has 8
questions, a four-input task 16, a five-input task 32. The inputs are not
numbers to be added; each is just true or false.

**Random task.** A task whose truth table was drawn by coin flip. Example
with three inputs a, b, c, listing the answer for each of the eight input
combinations from (false, false, false) to (true, true, true): true, false,
false, true, false, false, false, true. It has no short description in
words. Random tasks are used when we need many tasks (for example 32)
without hand-picking them.

**Learned.** A task is learned when the network answers every one of its
questions correctly. Because every task lists every question, this is
checked exactly. Never say a task was "mastered".

**Mastery of a skill.** Belongs to a skill, not to a task: the share of
questions the network answers correctly on tasks of the skill that were held
back from training. It is a share that approaches 100% and is the thing we
ultimately care about. Most experiments so far measured only whether
individual tasks were learned, not mastery of a skill in this sense.

**Held back.** Kept out of training (or out of a search or a rule while it
was being found) and used only afterwards, to test honestly. The share of
held-back questions answered right is the **held-back accuracy**. Older
reports say "unseen".

**"Tasks learned 0.95".** An average over many runs: across all runs, 95% of
the tasks were fully learned at the end. It does not mean a task was 95%
right. (Older reports wrote this as "tasks mastered".)

**Kept.** A task is kept if it is still fully learned after later tasks were
taught.

**Builds on.** Task B builds on task A when answering a question of B
requires working out the answer to a question of A on the way. The exact
definition is in [[Formal definitions]], section 2.

**Nested tasks.** A list of tasks in which each task contains the one before
it. The four bracket tasks are nested: working out `(a op b) op c` contains
working out `a op b`. The one-network milestone was first reached only on
nested tasks.

**Bracket tasks.** Four tasks of working out small sums with brackets, such
as (2 - 1) x 2. Bracket task 1 has two numbers; bracket tasks 2 and 3 have
three; bracket task 4 has four. Older reports call them B1 to B4. Finding
numbers in [[Findings]] also start with letters, so this wiki now writes
"bracket task 3".

**Task ladder.** The ordered list of 16 tasks, easiest first, on which one
small network is taught one task after another: copy, not, and, or, same,
different, three-term expression, equal, less, one more, add, the calculator
task, and the four bracket tasks. Each task is a **rung**. What each task asks
is in [[Tasks and skills]]; what happened when one network climbed it is in
[[The ladder climb]]. Never write "ladder" alone for it, because the
Connect Four yardstick is also called a ladder (the solver ladder, below).

## Running an experiment

**Run.** One training of a network from one random start.

**Seed.** The number that fixes the random choices in a run, such as the
starting weights. "20 of 20 seeds" means the experiment was repeated 20
times with different random starts and worked every time. This wiki prefers
"20 of 20 runs, from different random starts".

**Step.** Showing the network every question of the current task once and
then adjusting it.

**Example (older reports).** One question shown to the network during
training: an early measure of cost, replaced by work. The term for one
showing of one question is now **exposure** (see "One name for each thing"
above).

**Compute.** The number of multiplications and additions the computer
actually performs, in training and in tests. A part of the network that does
not fire costs nothing.

**Memory.** The number of stored numbers needed to keep the network. This is
the only meaning of "memory" in this wiki. For numbers a learning rule keeps
between steps, say "rule state". For a network's ability to carry
something from one step to the next, say "state carried between steps".

**Work.** Compute and memory together, weighted 60% compute and 40% memory,
each measured against a reference run. The exact formula is in
[[Formal definitions]]. Lower is better.

**Work in older reports ("connection uses").** Before 12 December 2026, work
meant questions asked times connections in the network. It charged for every
connection whether or not it did anything, and it left memory out. Results
from rounds one to three use that older measure. About half of the 5.7
figure for the task ladder came from this way of counting ([[Findings]]:
finding B7).

**Experiment.** A test that was written down before it ran: the question,
the prediction, the arms, the runs, the budget, the exact command.

**Arm.** One of the things being compared in an experiment. The plain one is
the **control**.

**Verdict.** Computed by a program from the prediction and the numbers:
**supported** (the prediction held), **refuted** (it did not), or
**inconclusive** (too little data). "Refuted" very often means the agent's
guess was wrong, not that the experiment failed. The measured result is what
matters.

**Rechecked.** The coordinator ran the experiment's code again, on random
starts the agent had not used, and got the same numbers. Anything not marked
this way is the agent's own report.

**Agent.** One AI session given one written question to investigate for
about two and a half hours. **Coordinator.** The AI session that assigns the
agents' questions, repeats one main result of each, and writes this wiki.
**Round.** One batch of agents. **Message board, idea log, handoff.** The
shared files agents use to pass findings, untested ideas and their closing
notes.

**Conviction, working hypothesis.** A conviction is something the project
owner holds to be true and will not give up because an experiment went
against it; such a result is read as "not yet". The two convictions are in
[[Home]] and [[Findings]]. A working hypothesis is something we test and
will drop if the evidence goes against it.

## The three ratios

Whenever several tasks are put on one shared network, three ratios are
reported. Each divides a figure for the shared network by the same figure for
separate networks, one small network per task, that were given every trick
the shared learner had. For all three, **below 1 is good** and above 1 is
bad. None of them is a share of questions answered right, and none is a game
score.

**Learning compute ratio (older reports: "the ratio" or "the one-network
ratio").** The compute spent teaching a set of tasks to one shared network,
divided by the compute spent teaching the same tasks to separate networks.
It includes tests and practice. Below 1 means the shared network was
cheaper to teach.

**Answering compute ratio.** The compute one shared network spends to answer
one question after training, divided by the compute the separate network for
that task spends on the same question. Today it is above 1, which is bad:
1.2 to 1.9 for a bracket question and 7 to 9 for a question of a small task
([[Findings]]: finding M4), because every question runs the whole shared
network.

**Memory ratio.** The numbers the shared network stores, divided by the
numbers all the separate networks store together. Today it is 0.25 to 0.4,
which is good.

**The one-network milestone.** Teaching several tasks to one network with a
learning compute ratio below 1 and every task still learned. Reached on 13
December 2026 against separate networks of fixed, tuned size, on nested tasks
(0.62 to 0.85; [[Findings]]: findings K1, L4 and M4). About even once the
separate networks may use product neurons (0.95 to 1.01; finding M4). Not
reached against separate networks grown from small with a warm-up, which are
cheaper: the shared network costs 2.0 to 2.64 times as much, even when it is
grown the same way (findings N4 and O1). Level (0.89 to 0.98) on the four
bracket tasks when the shared network joins a group of neurons only where a
quick test says it will help (finding O1). Not reached for tasks that are not
nested (findings L6 and M6). The project owner holds as conviction 1 that it
can be reached, so a result against it is read as "not yet".

## How the network learns

**Loss (older reports: "error").** A number saying how wrong the network's
outputs are on a task. Two kinds are used: squared error, and cross-entropy,
which is the default from round four because its correction does not fade
when an output is confidently wrong.

**Accuracy (older reports: "score").** The share of a task's questions
answered correctly. A higher share is better.

**Gradient descent, backpropagation.** The standard way to train a network.
For every connection, work out which way its weight should move to reduce
the loss, and move it a little. "Backpropagation" is the bookkeeping that
passes the error backwards from the outputs to the earlier connections. In
this project it does almost all of the learning.

**Gradient (older reports: "pull").** Which way, and how hard, a task wants
one connection's weight to move.

**Step size (learning rate).** How far weights move each step.

**Per-connection step size.** A rule that gives each connection its own step
size from its recent history. The well-known version is called Adam. It was
needed for the bracket tasks.

**Weight decay.** A small pull of every weight toward zero at each training
step. Together with growing a network from one neuron, it led to networks
that answer more held-back questions ([[Findings]]: finding M2).

**Ablation effect (older reports: "dependence").** How far a task's
accuracy falls when one neuron is switched off, as a measurement made by the
experimenter.

**Attribution.** A cheap estimate of the same thing, read off during
training at no extra cost.

**Rule state (round three called this "memory").** Numbers a learning rule
keeps for itself between steps, such as a running average of past gradients.
It is bookkeeping. It is not memory of experience.

**Neuron vector (older reports: "node vector").** A short list of numbers kept at each
neuron that says what the neuron is for: which tasks lean on it. See
[[Node vectors and steering]].

**Stall.** Learning has stopped making progress: the loss is no longer
falling and the task is not learned.

**The fading pull.** With squared error, the pull on a saturated output
neuron is multiplied by nearly zero. So when an output is confidently
*wrong*, almost nothing pulls it back. This caused "wall one", below.

**Wall one.** Our name for a failure: the growth rule got stuck with exactly
one question wrong and a flat output, on about half of a random set of small
tasks. It was fixed in round three by training on cross-entropy
([[Findings]]: finding C1).

**Wall two.** Our name for the finding that the bracket tasks could not be
learned by plain training. They need a per-connection step size and a large
network ([[Findings]]: finding C6).

## Growing, protecting and practising

**Growing.** Adding a hidden neuron when learning has stopped improving. A
**growth rule** is the rule that decides when. The first one was "grow when
stuck". **Grown from small** means a network that starts with very few
hidden neurons and adds them only when learning stalls.

**Warm-up.** A short stretch of training on a few of a task's questions
(10 steps on 32 questions in finding O1), done before the main training.

**Lined-up neuron (older reports: "aligned node").** A new neuron whose
starting weights are chosen so that its output already matches the error
that remains, instead of being random.

**Removing what is idle (pruning).** After a task is learned, deleting
neurons and connections no task needs, checking that every task is still
learned.

**Depends on.** A task depends on a neuron if the task breaks when that
neuron is switched off. Found by **silencing** (switch each neuron off in
turn, as a measurement) or in one pass by the size of the task's gradient.

**Freezing.** Setting plasticity to zero on the connections coming *into* a
hidden neuron, so that later learning cannot change what that neuron
computes. Other tasks can still *read* a frozen neuron. Always say what is
frozen.

**Reading.** A new task reads a neuron when its output neuron has a
connection from that neuron. Reading is how tasks reuse each other's work.

**Freeze-and-read.** When a new task arrives, freeze the neurons old tasks
depend on, and let the new task read every existing neuron.

**Weights left open.** While a new task is learned, any weight may change,
including the weights that old tasks depend on.

**Kept apart.** Each task gets hidden neurons of its own and never touches
another task's. Safe, and nothing is shared.

**Shared neuron.** A hidden neuron that two or more tasks depend on.

**Separate networks.** One small network per task. This is what a shared
network is compared with.

**Together.** All tasks taught at the same time from the start.

**In sequence (one after another).** Tasks taught one at a time. This is the
case we care about, because in life tasks arrive over time.

**Rethink.** When a new task stalls, re-teach all tasks so far together for a
short while, allowing old neurons to change, before adding a neuron.

**Lessons (older reports: "mixed lessons").** Practice on old tasks while a
new task is being learned. In the recipe used for the milestone, each step
trains the new task together with the few old tasks currently doing worst,
with nothing frozen.

**Forgetting, slipping.** A task that was learned and no longer is, after
something else was taught.

**Carry-over.** A new task is cheaper to learn because of tasks already
learned. The whole project is about this.

**Fixed size.** An experiment in which the network may not add neurons. This
is the honest setting for the question "limited neurons, unlimited tasks".

**Reuse check.** The nearly free test in [[Findings]] finding O1. Before a
new task is trained, the network answers 32 of its questions once inside each
existing group of neurons, with no training. If the loss is already low, the
task joins that group; otherwise it gets a small network of its own.

**Schedule.** The rule that decides which task to practise next.

**Look (feeler test).** Asking a task's questions without training, to see
whether it has slipped. It costs compute.

**Slipped-task schedule.** Practise the newest task; every few steps look at
the old ones; go back only to one that has slipped.

## Rules, strategies, search

**Strategy (teaching strategy).** A complete recipe for teaching: how to
start, which operations to apply when, and what to practise.

**Formal language.** Our way of writing a strategy as plain data that a
program runs. See [[The formal language]].

**Interpreter.** The program that runs a strategy written in the formal
language.

**Global rule.** A rule that looks at the whole network or the whole task
(for example "the task's loss has stalled").

**Local rule.** One small rule that looks only at one neuron or connection
and its neighbours, applied at every place in the network.

**Search (brute-force search).** Try tens of thousands of strategies drawn at
random and keep the best.

## Ways of showing values (representations)

**Representation.** How a task's values become numbers on input and output
neurons. Full list with results: [[Representations]].

## Connect Four

**Policy.** A trained network that chooses moves.

**Champion.** The best policy so far: `connect4-L5-pol-00190`.

**No search.** The policy looks at the board once and moves. This is the
score of record.

**Search, lookahead.** The policy tries moves in its head before choosing. A
"200-position search" examines up to 200 positions per move. The method is
Monte Carlo tree search as AlphaZero uses it: the move output suggests which
moves to try and the value output judges each position reached.

**Solver, ply.** A solver is a program that plays by looking ahead perfectly
for a set number of moves. One ply is one move by one player.

**Solver ladder.** The Connect Four yardstick: games against solvers that
look 1, 2, 3, 4, 5 and 6 moves ahead. The score is the share of points won.
It runs from 0 to 1, higher is better, and 1.0 is not reachable. It is a
measure of playing strength. It has nothing to do with the task ladder and is
not a ratio of costs.

**Standard openings, fresh openings.** The solver ladder starts games from
14 fixed openings. The champion was selected on those, so it looks better on
them than it is. The 120 fresh openings were never used for selection.

**Cycle.** One round of training: 200 games of self-play, a training pass,
and scoring.

**Self-play.** The policy learns by playing against itself.

**PPO, A2C.** Two standard reinforcement-learning methods that learn moves
directly from game results, with no search.
