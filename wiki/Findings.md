# 20261213 Findings

*Rewritten from start to end on 13 December 2026, at the project owner's
request. The page before the rewrite is kept at
`wiki/archive/Findings-20261213-before-rewrite.md`.*

## What this document is for

This is the record of what the project has found. It holds every result,
whether it went the way we hoped or not, so that anyone can see what is
known, how it was learned, and how far to trust it. It is the source for
any report we share.

Each finding is written to be read by itself. It says where the research
stood at the time, what we expected and why, what was done, what happened,
and what that changed. Every technical word is explained in the finding
where it is used, so you do not need the Glossary or the other findings to
follow one.

## How to read it

- **The findings are grouped into eleven parts by subject**, listed in the
  [index](#index) below. Inside a part they are in order of time, so a part
  can be read as a story.
- **Every finding has a number** such as A2 or K1. The letter says roughly
  when it was found: A to I in the first four rounds of experiments (12
  December 2026), then J, K, L, M, N, O and P for rounds five to eleven (12 to 14
  December), and Q and R for rounds twelve and thirteen (16 December). The numbers are permanent, and other documents cite them.
  Links such as [finding K1](#k1) jump to the finding.
- **Every finding has the same blocks**: a small table saying when it was
  found, how it came out and how sure we are; then *Where the research
  stood*, *Hypothesis*, *Experiment*, *Result*, *So what*, and *Records*
  (experiment identifiers and file names, for looking things up).
- **"How sure" has three grades.** *Solid*: several experiments of ten or
  more runs each, and the result was repeated by someone other than the
  agent that found it. *Fair*: one well-run experiment, or several small
  ones that agree. *Thin*: few runs, or one agent's code only.
- **A run** is one training of a network from one random starting point.
  "10 of 10 runs" means the experiment was repeated ten times from ten
  different random starts and came out the same way every time.
- **An agent** is one AI session given one written question to investigate
  for about two and a half hours. **The coordinator** is the AI session
  that writes the agents' questions and, since round four, repeats one main
  result of every agent from random starts the agent did not use.

<a id="convictions"></a>
## What we hold to be true, and what we are only testing

The project owner asked that this document separate two kinds of
statement.

### Convictions

A conviction is something the project holds to be true and will not give
up because an experiment went against it. When an experiment goes against
a conviction, the finding is marked **"Not yet"**: this way of doing it
does not work yet. The finding must then say what was in the way, and
what to try next.

**Conviction 1. Skills that share neurons will be learned faster, and
with fewer neurons, than skills that each have their own network.**
Stated by the project owner on 13 December 2026: "if multiple skills can
share the same set of neurons, we will observe faster skill mastery with a
smaller number of neurons. I so foundationally believe this that we
should continue to poke."

**Conviction 2. A network that has learned related tasks learns the next
related task with less work than a network starting from nothing.** This
is the central hypothesis the project began with.

The project owner read the convictions on 16 December 2026, agreed with
both ("I agree with the convictions!! Please keep track of our
convictions"), and added three more.

**Conviction 3. An embedding space that emerges by itself is a form of
world model, and we must encourage such spaces to emerge.** An embedding
is a list of numbers that stands for a thing, such that things with
similar meanings get similar lists. The owner's words: "Embeddings were
one key that unlocked LLMs. They are a form of a world model, that is my
conviction. Emergent embedding spaces are a form of world model, and we
need to encourage these spaces to emerge organically." The owner wants
this built up slowly, and is open to ideas from the literature on large
language models and from neuroscience (the connections between columns
of the cortex; the book *A Thousand Brains*).

**Conviction 4. Deep learning of a task is to be preferred over
memorising it.** Here "deep" means learning that lasts and that helps
later tasks, as measured by the qualities of learning in section 2a of
`wiki/Formal definitions.md`; it does not mean a network with many
layers. The owner's words: "We prefer the deep type of learning over
memorization, because we believe this is the path to being able to
rapidly master new skills, vs. having to myopically start from scratch
for each new skill."

**Conviction 5. Teach simple things first, then more complex ones.** The
owner's words: "Learn to read 'see spot run', then Plato. Not the other
way around. This is a conviction: that increasing complexity is the way
forward to transfer learning, and learning a model of the world, and that
learning a model of the world is the way to sample-efficient learning...
the snowball." So a result in which the complex task had to come first
(as in [finding P7](#p7), where four in a row helped three in a row and
not the reverse) is a "not yet" for this conviction, and is not a reason
to teach the complex task first.

**What is not a conviction.** The owner said on 16 December 2026 that the
three core ideas (a learner that picks its own next task, going back only
to a task that has slipped, adding a neuron when learning stalls) may be
replaced if a search over rules finds rules that give better, faster or
longer-lasting learning. Answering more cheaply than single-task networks
is no longer a goal for now: "Let's stop trying to find solutions to
this. I think it's impossible, or not worth doing now."

### Where the convictions stand on 16 December 2026, after round thirteen

| Conviction | What the evidence shows so far | What is still in the way |
|---|---|---|
| 1, fewer neurons | Shown. One network holds 16 tasks with about a third of the stored numbers of 16 separate networks ([finding L4](#l4)); four tasks fit in three hidden neurons ([finding A2](#a2)). These figures were counted with answer neurons picked by the program | Nothing on this half. Under the rule of no outside hands, with shared answer neurons and gates stored in the network, one network stores more than separate networks: 1.6 to 2.1 times on the bracket tasks and 6.1 times on the task ladder ([finding Q3](#q3), [finding R4](#r4)); 43% of it is the record of which neurons are on ([finding R1](#r1)) |
| 1, faster, counted in training steps | Shown for tasks that build on each other. On one shared network a later bracket task needs a fifth to a third of the steps it needs alone ([finding K1](#k1), [finding N4](#n4)) | Not shown for tasks that have little in common ([finding L6](#l6)) |
| 1, faster, counted in the compute of teaching (the arithmetic actually done while learning) | Shown against separate networks of a fixed, tuned size: 0.62 to 0.85 times ([finding L4](#l4), [finding M4](#m4)). Shown narrowly against the cheapest separate networks we know how to train, which start small and grow: when a task shares neurons only where a quick test says it will help, and skips its warm-up when it joins, teaching the four bracket tasks costs 0.85 to 0.88 times, below 1 on 30 of 30 runs ([finding O1](#o1), [finding P1](#p1)). On 16 unrelated tasks, a learner that runs its own practice and grows reached 0.58 times fixed-size separate networks, a comparison that favours it ([finding P2](#p2)) | One shared network for every task still costs 2.0 to 2.64 times the grown separate networks ([finding N4](#n4), [finding O1](#o1)). The narrow win of finding P1 uses a look-up by task name outside the network, and its separate networks were tuned a little less hard. Rebuilt as one plain PyTorch program that meets the rule of no outside hands, with no rule for when to share, the bracket tasks cost 2.1 times in measured seconds and 8.8 times by formula ([finding P4](#p4)). No compute figure before round eleven was timed in running code. With the quick test, the self-paced rules and gates set by neurons all in one program that meets the rule, every task is learned but teaching costs 1.4 to 2.5 times in seconds ([finding Q3](#q3)). Rebuilt under the rule of no outside hands, the 0.62 to 0.85 against fixed-size separate networks does not hold: 1.3 to 1.65 times in seconds and 6.7 to 66 times by formula, below 1 on 0 of 90 runs ([finding R4](#r4)). The original count charged only the inputs and answer neurons of the task in hand |
| Not a conviction: the cost to answer. On 15 December 2026 the owner ruled that answering more cheaply than separate networks is not required, because a network made for one task will always be smaller but can do only that task. What is measured from now on is the expected cost to answer, averaged over how often each task is asked, and how that cost grows as skills are added (defined in `wiki/Formal definitions.md`, section 2) | Not shown yet. A network can switch itself down to 6% of its neurons for a task with nothing reaching in from outside, and related tasks then share neurons ([finding P3](#p3)) | Answering one question costs 1.02 times separate networks with sharing by a quick test ([finding P1](#p1)), 1.13 to 1.29 times with gates set by neurons ([finding P3](#p3)), 3.34 times on the 16-task ladder ([finding P2](#p2)) and 5.5 times in the one plain program ([finding P4](#p4)). The reason found so far: a task needs about as many neurons on a shared network as it needs alone ([finding P3](#p3)) |
| 2, between exact tasks | Shown. A task that can be read off what the network already has is learned about twenty times faster ([finding B1](#b1)); a reader for a new sense gets "which is more" for free from the number tasks ([finding K6](#k6), [finding M3](#m3)); a Connect Four network trained on symbols plays almost as well from pictures, unchanged, once a picture reader is put in front of it ([finding J9](#j9)) | A new task that needs something the network does not have gets no help ([finding B2](#b2)). On 51 links of the task bank, a simpler task first helped on about one in five and gave no general gain in durability, with a learner that cannot call on the simpler task's answer ([finding Q1](#q1)) |
| 2, between games | Shown when the two games share the rule for winning: the second game is learned in about a tenth of the games, and a control rules out a mere head start ([finding O3](#o3)) | Nothing carries over when the winning rule changes, for example from three in a row to four ([finding O3](#o3)); telling the network the line length or building in a count of run length did not change that, though four in a row does help three ([finding P7](#p7)), which is why a small game gave Connect Four only a fading head start ([finding B8](#b8)). The gain is in speed, not in how good the network ends up |
| 3, embedding spaces that emerge are a world model | One sign so far: when numbers were shown as symbols, the vectors the network gave the digits came out in order of value ([finding K2](#k2)). In one network taught 37 tasks the number vectors came out in order of value (order score 0.55, against 0 for untaught vectors), and only when the tasks needed order ([finding R3](#r3)) | Not yet tested as a goal. A vector stored at every neuron did not help growth or protection in three attempts ([finding C9](#c9), [finding J2](#j2), [finding K4](#k4)); that was a different thing from an embedding that emerges. In a first test, networks made to hold a true hidden quantity did not help later tasks more ([finding Q7](#q7)); that test used one hand-picked number and one layer, not an embedding space that emerges. The space that emerged did not make later learning cheaper, and closeness in it did not predict which task informs which ([finding R3](#r3)) |
| 4, deep learning over memorising | Where one weighted sum of the inputs can express the rule, a small network grown from one neuron learns much of it: about 0.7 of held-back sums right and 0.9 of held-back comparisons ([finding M2](#m2), [finding P6](#p6)). Learning that both learns the rule and lasts was reached in 60% of runs, on four of six tasks, when later tasks leave the earlier task's answer values alone and its neurons are locked ([finding R6](#r6)) | On the calculator and the bracket tasks every network memorised ([finding P6](#p6)); 33 of 51 complex tasks were memorised in the two-arm test ([finding Q1](#q1)); and with practice stopped a network forgot three quarters of its tasks ([finding Q2](#q2)); and a method that learns shown questions in tens of exposures answered held-back questions no better ([finding Q5](#q5)). The qualities of deep learning do not rise together: the way of teaching that learned the rule best was the least durable ([finding Q7](#q7)). Both of those are outside hands for now, and no rule the network follows by itself gave deep learning in more than 7% of runs ([finding R6](#r6)) |
| 5, simple first, then complex | A task that can be read off what the network already has is learned about twenty times faster ([finding B1](#b1)); a small board first makes a larger board cost a tenth of the games ([finding O3](#o3)); on seven pairs of tasks the simpler one first cut exposures to between 0.33 and 0.68 times ([finding Q1](#q1)); when a later task may read earlier answers, the simpler task informs the complex one on 13 of 51 pairs, against 5 before ([finding R2](#r2)) | On most pairs the simpler task first gave nothing, with a learner that cannot call on the simpler task's answer ([finding Q1](#q1)). Three in a row does not help four in a row ([finding P7](#p7)). Easier tasks first did not help in seeing, three times ([finding I3](#i3), [finding K6](#k6)), with a first small gain in hearing ([finding M3](#m3)). True parts of four in a row taught first cut the positions needed for the game about fifteen times, but the parts cost three times more than they saved and the game lasted no better ([finding Q8](#q8)) |

### Working hypotheses

A working hypothesis is something we test and will drop if the evidence
goes against it. The main ones so far, and where each stands:

| Working hypothesis | Where it stands |
|---|---|
| Freezing old weights is the way to keep old tasks | Depends on the tasks. Leaving weights open wins where a new task builds on old ones; protection wins where it does not ([finding A5](#a5), [finding M6](#m6), [finding M7](#m7)) |
| A vector stored at every neuron, saying what the neuron is for, will guide growth and protection | Against, three times. Watching which neurons are active is simpler and better ([finding C9](#c9), [finding J2](#j2), [finding K4](#k4)) |
| A network can work out the structure of an instruction for itself | Against, three times; it needed a person to write the instruction ([finding D4](#d4), [finding D7](#d7), [finding J6](#j6)) |
| Making only a small part of the network active for each task will save work | Against so far. Activity fell to 4% to 6% of neurons, and in round eleven the gates were set by neurons and not by the program, but each task still needs about as many neurons as it would alone, so answering is not cheaper ([finding K4](#k4), [finding L5](#l5), [finding P3](#p3)) |
| The smallest network that fits also answers the most held-back questions | Supported where one weighted sum of the inputs can express the rule: about 0.7 of held-back sums and 0.9 of held-back comparisons right. Against where an operator must choose the arithmetic: on the calculator and the bracket tasks every network memorised, however small ([finding M2](#m2), [finding P6](#p6)) |
| The network can choose for itself what to reuse | Three attempts that chose by trying things out cost more than they saved ([finding M6](#m6), [finding N2](#n2), [finding N4](#n4)). A fourth, which looks once at how well the new task is already answered, chose sensibly at almost no cost ([finding O1](#o1)), and with one more rule made sharing narrowly cheaper ([finding P1](#p1)) |
| A cost on each extra kind of neuron will keep the number of kinds small | Against: charges of 0.5, 3 and 10 changed nothing. Offering a short menu of four kinds did ([finding P5](#p5)) |
| Small bundles of neurons, added as one unit, will be reused across many tasks | Against for bundles of two neurons: they were chosen on several tasks but made networks larger ([finding P5](#p5)). One small circuit repeated with the same weights has not been tried |
| Telling a network the length of the winning line, or building in a count of run length, will let three in a row carry over to four | Against: five designs, none carried over. Four in a row does help three ([finding P7](#p7)) |

## Words used in this document

Every finding explains its terms where it uses them. This table is here
so the meanings can be checked in one place.

| Word | Meaning |
|---|---|
| Network, neuron, hidden neuron | A network is made of neurons. A hidden neuron sits between the inputs and the answer. The size of a network is counted in hidden neurons. Older files say "node" for neuron |
| Weight | The number on a connection between two neurons. Training changes weights |
| Skill, task, question | A skill is a family of related tasks. A task is one member of the family. A question is one set of inputs with its right answer |
| Learned | A task is learned when the network answers every one of its questions correctly |
| Mastery | Belongs to a skill: the accuracy on tasks of that skill that were held back from training |
| Held back | Kept out of training and used only for testing |
| Run, seed | A run is one training from one random start. A seed is the number that fixes the random start |
| Compute | The multiplications and additions actually performed, in training and in tests |
| Memory | The number of stored numbers needed to keep the network |
| Work | Compute and memory together, weighted 60 to 40. A part of the network that is not active costs nothing |
| Separate networks | One small network per task. This is what a shared network is compared with |
| Learning compute ratio (older findings often say just "the ratio") | The compute spent teaching all the tasks to one shared network, divided by the compute spent teaching the same tasks to separate networks, one per task. Below 1 means the shared network was cheaper to teach. It is a ratio of two costs and has nothing to do with a game score |
| Answering compute ratio | The compute one shared network spends to answer one question after training, divided by the compute the separate network for that task spends on the same question. Below 1 means the shared network is cheaper to use |
| Memory ratio | The numbers the shared network stores, divided by the numbers all the separate networks store together |
| Score (Connect Four) | The share of points a game-playing network wins against programs that play perfectly a fixed number of moves ahead. It runs from 0 to 1. It is a measure of playing strength, not a ratio of costs |
| Builds on | Task B builds on task A when answering a question of B requires working out the answer to a question of A on the way. Bracket task 2, (a op b) op c, builds on bracket task 1, a op b |
| The one-network milestone | Getting that ratio below 1 with every task still learned |
| Weights left open | While a new task is learned, any weight may change, including those that old tasks depend on |
| Lessons | Practice on old tasks while a new task is being learned. Older files say "mixed lessons" |
| Freezing | Locking the weights that lead into neurons old tasks depend on, so that learning a new task cannot change them |
| Growing | Adding a hidden neuron when learning has stopped improving |
| Activation function | The curve a neuron applies to the sum of its inputs. Three are used: tanh, ReLU and sigmoid |
| Gate | A switch on a neuron: its output is multiplied by a number set by something else, such as which task is being asked. A hard gate is exactly 0 or 1 (or -1) |
| Product neuron | A neuron that multiplies two sums of its inputs, where an ordinary neuron only adds |
| Softmax group | A group of neurons whose outputs are made to add up to one, so that they act as shares of attention |
| Nested tasks | A list of tasks in which each task builds on the task before it in the list |
| Task ladder | Sixteen tasks, easiest first: copy, not, and, or, same, different, a three-term expression, equal, less, one more, add, a calculator task, and four bracket tasks |
| Bracket tasks | Four tasks of working out small sums with brackets, such as (2 - 1) x 2. Bracket task 1 has two numbers; 2 and 3 have three; 4 has four. They are nested |

<a id="index"></a>
## Index of findings

The parts are in the order below. Inside each part the findings are in order of time.

| Finding | What was found | When (UTC) | Outcome |
|---|---|---|---|
| **[Part 1. Sharing neurons between tasks](#part-1)** | | | |
| [A2](#a2) | Four tasks that can share three hidden neurons were taught one after another to exactly three hidden neurons, but only by a rule that re-teaches all tasks together before adding a neuron. | 12 December 2026, about 11:02 UTC | Supports conviction 1 |
| [B4](#b4) | One network taught the 16 tasks of the task ladder in turn kept all of them, but used 5.6 to 6.5 times the work of 16 separate networks, because every task was connected to every old neuron. | 12 December 2026, about 11:03 UTC | Not yet |
| [A1](#a1) | When tasks share hidden neurons, the network grows far more slowly than the number of tasks, and later tasks need fewer steps but not less work. | 12 December 2026, about 11:50 UTC | Supports conviction 1 |
| [A3](#a3) | Teaching tasks one after another to a shared network cost far more work than teaching them together, and the rethink that finds the smallest network cost 5.8 times the work of giving each task its own neurons. | 12 December 2026, about 11:50 UTC | Not yet |
| [A4](#a4) | Locking the weights into old neurons protected every old task, but it held the network to one task per neuron and slowed learning of a new game. | 12 December 2026, about 11:56 UTC | Mixed |
| [B5](#b5) | On the task ladder, later tasks really do run on neurons built for earlier ones. | 12 December 2026, about 20:32 UTC | Supports conviction 2 |
| [A6](#a6) | Old tasks move onto newer neurons only when all tasks are re-taught together, and then the network ends smaller. | 12 December 2026, about 21:44 UTC | Supports the hypothesis |
| [A5](#a5) | When the network may keep growing, locking weights is cheaper than leaving them open; when the size is fixed, leaving weights open kept all 32 tasks and locking did not. | 12 December 2026, about 21:58 UTC | Mixed |
| [B7](#b7) | The task ladder still cost more compute than 16 separate networks, but about half of the earlier 5.6-times figure came from the way work was counted. | 12 December 2026, about 21:49 UTC | Mixed |
| [B6](#b6) | Letting each new hidden neuron read all earlier hidden neurons halved the neurons the bracket tasks needed, but compute did not fall. | 12 December 2026, about 22:49 UTC | Supports the hypothesis |
| [J4](#j4) | One shared answer neuron, taught one task after another with open weights and lessons, kept every task but needed 10 to 40 times the compute of separate networks. | 13 December 2026, about 00:39 UTC | Mixed |
| [J7](#j7) | On the task ladder, one network taught the tasks in turn cost at best 1.6 times the compute of separate networks, because the three large bracket tasks are 99% of the compute and reuse does not shorten their training. | 13 December 2026, about 01:22 UTC | Not yet |
| [K1](#k1) | One network taught the four bracket tasks one after another used 0.71 times the compute of four separate networks, with every task learned, and the coordinator's check put the margin nearer 0.85. | 13 December 2026, about 02:55 UTC | Supports conviction 1 |
| [K4](#k4) | When neurons can be exactly silent, each task fires about 8% of a shared network's hidden neurons and watching which neurons fire identifies a task's neurons, but compute stays above separate networks and the neurons a task uses do not group by skill. | 13 December 2026: the experiments ended about 03:15 UTC, before the machine restarted at 03:27, and the agent's report was written at about 14:40 UTC | Mixed: the sparse firing was reached, and the cost part of conviction 1 was not yet |
| [L4](#l4) | One network taught all 16 tasks of the task ladder in turn used about 0.85 times the compute of 16 carefully tuned separate networks, with every task learned, a margin that was later corrected in findings M4 and N4. | 13 December 2026, about 17:33 UTC | Supports conviction 1, narrowly, against separate networks of fixed size |
| [L5](#l5) | A task can switch off 96% of a shared network before anything is computed and tasks then group by skill, but each task keeps as many neurons as it would need alone, so compute per question stays at 1.2 times that of separate networks. | 13 December 2026, about 17:39 UTC | Mixed: not yet |
| [L6](#l6) | One network taught tasks in turn was cheaper than separate networks only when each task contained the one before it; for tasks sharing inputs, an operation or nothing, it cost 2 to 49 times as much, and the cost rose as tasks were added. | 13 December 2026, about 17:46 UTC | Not yet |
| [M4](#m4) | Correction to the milestone on the whole task ladder: against separate networks made of the same kind of neuron, one network costs about 0.65 times as much, but when the separate networks may use product neurons the two are about even (0.95 to 1.01), and this was itself corrected in finding N4. | 13 December 2026, about 19:36 UTC | Mixed: a correction to [finding L4] |
| [M6](#m6) | Three ways of putting a new task on one network each win on one kind of task and no simple rule picks the right one; fresh, protected neurons keep unrelated tasks at about the cost of separate networks, however many tasks are added. | 13 December 2026, about 19:39 UTC | Mixed |
| [M7](#m7) | With weights left open, the cost of keeping old tasks right grew faster than the number of tasks because old tasks slipped again and again; the best recipe cut the bill four times and it still rises. | 13 December 2026, about 19:40 UTC | Not yet |
| [N2](#n2) | Letting a new task read old neurons through switches that cost something to leave on did not make the choice between reusing old neurons and using fresh ones, because no single cost worked for both nested and unrelated tasks. | 13 December 2026, about 20:51 UTC | Against the hypothesis that a cost on switches makes the choice |
| [N4](#n4) | A changeable copy of old neurons keeps the saving in training steps and protects old tasks but costs far too much, and against separate networks grown from small with a warm-up the shared network is not cheaper, a second correction to the milestone. | 13 December 2026, about 21:04 UTC | Mixed: a second correction to [finding K1] |
| [O1](#o1) | A shared network that starts small and grows still costs about two and a half times as much to teach as the best separate networks, but a nearly free test of whether to reuse brought sharing level with them on the bracket tasks. | 13 December 2026, about 22:55 UTC | Not yet |
| [P1](#p1) | Sharing neurons only where a quick test says to, and skipping the warm-up for a task that joins, made teaching the four bracket tasks cost about 0.86 times what separate grown networks cost: the first time sharing has been cheaper than the cheapest separate networks, though only narrowly. | 13 December 2026, about 23:45 UTC | Supports conviction 1, narrowly |
| [P3](#p3) | With nothing reaching in from outside, a network learned to switch itself down to about 6% of its neurons for each task, and related tasks came to use the same neurons, but answering a question still took 1.13 to 1.29 times the multiplications of separate networks. | 13 December 2026, about 23:53 UTC | Not yet |
| [Q3](#q3) | The three pieces that worked in round eleven now run together as one ordinary PyTorch program that meets the rule of no outside hands on nine of its ten questions and learns every task on every run, but it costs 1.4 to 2.5 times separate networks to teach in measured seconds, and the tasks it shares are half forgotten when practice stops. | 16 December 2026, about 00:50 UTC | Not yet |
| [Q6](#q6) | On one network of 128 neurons that sets its own gates, the cost to answer a question stayed level as tasks were added from 2 to 32, at about 1.2 to 1.5 times a separate network, and rules that make frequent tasks cheaper lowered the expected cost by only 3% to 6%. | 16 December 2026, about 01:27 UTC | A measurement |
| **[Part 2. Transfer: learning one task helps with a related one](#part-2)** | | | |
| [B1](#b1) | A new task that can be answered by a neuron the network already has is learned about twenty times faster and needs no new neuron. | 12 December 2026, about 00:57 UTC | Supports the hypothesis |
| [B2](#b2) | A new task that needs something the network does not have gets no help from earlier tasks, because with one layer of hidden neurons a new neuron cannot be built on top of an old one. | 12 December 2026, about 04:21 UTC | Not yet |
| [B3](#b3) | A network that had learned tic-tac-toe reached a good level on a related falling-piece game in half the training games. | 12 December 2026, about 11:53 UTC | Supports the hypothesis |
| [B8](#b8) | Learning a small game first gave Connect Four an early head start that faded, and counting the cost of the small game removed it. | 12 December 2026, about 23:03 UTC | Mixed |
| [J8](#j8) | One network can hold a small game while learning Connect Four, but holding it slowed Connect Four, and the head start is not a saving. | 13 December 2026, about 01:30 UTC | Mixed |
| [O3](#o3) | A network that has learned one small game plays a second game well before playing it at all, and learns it in about a tenth of the games, when the two games share the rule for winning; when the winning rule changes, nothing carries over. | 13 December 2026, about 23:10 UTC | Supports conviction 2, within a stated limit |
| [P7](#p7) | Nothing we tried made three in a row carry over to four in a row: telling the network the line length, repeating its detectors and giving it a layer that counts runs all left it barely above random play on the new game. | 14 December 2026, about 01:20 UTC | Not yet |
| [Q1](#q1) | Across 51 links of the task bank, teaching the simpler task first cut the exposures needed for the complex task on about one link in five and raised them on one in three, and made it more durable on only two links; the help came where the complex task is the simpler task with more items. | 16 December 2026, about 00:35 UTC | Not yet |
| [R2](#r2) | When a later task may read the answers of earlier tasks, the simpler task informed the complex task on 13 of 51 pairs, against 5 for a learner that reads nothing; the gain came where the simpler task's answer is a step inside the complex task's answer, and much of the rest of the saving was spare room. | 16 December 2026, about 02:55 UTC | Supports conviction 5 in part |
| **[Part 3. How the network learns: loss, growing, removing, kinds of neuron](#part-3)** | | | |
| [C2](#c2) | A network that adds a hidden neuron when learning stalls learns tasks that plain training cannot, and deleting the neurons and connections it did not need afterwards gave the smallest known network on 180 of 180 runs. | 12 December 2026, about 01:00 UTC | Supports the hypothesis |
| [C6](#c6) | Plain training never learned the expressions with brackets, but a per-connection step size learned all 486 questions of the hardest one with 128 hidden neurons on 5 of 5 runs. | 12 December 2026, about 04:04 UTC | Mixed |
| [C1](#c1) | A network that was stuck with one question wrong learned all 12 test tasks on 120 of 120 runs, with no neuron added, once it was trained on an error whose pull does not fade. | 12 December 2026, about 11:00 UTC | Supports the hypothesis |
| [C4](#c4) | Small tasks were learned with no error passed backwards, at less compute than any gradient rule the search tried, but only in the search agent's own fast code. | 12 December 2026, about 11:43 UTC | Supports the hypothesis |
| [C5](#c5) | One small rule applied at every neuron kept working when the network doubled in size. | 12 December 2026, about 11:46 UTC | Supports the hypothesis |
| [C3](#c3) | In tic-tac-toe the rule that adds a neuron when learning stalls ended with a network that played worse than a network of fixed size, and the cause was not found. | 12 December 2026, about 12:03 UTC | Against the hypothesis |
| [C7](#c7) | The formal language can write the standard optimisers and reproduce PyTorch's weights to rounding. | 12 December 2026, about 20:44 UTC | Supports the hypothesis |
| [C8](#c8) | One connection with a delay is enough for a network to learn a first memory task. | 12 December 2026, about 20:58 UTC | Supports the hypothesis |
| [C9](#c9) | A vector stored at every neuron, in its simplest form, did not make growth or protection of old tasks cheaper, although the record itself was accurate. | 12 December 2026, about 21:28 UTC | Against the hypothesis |
| [J1](#j1) | The round-four pieces are now in one shared network, and the round-four results reproduce on it. | 12 December 2026, about 23:44 UTC | A fact about method |
| [J2](#j2) | Recomputing the record of which neurons support a task when it is needed is as good as storing it at every neuron, and just watching which neurons are active does not work in these networks. | 13 December 2026, about 00:10 UTC | Against the hypothesis |
| [J5](#j5) | A gate set by the operators did not make the calculator and the bracket tasks smaller or cheaper. | 13 December 2026, about 00:48 UTC | Against the hypothesis |
| [K5](#k5) | A neuron that multiplies two sums halves the network on selection, the calculator task and bracket task 1, and a network given both kinds keeps only the multiplying ones. | 13 December 2026, about 15:08 UTC | Supports the hypothesis |
| [L2](#l2) | Two layers of product neurons learn the large bracket tasks with half the neurons, and a growth rule now chooses product neurons by itself. | 13 December 2026, about 17:20 UTC | Supports the hypothesis |
| [M2](#m2) | Growing a network from one neuron with weight decay, and stopping at the first size that fits, made it answer far more questions it had not seen where a rule is within reach, and where no rule is within reach no amount of squeezing helped. | 13 December 2026, about 19:20 UTC | Mixed |
| [N3](#n3) | One growth rule, offered four kinds of part and told nothing about the task, picked the right part on the selection task and the calculator, and picked the wrong one on a task where a shortcut was available. | 13 December 2026, about 20:50 UTC | Mixed |
| [O2](#o2) | The policy "add a neuron when learning stalls, then remove what is not needed" reached the smallest possible network on 360 of 360 new runs on small tasks, and we now know which of its choices matter. | 13 December 2026, about 22:55 UTC | Supports the hypothesis on small tasks |
| [P5](#p5) | Four kinds of neuron give the smallest known network on eight of nine tasks and a fifth covers the ninth, but a growth rule choosing among them did little better than ordinary neurons alone, a charge for each extra kind changed nothing, and no bundle of neurons helped. | 14 December 2026, about 01:00 UTC | Mixed |
| [P6](#p6) | On tasks that need several hidden neurons, "grow from one neuron, then remove" still ended at the smallest known network, and it raised the held-back accuracy on sums to about 0.7, but on the calculator and the bracket tasks every network only memorised. | 14 December 2026, about 01:20 UTC | Supports on size; mixed on held-back questions |
| [Q5](#q5) | A training method that uses curvature cut the showings of each question needed to learn a task from hundreds or thousands to tens, on all 30 tasks tried, but only for the questions the learner was shown; it answered held-back questions no better, so fewer exposures did not mean deeper learning. | 16 December 2026, about 01:28 UTC | Supports few exposures; against few exposures as a sign of deep learning |
| [R6](#r6) | Over 27 rules of teaching, none that the network follows by itself gave learning that both learns the rule and lasts; it appeared, in 60% of runs, only when later tasks leave the earlier task's answer values alone and the earlier task's neurons are locked. | 16 December 2026, about 03:45 UTC | Supports conviction 4 as reachable, with two outside hands |
| **[Part 4. Telling the network which task is being asked](#part-4)** | | | |
| [D2](#d2) | Writing true and false as +1 and -1 let a network learn faster and with fewer neurons than writing them as 1 and 0. | 12 December 2026, about 00:58 UTC | Supports the hypothesis |
| [D4](#d4) | A description of each task learned by the network placed similar tasks close together but did not let the network find the description of a new task, and one shared answer neuron with a task signal lost to one answer neuron per task. | 12 December 2026, about 03:40 UTC | Against the hypothesis |
| [D3](#d3) | No single way of writing a small whole number was best: the way that carried "equal" to numbers never taught built the largest network and could not learn the stones game. | 12 December 2026, about 11:06 UTC | Mixed |
| [D1](#d1) | Every time the way a task is shown to the network was varied, the result changed, often several-fold. | 12 December 2026, about 11:48 UTC | Supports the hypothesis |
| [D5](#d5) | One shared answer neuron can serve many tasks, provided the task can flip the sign of each hidden neuron. | 12 December 2026, about 21:10 UTC | Supports conviction 1 |
| [D7](#d7) | A free label for each task, learned from experience, gave the network no way to answer a task it had not been trained on. | 12 December 2026, about 21:21 UTC | Against the hypothesis |
| [D6](#d6) | A network answered 83 to 86% of the questions of tasks it had never been trained on, when each task was named by an instruction built from shared parts. | 12 December 2026, about 21:31 UTC | Supports the hypothesis |
| [J6](#j6) | A network answered tasks it was never trained on at 0.99 accuracy when the instruction was written for it, but it could not learn that instruction itself, and writing the offset of a number task as one signed number instead of six on-or-off neurons lifted accuracy from 0.75 to 0.94 when the instruction was given as extra inputs. | 13 December 2026, about 00:56 UTC | Mixed |
| [Q4](#q4) | A network chose for itself which form of output to answer on, with an evaluator that knew only which forms were acceptable: it learned all 11 taught tasks on 6 of 9 runs and picked an acceptable form for tasks it was never taught, but that choice followed the words of the instruction and the values for untaught tasks were mostly wrong. | 16 December 2026, about 00:48 UTC | Supports, at small scale |
| [R5](#r5) | Three output channels, one for each kind of answer (a quantity, a yes or no, a choice), with 14 answer neurons in all, served 37 tasks and a board game on one network, and in every run the network itself put every taught question on the right channel. | 16 December 2026, about 03:30 UTC | Supports, with a formal scheme proposed |
| **[Part 5. What to practise, and when](#part-5)** | | | |
| [E1](#e1) | Going back to practise only a task that has slipped learned as many tasks as practising everything, for about a fifth of the compute. | 12 December 2026, about 11:16 UTC | Supports the hypothesis |
| [E2](#e2) | Testing old tasks costs compute and should be done rarely. | 12 December 2026, about 11:16 UTC | Supports the hypothesis |
| [E3](#e3) | Ranking strategies on compute alone already favoured reuse of old neurons. | 12 December 2026, about 11:43 UTC | Supports the hypothesis |
| [K3](#k3) | A learner that chose its own next task learned the 16 tasks of the task ladder for less compute than a fixed order, and most of the saving came from skipping tasks already learned. | 13 December 2026, about 03:12 UTC | Mixed |
| [P2](#p2) | One learner that runs all of its own practice by five written rules learned the 16-task ladder with about 0.7 times the work of learners whose practice is laid out, and 16 unrelated tasks with about 0.6 times the work of separate networks, but it was no better than the round-six chooser and does not make answering cheaper. | 13 December 2026, about 23:50 UTC | Supports the core ideas together; not yet for answering |
| [Q2](#q2) | Showing a network tasks it has already learned does make it forget them less: every 25 steps cut slips from 88 to about 20 on the task ladder and raised durability from 0.79 to 0.90, and spacing the showings out got most of that for less; of the self-paced learner's hand-set numbers, only the step size and the stall window changed the cost much. | 16 December 2026, about 00:40 UTC | Supports the hypothesis |
| **[Part 6. Searching for rules](#part-6)** | | | |
| [F1](#f1) | A blind search over teaching strategies found rules that worked on tasks it never saw and rediscovered the hand-written ideas. | 12 December 2026, about 02:37 UTC | Supports the hypothesis |
| [F2](#f2) | Search tied the best hand-written rule on tasks learned, and did not beat it. | 12 December 2026, about 04:44 UTC | Against the hypothesis |
| [F3](#f3) | A search finds whatever the score rewards, and a ranking made from one run is mostly luck. | 12 December 2026, about 11:43 UTC | A fact about method |
| [R8](#r8) | A search over the learner's rules found rules that learn a set of tasks in 0.40 to 0.52 times the exposures of the best hand-written rules and keep more of what was learned, at 1.24 times the compute and about twice the neurons; the found rules replaced "go back only to what slipped" with regular showings again. | 16 December 2026, about 03:50 UTC | Supports finding rules by search |
| **[Part 7. Senses: seeing and hearing](#part-7)** | | | |
| [I1](#i1) | The Connect Four policy plays as well from a picture of the board as from symbols. | 12 December 2026, about 21:45 UTC | Supports the hypothesis |
| [I2](#i2) | The reader breaks when the board moves by half a cell, and learning to play straight from pictures is far worse. | 12 December 2026, about 22:45 UTC for the reading tests | Supports the hypothesis |
| [I3](#i3) | Teaching edges and discs first did not make the board cheaper to read, but the first test was weak. | 12 December 2026, about 22:45 UTC | Not yet |
| [J9](#j9) | A reader that first finds the board reads it anywhere; a seeing skill was joined to a symbol skill with no new labels; a curriculum of easy patch tasks again did not help. | 13 December 2026, about 01:20 UTC | Mixed |
| [K6](#k6) | Counting from pictures joins the number tasks with no new labels, a meaning is partly shared across channels, and easier seeing tasks first did not help, for the third time. | 13 December 2026, about 15:20 UTC | Mixed |
| [L3](#l3) | A count never shown can be given once the answer is a single number, and a shape-and-colour pair never shown can be named once the shape reader cannot see colour. | 13 December 2026, about 17:27 UTC | Supports the hypothesis |
| [M3](#m3) | A first ladder of hearing tasks is learned from sound made by code, counting beeps and judging speed join the number tasks with no labelled pairs, and for the first time easier tasks first made a harder task quicker to learn. | 13 December 2026, about 19:27 UTC | Supports the hypothesis |
| [M5](#m5) | A hard gate lets a network discover for itself which inputs its shape output should ignore, and it then names shape-and-colour pairs never shown; binding two unseen pairs in one picture works once both the locator and the colour reader are kept apart. | 13 December 2026, about 19:36 UTC | Supports the hypothesis, partly found and partly designed |
| **[Part 8. Toward language](#part-8)** | | | |
| [K2](#k2) | Shown as symbols, the number tasks reuse the neurons built from numbers, and the symbols' vectors take on the order of the numbers, but only where the task needs order. | 13 December 2026, about 02:55 UTC | Supports the hypothesis |
| [L1](#l1) | One network can learn a small language of arithmetic, but it does so by memorising and costs 5 to 10 times as much compute as separate networks, and only "add" before "subtract" carried anything over. | 13 December 2026, about 16:50 UTC | Not yet |
| [M1](#m1) | One network learns the small language of arithmetic by reading one symbol at a time; a short window of recent symbols costs almost nothing extra, and memory kept in hidden neurons costs five to seven times more. | 13 December 2026, about 18:55 UTC | Supports the hypothesis |
| [N1](#n1) | Attention over the recent symbols does not let the network answer longer sums it was never shown, but given a few examples of longer sums it picks them up about three times better than a network without attention. | 13 December 2026, about 20:31 UTC | Mixed |
| [R3](#r3) | In one network taught 37 tasks, the vectors it learned for the numbers 0 to 7 came out in order of value, and only when the tasks needed order; but learned vectors did not make learning faster, their closeness did not predict which task informs which, and the shared network cost more than separate networks. | 16 December 2026, about 03:20 UTC | Supports conviction 3 in one respect |
| **[Part 9. A model of the world](#part-9)** | | | |
| [N5](#n5) | A small network learns to predict a tiny physical world, and a learner that plans inside that prediction needs about twenty times fewer attempts in the real world than one that learns by trial and error; new tasks in the same world then need almost no attempts at all. | 13 December 2026, about 21:08 UTC | Supports the hypothesis |
| [Q7](#q7) | In the first test of the owner's hypothesis, networks that held more of the true quantity behind a task did not help later tasks more or last longer, and the qualities of learning did not rise together: the way of teaching that learned the rule best was the least durable. | 16 December 2026, about 01:50 UTC | Not yet |
| **[Part 10. Connect Four and other games](#part-10)** | | | |
| [G1](#g1) | The best Connect Four policy scores 0.705 on the openings it was chosen on and 0.600 on openings it never saw, and it loses the true result of the game in about one important position in four. | 12 December 2026, 01:49 UTC | Against the hypothesis |
| [G2](#g2) | Letting the policy think before each move raises the champion's score from 0.705 to 0.833, and the training loop was made 2.6 times faster with identical results. | 12 December 2026, 02:21 UTC | Supports the hypothesis |
| [G5](#g5) | Three smaller ideas did not pay off: random opening moves, outputs that keep the board's shape, and plain training on a second game. | 12 December 2026: random openings at 10:29 UTC, tic-tac-toe forgetting at 11:56 UTC, board-shaped outputs at 12:40 UTC | Against the hypothesis |
| [G4](#g4) | Learning moves straight from wins and losses, with no search, was slow to start and was ahead of the search-trained recipe after four hours of processor time. | 12 December 2026, 12:46 UTC for the one-hour marks | Mixed |
| [G3](#g3) | A network started from random weights reached about the champion's strength in roughly ten hours, with a network nine times smaller doing as well. | 12 December 2026, about 20:30 UTC | Supports the hypothesis |
| [J3](#j3) | The Connect Four champion fires only 12.6% of its neurons on a given position, and a network with one ninth of its weights plays as well. | 13 December 2026, about 00:19 UTC | Supports the hypothesis |
| [K7](#k7) | At 3,000 games no Connect Four design choice could be told apart from the spread between four runs of the same design. | 13 December 2026, 15:20 UTC | A fact about method |
| [L7](#l7) | With four runs per design, drawing the move at random for only 4 moves looks a little better at 3,000 games but not beyond chance, and the edge is gone at 6,000. | 13 December 2026, 17:47 UTC | A fact about method |
| [Q8](#q8) | Connect Four is not yet mastered by the owner's definition (with no thinking ahead the champion ties a perfect player looking 6 moves ahead and loses to one looking 8); true parts of four in a row taught first cut the games needed about fifteen times but cost more than they saved; one network choosing among four games was slower than four separate networks. | 16 December 2026, about 02:00 UTC | Not yet |
| [R7](#r7) | Going back to learned games at growing intervals let one network hold four small games at once, but did not make learning them faster than four separate networks; among general rules for self-play, starting games from a few random moves helped, and two others hurt. | 16 December 2026, about 03:45 UTC | Mixed |
| [R9](#r9) | With one look and no search, the Connect Four champion plays like a perfect player that looks about 6 to 7 single moves ahead; teaching it only the wins and losses that a deeper search can prove brought it level with the player that looks 8 single moves ahead, and copying everything the deeper search prefers made it worse. | 16 December 2026, about 04:20 UTC | Not yet |
| **[Part 11. How we work](#part-11)** | | | |
| [H1](#h1) | Writing a rule in the formal language catches mistakes: an ordering slip made up about 84% of the damage from plain training reported in round one. | 12 December 2026, 03:06 UTC | A fact about method |
| [H2](#h2) | Several early headline numbers were overstated and had to be corrected. | 12 December 2026, 03:06 to 11:16 UTC | A fact about method |
| [H3](#h3) | Much of the evidence is still thin. | 12 December 2026, round three | A fact about method |
| [P4](#p4) | An audit against the rule of no outside hands found that 20 of 85 findings break it when the network answers, that no compute figure had ever been timed in running code, and that three of four main results did not carry over when rebuilt as one plain PyTorch program. | 14 December 2026, about 00:28 UTC | A fact about method; not yet for conviction 1 in strict form |
| [R1](#r1) | On real hardware our way of switching neurons off costs about twice the time of not switching at all at our present sizes, and starts to pay only from a width of about 256 neurons; what is costly is how we coded it, not the idea. | 16 December 2026, about 02:30 UTC | A measurement, with a design |
| [R4](#r4) | Six older headline findings were rebuilt in the one program that meets the rule of no outside hands: none held in full, the two that said one network is cheaper to teach than separate networks did not hold at all, and the other four held in part. | 16 December 2026, about 03:25 UTC | A correction to the milestone |

<a id="part-1"></a>
## Part 1. Sharing neurons between tasks

This part is about the project owner's first conviction ([conviction 1](#convictions), stated on 13 December 2026): if several skills share one set of neurons, the skills will be learned faster, and with fewer neurons, than if each skill had its own network. A skill is a family of related tasks, a task is one member of the family, and a question is one set of inputs with its right answer. This first half covers rounds one to five (12 and 13 December 2026), when we asked whether one network can hold many tasks taught one after another, and what that costs in neurons and in compute (the multiplications and additions actually performed). So far the answer is split. One network can hold many tasks, and it needs far fewer neurons than one network per task, but until the end of round five it spent more compute than separate networks, and the round-five findings [J4](#j4) and [J7](#j7) say why. The second half of this part, from [finding K1](#k1) on, is the story of the one-network milestone: where it was reached, and the two corrections ([finding M4](#m4) and [finding N4](#n4)) that say against which separate networks it holds. The second half of the part ([findings K1, L4, L6, M4 and N4](#k1)) shows the milestone reached when each task contains the one before it, and shows that it is not reached for other kinds of related tasks. Read [A2](#a2), [A5](#a5), [B4](#b4) and [J7](#j7) first.

The two convictions are: **conviction 1** (above) and **conviction 2**, the project's central hypothesis that a network that has learned related tasks learns the next related task with less work than a network starting from nothing. An experiment that goes against a conviction is read as "this way of doing it does not work yet", not as "the idea is wrong". Everything else is a working hypothesis that we will drop if the evidence goes against it.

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

**Hypothesis.** We expected one network to hold the whole task ladder, and to need less work than 16 separate networks, because later tasks could use neurons built for earlier ones. This expectation is conviction 1 and conviction 2 applied to the task ladder, and it rested on the protection that freezing gave in [finding A4](#a4).

**Experiment.** One network started with no hidden neurons and learned the tasks in order. A task's weights were trained by gradient descent (the standard method of adjusting weights to lower the loss). When a task stopped improving, a hidden neuron was added. When a task was learned (every one of its questions answered correctly), the weights leading into every hidden neuron were frozen. Each new task got its own answer neurons, connected to the inputs and to every hidden neuron so far. After each task, every earlier task was tested again. The run was repeated for three ways of showing numbers to the network (one neuron per value, one neuron holding the size, and binary digits), three runs each, and each was compared with 16 separate networks, one per task. Work is compute and memory together; here it was counted as the number of connections used by every question.

**Result.**

| Number code | Tasks still learned at the end | Hidden neurons, one network | Hidden neurons, 16 separate networks added up | Work of one network divided by work of 16 separate networks |
|---|---|---|---|---|
| One neuron per value | 16 of 16 on 3 of 3 runs | 216 to 246 | 298 to 310 | about 5.7 |
| Binary digits | 16 of 16 on 3 of 3 runs | 219 to 237 | 270 to 333 | about 5.6 |
| One neuron holding the size | 16 of 16 on 3 of 3 runs | 490 to 527 | 433 to 449 | about 6.5 |

Carry-over showed on one task. The first bracket task asks the same questions as the calculator task with smaller numbers. It needed 0 new hidden neurons and 123 to 188 training steps in the climb, against 4 to 9 new neurons and 1,700 to 2,900 steps from nothing (one neuron per value and binary digits). With the size code it needed 0 new neurons but no fewer steps.

**So what.** Holding many tasks on one network is shown. Getting cheaper with each task is not, and the cause was the cost of connecting every new task to every old neuron, as [finding B7](#b7) and [finding J7](#j7) then showed. This is "not yet" for conviction 1, not a failure of it. The whole task ladder on one network was later taught for less compute than separate networks of a fixed size by [finding L4](#l4). The two corrections to that figure are in [finding M4](#m4) and [finding N4](#n4).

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

**Experiment.** One network learned 32 tasks one after another (random tables of 32 questions each on five inputs, 10 runs). Old tasks were either frozen, or left open and kept right by review or by lessons (the new task plus the two old tasks with the lowest accuracy at the last test). It was done twice: letting the network add hidden neurons whenever the count of wrong questions stopped falling for 50 steps, and with its size fixed at what teaching all tasks together had needed (11 hidden neurons).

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

**Result.** The ratio of the climb's work to 16 separate networks was 5.6 under round three's count, 3.7 counting only non-zero connections, 2.7 (range 2.1 to 3.2) counting only the path of the asked task, and 1.6 when unneeded earlier neurons are also switched off. The climb uses 220 hidden neurons against 322, and stores 1.14 times as many numbers. Saving frozen outputs cut 2.67 to 2.35. No task on the task ladder is a point after which the climb as a whole becomes cheaper.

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
### Finding J4. One shared answer neuron, taught one task after another with open weights and lessons, kept every task but needed 10 to 40 times the compute of separate networks.

| | |
|---|---|
| **When** | 13 December 2026, about 00:39 UTC; round five |
| **Outcome** | Mixed |
| **How sure** | Solid that every task is kept, because it held on 10 of 10 runs and in the coordinator's repeat. Fair for the compute figures, which rest on the agent's own count, tiny tasks, and hidden neurons that read only the inputs. |

**Where the research stood.** [Finding A5](#a5) said leaving weights open wins at a fixed size. Round five aimed to put round four's pieces into one learner and to hold it against separate networks.

**Hypothesis.** We expected the combined learner to keep every task and to use less memory than 32 separate networks. We did not expect it to be cheaper in compute on tasks this small. It rested on [finding A5](#a5).

**Experiment.** The agent `combine` built a learner with one answer neuron shared by every task, a gate (a switch that multiplies a neuron's output by a number set by the task, here between -1 and +1), open weights, and lessons (the new task plus the two weakest old tasks). The size was fixed at what teaching all tasks together needs. Tasks were truth tables on five true-or-false inputs, either random or related (each built from earlier ones by one logic step), with 8, 16, 32 and 64 tasks, ten runs per setting. The agent compared it with no lessons, with freezing, and with 32 separate networks.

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

**So what.** Keeping every task on one shared answer neuron is now solid, and the memory half of conviction 1 shows (0.4 times the stored numbers). The one-network milestone is not reached: lessons re-teach old tasks at every step, and these tasks are tiny, so a separate network for each is nearly free. A penalty on gates did not make firing sparser, and each task used most of the neurons (21.3 of 27 on random tasks). [Finding J7](#j7) put the same question to the real ladder.

**Records.** `cmb001` to `cmb005`; `growing_networks/work/combine/` (`verify.py` reproduces the saved numbers); `swarm/agents/combine/handoff.md`.

<a id="j7"></a>
### Finding J7. On the task ladder, one network taught the tasks in turn cost at best 1.6 times the compute of separate networks, because the three large bracket tasks are 99% of the compute and reuse does not shorten their training.

| | |
|---|---|
| **When** | 13 December 2026, about 01:22 UTC; round five |
| **Outcome** | Not yet (conviction 1) |
| **How sure** | Firm that no rule here gets below 1. The order of the rules between 1.4 and 2.0 is not reliable. |

**Where the research stood.** [Finding B6](#b6) halved the neurons but not the compute, and [finding B7](#b7) put the cost in each task reading every old neuron. We asked the milestone question directly.

**Hypothesis.** If each task touches only the neurons it needs, one network on the task ladder will cost less compute than 16 separate networks. This rested on [finding B7](#b7).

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

### The one-network milestone

The one-network milestone is the first test we can run of conviction 1 (that skills sharing one set of neurons are learned faster, and with fewer neurons, than skills that each have a network of their own): one network taught several tasks one after another must use less compute (the multiplications and additions done in training and in tests) than a separate small network for each task, with every task still answered correctly. It is measured by the learning compute ratio of the shared network's compute to the separate networks' compute, so a ratio below 1 means that the shared network was cheaper. The ten findings below follow the milestone in time: it was reached on four nested bracket tasks ([finding K1](#k1)) and on the whole 16-task ladder ([finding L4](#l4)) against separate networks of fixed size, it was found to hold only when each task contains the one before ([finding L6](#l6), [finding M7](#m7)), and it was then corrected twice, to "about even" once the separate networks may use product neurons ([finding M4](#m4)) and to "not reached" once the separate networks are grown from small with a short warm-up ([finding N4](#n4)).

<a id="k1"></a>
### Finding K1. One network taught the four bracket tasks one after another used 0.71 times the compute of four separate networks, with every task learned, and the coordinator's check put the margin nearer 0.85.

| | |
|---|---|
| **When** | 13 December 2026, about 02:55 UTC (the agent's report; the coordinator's check was in the record by 03:11 UTC); round six |
| **Outcome** | Supports conviction 1 |
| **How sure** | Fair: the learning compute ratio was below 1 in 20 of 20 runs on two sets of random starts, but the coordinator's check with each side at its own best learning rate gave 0.85 with 3 runs in 10 above 1, and [finding M4](#m4) and [finding N4](#n4) later showed that the answer depends on how cheaply the separate networks are trained. |

**Where the research stood.** Until this point the whole 16-task ladder had cost more on one network than on separate networks. Round five's learner, which locked old neurons and added new ones, cost 1.6 to 2.2 times as much ([finding J7](#j7)), because reusing old neurons saved neurons but not training steps, and steps are what cost compute. A larger network that chose its own next task had come down to about 1.03 times ([finding K3](#k3)). [Finding J7](#j7) had named the next step: try the smallest slice of the task ladder, the four bracket tasks, with weights left open.

**Hypothesis.** If any weight may change while a new bracket task is learned (this is called leaving weights open), an earlier bracket task can shorten the training of a later one, and since the three large bracket tasks are 99% of the task ladder's compute ([finding J7](#j7)), one network should cost less than four separate ones. This rested on the earlier measurement that bracket task 3 took 362 training steps after bracket tasks 1 and 2, against 1,300 alone ([finding J5](#j5)).

**Experiment.** A bracket task is the work of evaluating an expression with brackets; bracket tasks 1 to 4 are nested, meaning each contains the one before. They have 27, 243, 486 and 432 questions (a question is one set of inputs with its right answer). A network is made of neurons, and a hidden neuron sits between the inputs and the answer; the network had two hidden layers of tanh neurons (tanh is the S-shaped curve each neuron applies to the sum of its inputs, called its activation function), was trained with cross-entropy (a loss that is small when the answers are right and confident) and Adam (a standard rule for changing the weights, the numbers on the connections), and had at most 8,000 training steps per stage. One network was taught bracket task 1, then 2, 3 and 4. Each step trained the new task together with the two earlier tasks that had done worst at the last test (these are called lessons), and every task was tested every 10 steps. The comparison was four separate networks, one fresh network per task. Compute counted every multiplication and addition in training, lessons, tests and failed attempts, on one count for both sides. The size of each side was chosen the same way: sizes from 4 to 96 hidden neurons were tried on ten runs (a run is one training from one random start, fixed by a number called the seed), and the size with the lowest median compute was kept. The cheapest separate networks had 12, 44, 56 and 64 hidden neurons, and the shared network had 44. The coordinator (the AI session that briefs the agents and repeats one main result of each from random starts the agent did not use) then re-ran the comparison and tried other learning rates (the size of each weight change per step).

**Result.** Each number below is the compute of the one network divided by the compute of the four separate networks, as a median over ten runs with the range in brackets. All four tasks were answered correctly on every question in every run.

| Comparison | Ratio, one network over four separate networks |
|---|---|
| Agent, ten runs | 0.71 (0.59 to 0.90) |
| Agent, ten other runs | 0.74 (0.66 to 0.95) |
| Coordinator, ten runs from random starts the agent did not use | 0.73 (0.47 to 0.90) |
| Coordinator, each side at its own best learning rate | 0.85, below 1 on 7 of 10 runs |
| The same, with lessons given only to tasks that have slipped | 0.78, below 1 on 8 of 10 runs |

The agent had used one learning rate, 0.03, for both sides. The coordinator found that the separate networks are cheaper at 0.1 (2.61 thousand million operations, against 3.48 at 0.03) and the one network is cheapest at 0.05 (2.23 thousand million). That is why the learning compute ratio fell from 0.71 to 0.85. The one network stores 2,168 weights against 8,739 for the four separate networks (0.25 times).

The agent (the AI session given this question) also ran controls, each on ten runs:

- **Order.** Teaching in the reversed order (bracket task 4 first) cost 1.42 times the separate networks (range 1.13 to 1.87). Teaching all four together from the start cost 2.32 times.
- **Size is not the reason.** Four separate networks, each of the shared network's size, cost 3.31 thousand million operations, the same as the cheapest separate networks (3.11).
- **Room is needed.** A shared network of 24 hidden neurons cost 4.3 times the separate networks.
- **It is reuse of real earlier tasks.** After bracket tasks 1 to 3 learned together with their real answers, bracket task 4 took 263 steps. After the same tasks learned with shuffled answers it took 1,013 steps, slower than a fresh network (500 steps).
- **Lessons are 42% of the one network's bill.** Giving lessons only when a test shows that an old task has slipped (is no longer answered correctly) lowered the learning compute ratio from 0.71 to 0.58 (0.47 to 0.84).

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

**Experiment.** One shared network with one shared answer neuron was given 32 tasks on six true-or-false inputs. The task was named to the network by a one-hot instruction (a list of numbers with a 1 for the task being asked). The tasks were either three skills of logic and arithmetic that read different inputs (logic on the first three inputs, logic on the last three, arithmetic on all) or 32 random tables of answers. Five kinds of hidden neuron were compared, on ten runs each: tanh; ReLU (a neuron whose output is zero when its sum is below zero, so it can be silent); ReLU with a small penalty on activity; a hard gate per task (a switch, exactly 0 or 1, that multiplies the neuron's output, set per task) on tanh neurons; and ReLU with the gate and the penalty together. A neuron "fires" when its output is not zero. The comparison was separate networks of the smallest hidden size that learns each task. Three experiments were run: the ways to be silent; whether watching works (ten runs, on the last kind of neuron); and teaching the 32 tasks one after another (ten runs, 48 hidden neurons). After the restart a second agent repeated one headline of each experiment, and the coordinator repeated two on other seeds. In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

**Result.** All 32 tasks were learned on 10 of 10 runs for every kind of neuron on the three-skill set.

| Kind of hidden neuron | Share of hidden neurons firing on a question, three-skill set | Hidden neurons used |
|---|---|---|
| tanh | 99% | 16 |
| ReLU | 48% | 16 |
| ReLU with the activity penalty | 10% | 32 |
| Hard gate per task, on tanh neurons | 90% | 16 |
| ReLU, gate and activity penalty together | 8% (5% on random tables) | 24 (64 on random tables) |

On random tables ReLU with the penalty alone learned all 32 tasks in only 7 of 10 runs. The coordinator's rerun of the last row from three other random starts gave 6.4%, 6.8% and 9.7%, with all 32 tasks learned. The second agent's two repeat runs gave 6.9% and 4.6%, but all tasks were learned in only 1 of 2 runs on random tables.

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

**Where the research stood.** [Finding K1](#k1) had reached the milestone on the four bracket tasks only. The task ladder is 16 tasks, easiest first: copy, not, and, or, same, different, a three-term expression, equal, less, one more, add, a calculator task, and the four bracket tasks. Its other twelve tasks are tiny, so the question was whether the bracket result carried over to the whole task ladder. The coordinator had put the task ladder near 1.03 with a larger network ([finding K3](#k3)).

**Hypothesis.** The ladder's compute is almost all in bracket tasks 2 to 4 ([finding J7](#j7)), so the bracket saving of [finding K1](#k1) should carry over to all 16 tasks, giving a ratio below 1.

**Experiment.** One network was taught the 16 tasks in easy-to-hard order with weights left open, and a task already learned was not trained again. An earlier task received a lesson (practice while the new task is learned) only when a test showed that it had slipped, meaning it was no longer answered correctly. The other side was 16 separate networks, one per task. Compute counted every multiplication and addition, in training, lessons, tests and failed attempts, on one count for both sides. The separate side was made as cheap as it honestly could be: for each task alone the agent tried one and two hidden layers, sizes from 2 to 128 hidden neurons and learning rates from 0.01 to 0.3, and took the cheapest setting that learned the task on 3 tuning runs and 20 further runs. That tuning cut the separate bill to 0.73 of an untuned recipe. The best sizes and rates lay inside the ranges tried (the coordinator checked). The shared side was tuned over 6 sizes and 4 rates on three runs and came out as one hidden layer of 64 neurons with one group of answer neurons shared by the four bracket tasks. In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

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

**So what.** The milestone was reached on all 16 tasks: learning one task after another on one network cost less than learning each alone, with nothing forgotten and about a third of the memory. The learning compute ratio on this task ladder has moved from 5.7 (round three, [finding B4](#b4)) to 2.2 (round five, [finding J7](#j7)), 1.03 (round six, [finding K3](#k3)) and 0.85. What moved it was leaving weights open, teaching in order, giving the network room, not retraining what is known, and sharing answer neurons. The saving comes almost wholly from the nested bracket tasks, and whether it holds for tasks that are not nested was the next question ([finding L6](#l6)). **Correction:** [finding M4](#m4) found that the like-for-like ratio is better (0.62 to 0.68) but that separate networks allowed product neurons come out about even, and [finding N4](#n4) found that separate networks grown from small with a warm-up are cheaper than the shared network.

**Records.** `l16-001-separate-bill-tuned`, `l16-002-ladder-ratio`, `l16-003-which-part-matters`, `l16-004-product-neurons`; scripts under `growing_networks/work/ladder16/` (`final.py`, `sweep_sep.py`, `sweep_shared.py`, `verify.py`); handoff `swarm/agents/ladder16/handoff.md`.

<a id="l5"></a>
### Finding L5. A task can switch off 96% of a shared network before anything is computed and tasks then group by skill, but each task keeps as many neurons as it would need alone, so compute per question stays at 1.2 times that of separate networks.

| | |
|---|---|
| **When** | 13 December 2026, about 17:39 UTC; round seven |
| **Outcome** | Mixed: not yet (conviction 1) for compute per question, supports the hypothesis for gating and for grouping by skill |
| **How sure** | Solid that gates close to about 4% with every task right (13 runs). Fair that compute per question stays above separate networks (12 runs, none below 1). The training figure that counts the separate side's size search (0.60) depends on how wide that search was, and the best shared size, 256 hidden neurons, was the largest tried. |

**Where the research stood.** [Finding K4](#k4) showed that sparse firing is easy to get, but a silent ReLU neuron still costs the sum that found it silent, so compute per question did not fall. [Finding L4](#l4) had reached the milestone on the whole task ladder, but every hidden neuron still computed on every question. In [finding K4](#k4) the tasks were so small that separate networks cost almost nothing, so this round used larger tasks.

**Hypothesis.** A hard gate decided before a neuron's sum is computed makes a closed neuron cost nothing, so compute per question could fall below that of separate networks ([finding K4](#k4)), and tasks that need different features should use different neurons.

**Experiment.** The agent built 24 harder tasks on eight input bits, read as two four-bit numbers. There were three skills of eight tasks each: whether a product of the two numbers, taken modulo a number, is at least a threshold; the same for the sum; and whether an odd number of six or seven chosen bits is on. Alone, each task needs a median of 7 hidden neurons, so separate networks are no longer almost free. The shared network had one hidden layer of up to 256 tanh neurons. Each task had its own bias on each neuron, its own outgoing weight and a hard 0-or-1 gate per neuron, and a neuron whose gate is closed for the task is never computed. The gates were closed by prune-and-retrain: close the 20% least useful open gates of every task, retrain for up to 1,500 steps, reopen the gates of any task that has become wrong, and repeat. Compute counted multiplications on one count for both sides. The final test used ten runs from random starts not used for tuning. The agent also tried a gate computed from a description of the task, and teaching the tasks one after another. In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

**Result.** All 24 tasks were learned on every run, on both sides.

| Measure | One shared network of 256 hidden neurons against 24 separate networks |
|---|---|
| Share of the shared network that a task leaves open | about 4% (a median of 9.2 neurons) |
| Multiplications per question, shared over separate | 1.23 (range 1.10 to 1.35), below 1 on 0 of 10 runs |
| The same, the coordinator's two reruns from other random starts | 1.09 and 1.17 |
| Training compute, final runs only | 7.2 times |
| Training compute, if the search for each separate network's size is counted | 0.60 times |
| Open neurons shared by two tasks of one skill, and of different skills | 3.9%, and 0.6% |

- **Why it stops just above 1.** After pruning, each task keeps about as many neurons (9.2) as its own separate network has (7.5), and each costs the same. The 24 tasks use 145 of the 256 neurons, about 1.4 tasks per neuron. Tasks are not sharing neurons, they are each renting their own.
- **Neurons now group by skill**, with no extra pressure: tasks of one skill overlap six times more than tasks of different skills, where [finding K4](#k4) had 27% against 20%. The overlap is still small in absolute terms.
- **A gate computed from a description of the task** kept the trained tasks right but did not answer tasks held back from training (a held-back task is kept out of training and used only for testing): 0 of 6 were fully right, with accuracy 0.62 to 0.67, below copying the nearest trained task (0.71 to 0.75).
- **Closed gates alone do not protect old tasks.** Teaching eight new tasks with no lessons kept 0 of 16 old tasks. When the weights leading into the neurons that old tasks use were also frozen (locked so that they cannot change), 16 of 16 old tasks were kept and all 8 new tasks were still learned.

**So what.** The project owner asked whether too much of the network would fire, and whether sparse firing should be rewarded. Firing can be made as sparse as wanted and it then costs nothing extra, but sparse is not the same as shared: a wide network with closed gates behaves like separate networks stored in one place. To use fewer multiplications than separate networks, one neuron's sum has to serve several tasks, as happened on the nested bracket tasks ([finding L4](#l4)) and did not happen here. The milestone therefore depends on tasks having parts in common and on the learner finding them, which [finding L6](#l6) tested next. Freezing the incoming weights of neurons that old tasks use is a protection that needs no lessons, and it reappears in [finding M6](#m6).

**Records.** `r001-separate-larger-tasks`, `r002-gates-that-close`, `r003-milestone-ratio`, `r004-gate-from-instruction`, `r005-sequence-with-gates`; scripts `growing_networks/work/router/r001_separate.py` to `r005_sequence.py`; handoff `swarm/agents/router/handoff.md`.

<a id="l6"></a>
### Finding L6. One network taught tasks in turn was cheaper than separate networks only when each task contained the one before it; for tasks sharing inputs, an operation or nothing, it cost 2 to 49 times as much, and the cost rose as tasks were added.

| | |
|---|---|
| **When** | 13 December 2026, about 17:46 UTC; round seven |
| **Outcome** | Not yet (conviction 1): the milestone holds for nested tasks and for no other kind of relatedness tried |
| **How sure** | Solid for the direction (10 of 10 runs in each family, and the coordinator's rerun). The size of the large ratios depends on this learner and on size searches with few runs. Product neurons, gates and freezing were not tried here. |

**Where the research stood.** The milestone had been reached on four nested bracket tasks ([finding K1](#k1)) and on the whole task ladder ([finding L4](#l4)), where almost all the saving comes from nested bracket tasks. Conviction 1 says that tasks sharing neurons should be cheaper on one network, with no mention of nesting, so the question was how much relatedness is needed.

**Hypothesis.** This was a measurement, not a test of a hypothesis: it measured how the learning compute ratio changes as tasks share less and less. The expectation, from [finding K1](#k1) and [finding L4](#l4), was that the saving would shrink from nested tasks down to tasks that share only their inputs, and might still be below 1 when tasks share inputs and answer neurons.

**Experiment.** The agent built families of tasks that share different amounts and measured the learning compute ratio for each: the compute of one network taught the tasks in turn, divided by the compute of one network per task, for the same random start. The one-network learner was that of [finding K1](#k1): weights left open, lessons on the two most recent earlier tasks for the first ten steps and afterwards only on earlier tasks that had slipped, up to 4,000 steps per task. Both sides were tuned on four runs (seeds 100 to 103) and measured on ten others. A separate network was given only the input columns of its own task, so that the comparison was not unfair to it. The shared network was given all the columns and a one-hot selector for the task. Every task was learned on every run on the shared side. In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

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
- **No cheap test predicted the cost.** How far a new task's loss fell in its first 20 steps did not predict the learning compute ratio (rank correlation -0.2, where 0 means no relation).
- **What the neurons show.** In the nested family each task relies on 6.5% of the hidden neurons (a task relies on a neuron if switching it off alone costs 0.05 or more of its fully right questions), and tasks overlap far more than chance (0.36 against 0.02). With different operations each task relies on 86% of the neurons, and everything is entangled with everything.

**So what.** The savings of [finding K1](#k1) and [finding L4](#l4) are real and rest on nesting: the answer to each task is built on the answer to the one before. Where tasks only share inputs, an operation or nothing, the shared network pays for a larger size, for lessons on old tasks and for tests on every old task, and that bill grows faster than the number of tasks. This is against conviction 1 only for this learner. Set beside [finding L5](#l5) (gated neurons cost about the same as separate networks whatever the tasks, and freezing the neurons old tasks use kept them with no lessons), the next step is a learner that reuses neurons where a new task builds on old ones and takes fresh, protected neurons where it does not. [Finding M6](#m6) and [finding M7](#m7) took that step.

**Records.** `ur001-relatedness-dial-four-tasks`, `ur002-more-tasks` (inconclusive: the 8-task runs for two families were not made), `ur003-mixed-curriculum`, `ur004-cheap-predictor`, `ur005-which-neurons`; scripts under `growing_networks/work/unrelated/` (`run_fam.py`, `ur_verify.py`); handoff `swarm/agents/unrelated/handoff.md`. Nested tasks at 8 and 16 could not be run, because the nested family has four members.

<a id="m4"></a>
### Finding M4. Correction to the milestone on the whole task ladder: against separate networks made of the same kind of neuron, one network costs about 0.65 times as much, but when the separate networks may use product neurons the two are about even (0.95 to 1.01), and this was itself corrected in finding N4.

| | |
|---|---|
| **When** | 13 December 2026, about 19:36 UTC; round eight |
| **Outcome** | Mixed: a correction to [finding L4](#l4). |
| **How sure** | Fair for both rows: fifty runs on five sets of random starts. Single runs range from 0.41 to 1.5, and the product-neuron network was tuned on a thin grid. |

**Where the research stood.** [Finding L4](#l4) reported 0.85 for the whole task ladder, against separate networks made of ordinary (adding) neurons. [Finding L2](#l2) had shown that two layers of product neurons learn the large bracket tasks with half the neurons, so the question was whether giving the shared network product neurons would push the task ladder clearly below separate networks.

**Hypothesis.** If both sides may use product neurons in two layers and both are tuned, the shared network on the whole task ladder will cost less than 0.8 times the separate networks, and be below 1 on at least 9 of 10 runs. This rested on [finding L2](#l2), and it was registered before the runs.

**Experiment.** A product neuron multiplies two weighted sums of its inputs where an ordinary neuron only adds. The agent let both sides use adding or product neurons in one or two layers, and tuned both sides (three tuning runs, then a check on twenty validation runs for the separate settings). Only the three large bracket tasks of the separate networks were retuned with product neurons, since the other 13 tasks are under 1% of the bill. The shared network was taught the 16 tasks in easy-to-hard order, with weights left open and lessons only on slipped tasks. Results were measured on three sets of ten runs not used for tuning (30 runs), and the coordinator reran the comparison on twenty other runs. In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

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

**Experiment.** The agent built one learner that can treat a new task in three ways and measured each on the task families of [finding L6](#l6), plus a new chain of eight nested tasks in which each answer is computed from the one before. Every ratio is compute over separate networks of one hidden layer tuned per task, medians over ten runs, with every task learned on every run unless said. In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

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
- **Read the 0.6 to 0.8 with care.** By construction, this learner is separate networks kept in one place, so it should cost about 1. About a third of its saving comes from the warm-up that the separate networks were not given (separate networks with the warm-up cost 0.6 to 0.7 of the same without it). The fair reading is "about even", not "cheaper".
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

**Experiment.** The agent took apart the bill for teaching 16 different operations on the same two numbers to one network with weights left open, and tried to make it flat. A slip is a test that finds that an old task, right at the last test, is no longer right. The parts of the bill were the new task, the lessons on old tasks and the tests. Recipes tried were rarer or sampled tests, lessons only on the questions an old task gets wrong, a larger network, ReLU neurons, a smaller step for weights that old tasks rely on, a penalty on moving them, and a fixed pool of questions drawn from all old tasks and added to every step. Ten runs for each arm, ratios against separately tuned separate networks, all tasks learned on every run unless said. In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

**Result.**

- **The cause is slipping.** In the fourth stage old tasks slipped about 8 times, and in the sixteenth about 100 times. The sixteenth task needed a median of 510 steps against 90 alone, 5.9 times as many, so the new task is not harder and the repair work grows.
- **The bill at 16 tasks** was 57 times separate networks: 57% lessons on old tasks, 30% the new task and 13% tests. From 4 to 16 tasks the separate bill grew 2.8 times, lessons 40 times and tests 98 times.
- **What failed**, each measured as a multiple of the first recipe's bill at 16 tasks: tests every 25 or 50 steps instead of every 10 (2.46 and 2.57 times, with some runs not learning all tasks), tests on a random quarter of an old task's questions (1.17 times), lessons only on the questions an old task gets wrong (2.85 times, and no run learned all tasks), a network of twice the neurons (1.47 times), ReLU neurons (1.37 times), a smaller step for weights that old tasks rely on (0.92 times, which is within noise), and a penalty on moving those weights (no run learned all tasks). Lessons on up to four old tasks instead of two did help: 0.85 times.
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
### Finding N2. Letting a new task read old neurons through gates that cost something to leave on did not make the choice between reusing old neurons and using fresh ones, because no single cost worked for both nested and unrelated tasks.

| | |
|---|---|
| **When** | 13 December 2026, about 20:51 UTC; round nine |
| **Outcome** | Against the hypothesis that a cost on switches makes the choice; the choice that conviction 1 needs is still missing |
| **How sure** | Solid for the direction: ten runs per cell, and the worst family was above 1 in every one of 30 run-and-cost cells. Fair that no design works, since only three tuning runs and a few families were used. |

**Where the research stood.** [Finding M6](#m6) found that a new task can read what old neurons compute, which is very cheap when the new task builds on old ones (0.18 times a separate network on a chain of nested tasks), or can ignore them and use fresh neurons, which costs about the same as a separate network whatever the task, and that no rule picked between them. In round eight a hard gate (a switch that is exactly on or off) with a small cost for each gate left on learned by itself which inputs to ignore ([finding M5](#m5)).

**Hypothesis.** The same trick should make the reuse-or-not choice: give a new task a hard gate on every old neuron, charge a cost for each gate left on, and the gates should stay open only where old neurons help. This rested on [finding M5](#m5).

**Experiment.** Each new task was given 16 fresh neurons and could read the frozen neurons of old tasks, each through one hard gate. Every gate left on added a cost to the loss. The gates were decided in a short warm-up of 25 steps on 32 questions, and a closed gate was then never computed. Ratios are compute against separate networks of one hidden layer tuned per task, medians over ten runs. The costs per open gate were 0.002 (small), 0.008 and 0.03 (large). The families were a chain of eight nested tasks, eight different operations on the same numbers, four nested bracket tasks and a mix. A later version also put a price on the new task's own fresh neurons (0.1 each, with 0.02 per old gate). In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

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

**Experiment.** The agent compared ways of teaching the four bracket tasks on one network, from ten random starts each, against separate networks given every trick the shared learner had: each separate network is grown from small and given a short warm-up on a few questions, which makes it 0.63 times the cost of the tuned fixed-size separate networks of [finding M6](#m6) on these tasks. Steps are training steps for one task, compute is multiplications and additions on the count of [finding M6](#m6), and memory is the numbers that must be stored. The copy ways copy all old neurons, or only those that the most related old task relies on. A new answer block started as the answer block of the most related old task, which turned out to matter more than the copies. In this finding the agent is the AI session given the question, and the coordinator is the session that repeated one main result on random starts the agent did not use.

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
- **On the whole ladder** no copy arm got near the separate networks: the best was 2.5 times, and four arms did not finish the ladder.

**The correction to the milestone.** Findings [K1](#k1), [L4](#l4) and [M4](#m4) reported one network at 0.62 to 0.85 times the compute of separate networks. Those separate networks had a fixed size, tuned per task. Measured in this round's count against the tuned fixed-size separate networks of one hidden layer, the open-weights recipe costs 1.23 times (and round eight's count gave 1.36 on the same tasks; the difference from the 0.83 of round eight is that round seven's separate networks, which used two hidden layers, cost 1.4 to 1.9 times the one-layer ones), and against the grown separate networks 2.0 to 2.55 times. On the whole task ladder, round eight's own count still gives 0.81 (10 of 10 runs right, memory 0.40 times).

| Separate networks used for the comparison | One shared network costs, in times the separate compute |
|---|---|
| Fixed size, tuned per task, ordinary neurons ([finding L4](#l4), [finding M4](#m4)) | 0.62 to 0.85 (reached) |
| The same, allowed product neurons ([finding M4](#m4)) | about 1 (even) |
| Fixed size, one hidden layer per task, round eight's learner | 1.23 to 1.36 on bracket tasks 1 to 4 (not reached) |
| Grown from small with a warm-up | 2.0 to 2.55 on bracket tasks 1 to 4 (not reached) |

What survives every version is the saving in training steps: on one network the later bracket tasks need a fifth to a third of the steps. What does not survive is the cost per step, because the shared network is larger and also pays for lessons and tests. Each time we have learned to train a single task more cheaply, the separate networks have benefited and the shared network has not.

**So what.** Sharing reliably saves steps on nested tasks and does not yet save compute against the best separate networks we know how to build, so for now the milestone stands as "not yet" and conviction 1 is unrefuted: the shared network has not yet been given the tricks that made the separate ones cheap. The obvious next step is to grow the shared network from small as tasks arrive, with a warm-up, instead of fixing a large size at the start. A round-ten agent has been started on exactly this.

**Records.** `cp001-brackets-four-arms`, `cp002-reuse-or-warm-start`, `cp003-ladder-copy`, `cp004-copy-less`, `cp005-unrelated-copy`, `cp006-copy-only-what-is-read`, `cp007-same-step-size-for-fresh-neurons`, `cp008-cheaper-choosing`, `cp009-charge-only-what-is-used`; scripts under `growing_networks/work/copyadapt/` (`ccopy.py`, `crun.py`, `verify.py`, `final_tables.py`); handoff `swarm/agents/copyadapt/handoff.md`.

<a id="o1"></a>
### Finding O1. A shared network that starts small and grows still costs about two and a half times as much to teach as the best separate networks, but a nearly free test of whether to reuse brought sharing level with them on the bracket tasks.

| | |
|---|---|
| **When** | 13 December 2026, about 22:55 UTC; round ten |
| **Outcome** | Not yet (conviction 1), with one step forward on choosing what to reuse |
| **How sure** | Fair, because each figure is a median over 10 runs on three separate sets of random starts and the coordinator repeated the main comparison on a fourth, but everything was done by one agent's code on tiny tasks. |

**Where the research stood.** [Finding N4](#n4) had just shown that the one-network milestone depends on what the shared network is compared with. The shared network had a fixed, large size, so each of its training steps was costly, while the separate networks had been made cheap by starting small, growing only when needed, and beginning with a short warm-up. The project owner asked us to keep pressing, and the obvious next step was to give the shared network the same treatment. We were also stuck on a second problem: three attempts to let a network choose whether to reuse old neurons had all cost more than they saved ([finding M6](#m6), [finding N2](#n2), [finding N4](#n4)).

**Hypothesis.** We expected that a shared network which starts small and grows as tasks arrive would cost less to teach than separate networks grown the same way. The expectation rested on [finding N4](#n4), which showed that on a shared network a later bracket task needs far fewer training steps, and blamed the cost on the shared network's size.

**Experiment.** The tasks were the four bracket tasks, which are small sums with brackets such as (2 - 1) x 2, and which are nested: each one contains the one before. They were also run inside the task ladder, the list of 16 tasks ordered from easy to hard. Every learner used one layer of hidden neurons (a hidden neuron sits between the inputs and the answer), started each task with a warm-up of 10 training steps on 32 questions, and added neurons when the loss had fallen by less than 10% over 20 steps. Three learners were compared, each on 10 runs from random starts that were not used to choose settings:

1. **Separate networks**: every task in a network of its own. This is what a shared network has to beat.
2. **One grown shared network**: all tasks in one network that starts with 16 hidden neurons. Its weights are left open, which means any weight may change while a new task is learned, and an old task gets practice only when a test shows it has been damaged.
3. **Groups with a reuse check**: before a new task is trained, the network answers 32 of its questions once inside each existing group of neurons, with no training. If the task's loss there is already below 0.35 (a network that knows nothing scores 0.69), the task joins that group and shares its neurons. Otherwise it starts a small network of its own.

The measure is the **learning compute ratio**: the multiplications and additions spent teaching all the tasks to the shared learner, divided by the same count for the separate networks. Below 1 means the shared learner was cheaper to teach, which is the good direction.

**Result.**

| Learner | Learning compute ratio on the four bracket tasks (below 1 is good) | The same on the 16-task ladder | Training steps for bracket task 3 (fewer is good) |
|---|---|---|---|
| Separate networks | 1, by definition | 1 | 180 |
| One grown shared network | 2.64 (bad: more than twice the cost) | 4.40 (bad) | 170 |
| Groups with a reuse check | 0.98 (level; below 1 on 7 of 10 runs) | 1.10 (slightly worse) | 105 (good) |

The coordinator repeated the bracket-task comparison on ten other random starts and got 2.45 for the one grown shared network and 0.89 for the groups, below 1 on 7 of 10 runs. Every task was learned in every run.

- **The separate networks got cheaper again.** Adding 24 neurons at a stall instead of 8 cut the cost of the separate networks to 0.57 of the figure in [finding N4](#n4). The shared network gained less from the same change.
- **Where the one grown network's cost goes**: 49% is training the new task, 35% is practice on old tasks, 11% is the extra size of the network, and 5% is tests and warm-up.
- **Bracket task 4 gains nothing from the earlier three in this learner**, and it is 70% of the one grown network's cost.
- **The reuse check chose sensibly without being told anything.** Bracket task 3 started almost learned inside the group that held bracket task 2 (a loss of 0.01 to 0.04, which is very low), so it joined. Bracket task 4 started worse than a fresh network (0.7 to 0.9), so it was given its own.
- **Against the older yardstick** of separate networks with a fixed, tuned size, the one grown network costs 0.94 as much, which agrees with the earlier findings.

**So what.** Growing the shared network was not enough: it still costs about two and a half times as much to teach as the best separate networks, so conviction 1 is "not yet" on compute. Two things were learned. First, a large part of the remaining cost is practice on old tasks and one task that did not benefit from sharing, not size. Second, the choice of whether to reuse can be made almost for free. One pass over 32 questions, with no training, told apart a task that builds on what is there from one that does not, and sharing only where it helps brought the cost level with separate networks. Level is not cheaper, and the reason is known: a task that joins a group runs the whole group's network from its first step, while a separate network starts small. The next step is to let a joining task start on only the part of the group it needs.

**Records.** `gs001` to `gs009`; code and result rows in `growing_networks/work/growshared/`; handoff `swarm/agents/growshared/handoff.md`; the check that repeats the result is `growing_networks/work/growshared/verify.py`. The agent wrote its predictions after tuning had shown the direction, so the recorded verdicts ("supported") are weak evidence and the numbers are what count.

<a id="p1"></a>
### Finding P1. Sharing neurons only where a quick test says to, and skipping the warm-up for a task that joins, made teaching the four bracket tasks cost about 0.86 times what separate grown networks cost, which is the first time sharing has been cheaper than the cheapest separate networks, though only narrowly.

| | |
|---|---|
| **When** | 13 December 2026, about 23:45 UTC; round eleven |
| **Outcome** | Supports conviction 1, narrowly, on nested tasks only, with two cautions stated below |
| **How sure** | Fair. The shared learner was cheaper on 30 of 30 runs (the agent's two sets of ten random starts and the coordinator's ten others), but the margin is small, the separate networks were tuned a little less hard than the shared learner, and the tasks are tiny. |

**Where the research stood.** [Finding O1](#o1) had brought sharing level with the cheapest separate networks we know how to train. Those separate networks give each task a network of its own, start it small, add neurons only when learning stalls, and begin with a short warm-up. In finding O1 a new task joined an existing group of neurons only when a quick test said the group already answered it well, and that cost 0.89 to 0.98 times the separate networks on the four bracket tasks. The four bracket tasks are small sums with brackets, such as (2 - 1) x 2, and they are nested, which means each one contains the one before. Level is not cheaper, and the project owner holds that sharing must come out cheaper (conviction 1).

**Hypothesis.** We expected that a task which joins a group would be cheaper to teach if it started on only the part of the group it needs, because each training step would then use fewer neurons. This rested on [finding O1](#o1), where the joined task learned in fewer steps but each step used the whole group.

**Experiment.** The agent `joinsmall` built a learner that keeps tasks in groups of neurons. Each task has its own answer neurons and a list of the hidden neurons it reads (a hidden neuron sits between the inputs and the answer). Before a task is taught, the learner runs a **join test**: it measures, without changing anything, how well each existing group already answers the new task. If the loss is low enough the task joins that group; otherwise it gets a small network of its own. (The loss is cross-entropy, a measure of how wrong the answers are; 0.69 means the network knows nothing, and the threshold was 0.14.) The learner was compared with separate networks that used the same code and every same trick. Variants tried: the joined task reads only part of the group, chosen in three different ways; the shared neurons are locked; old tasks are practised more or less often; and the 10-step warm-up is skipped for a task that joins. (A warm-up is 10 training steps on only 32 of the task's questions before full training.) Every variant ran on ten random starts that were not used for tuning.

The measure is the **learning compute ratio**: the multiplications and additions spent teaching all the tasks to the shared learner, including the join tests, practice and all checks, divided by the same count for the separate networks. Below 1 is good, because the shared learner was then cheaper to teach.

**Result.**

| Learner | Learning compute ratio on the four bracket tasks (below 1 is good) | Runs below 1 | Training steps for bracket task 3 (fewer is good; separate networks need 180) |
|---|---|---|---|
| Groups as in finding O1, rebuilt | 0.97 (level) | 6 of 10 | 115 |
| **Groups, no warm-up for a task that joins** | **0.85 (good, narrowly); 0.88 on the agent's second ten starts; 0.87 on the coordinator's ten others** | **10 of 10, each time** | 70 (good) |
| The joined task reads only part of the group (three ways of choosing the part) | 1.01, 1.22 and 1.29 (worse); 1.14 on the coordinator's starts | 5, 0 and 0 of 10 | 175 to 275 (bad) |
| The shared neurons are locked | 1.81 (bad) | 0 of 10 | 290 (bad) |

- **The hypothesis was wrong, and something else worked.** Reading only part of the group made teaching dearer, because the task then needed two to four times as many steps, which cost more than the smaller steps saved. What helped was not on the list: a task that joins a group already answers almost every question, and ten warm-up steps on 32 questions pulled it away from that good start. Skipping the warm-up for joined tasks took bracket task 3 from about 115 steps to 70.
- **On the 16-task ladder** (the list of 16 tasks from easy to hard) the learning compute ratio was 0.95, below 1 on 8 of 10 runs. That is slightly good and not clearly cheaper. Three or four tasks joined a group in each run.
- **On unrelated tasks** (4, 8 and 16 different operations on the same two numbers) no task joined any group on 30 of 30 runs, which is right, and the cost was 1.01, 1.03 and 1.06 times separate networks. The extra is the cost of the join tests.
- **The other two ratios, on the bracket tasks.** The answering compute ratio (the arithmetic needed to answer one question after training, shared over separate) was 1.02, which is level. The memory ratio (stored numbers, shared over separate) was 0.83, which is good.
- **Where the cost still is.** Bracket tasks 2 and 4 never pass the join test, so they cost what separate networks cost, and they are 61% of the bill. Only bracket task 3 is helped by sharing.

Two cautions. First, the agent tuned the shared learner harder than the separate networks, and says this may favour the shared learner by a few percent; against round ten's separately tuned networks the task ladder figure is 1.01, not 0.95. Second, the rule of no outside hands is not fully met: a question reaches its group because the program looks up the task's name in a table held outside the network. The learning decisions (join test, growth, practice) are all written rules that run by themselves and are charged.

**So what.** This is the first result in which sharing neurons was cheaper to teach than the cheapest separate networks on every run, and it came from a rule about when to share and a rule about not disturbing what is already nearly right. It is a narrow win (about 14% cheaper) on four nested tasks. Three things would make it firm: tune the separate networks as hard as the shared learner; replace the look-up by task name with something inside the network; and make bracket tasks 2 and 4 cheaper, since sharing does not touch them. Answering is not yet cheaper at all, because bracket task 3 still runs every neuron of its group.

**Records.** `js001` to `js005`; code in `growing_networks/work/joinsmall/` (`jg.py` is the learner); handoff `swarm/agents/joinsmall/handoff.md`, which ends with a one-minute command that repeats the main result on new random starts.

<a id="p3"></a>
### Finding P3. With nothing reaching in from outside, a network learned to switch itself down to about 6% of its neurons for each task, and related tasks came to use the same neurons, but answering a question still took 1.13 to 1.29 times the multiplications of separate networks.

| | |
|---|---|
| **When** | 13 December 2026, about 23:53 UTC; round eleven |
| **Outcome** | Not yet (conviction 1, counted in the compute of answering); the rule of no outside hands is met, which the earlier attempt did not manage |
| **How sure** | Fair. Three random starts per set-up, which is few, with every task right on all three. The coordinator's repeats on other random starts agreed. Only one hidden layer and at most 128 neurons were tried. |

**Where the research stood.** The project owner asked for a mixture of experts that arises by itself, so that a task uses only the neurons it needs, in the way a person does not use the neurons for smell while typing. The number that matters is the **answering compute ratio**: the multiplications needed to answer one question on the shared network, divided by the same on separate networks, one per task. Below 1 is good. [Finding L5](#l5) had shown that a task can switch off 96% of a shared network, yet answering still cost 1.23 times separate networks. That experiment also broke the owner's rule of no outside hands, because the gates were a table for each task, held and applied by the program and not by neurons.

**Hypothesis.** We expected that if neurons inside the network compute the gates from a written instruction, parts would form by themselves, related tasks would share them, and answering would then cost less than on separate networks. This rested on [finding L5](#l5), where tasks did group by skill, and on [finding J6](#j6), where a written instruction built from shared pieces let a network answer tasks it was not trained on.

**Experiment.** The agent `experts` used 30 small true-or-false tasks in three skills of ten: "is (a times b), divided by m, left with a remainder of at least k?", the same for a sum, and "is the number of ones among chosen bits odd?". Twenty-four tasks were trained and six were held back. Each question is 8 bits. The task is told to the network by an instruction of 14 numbers on ordinary input neurons. A small controller, which is 16 neurons that read only the instruction, computes one **gate** for each hidden neuron. A gate is a switch: it is exactly 1 (the neuron runs) or exactly 0 (the neuron is skipped), and it is computed by neurons, so nothing outside the network switches anything. Training adds a small cost for every open gate once a task is right. To make the saving real and not only counted, the answering code picks out the open neurons first and multiplies only those. The separate networks were given every trick of earlier rounds: the smallest size that learns each task, found by search, with the search charged.

**Result.** Every figure is a median over three random starts that were not used for tuning. "Right" means right on all 256 questions of a task.

| Set-up | Tasks right, of 24 | Neurons open for a task (fewer is good) | Tasks served by each used neuron (more is good) | Answering compute ratio (below 1 is good) |
|---|---|---|---|---|
| 128 hidden neurons | 24 | 8.2, which is 6% of the network | 2.35 | 1.13 counting the hidden neurons only; 1.29 with the cost of the switches spread over a task's 256 questions |
| 48 hidden neurons | 24 (18 on one start) | 14.2 | 7.1 | 1.91 to 2.0 (bad) |
| 128 neurons, with an extra cost on neurons ever used | 24 | 9.0 (one start kept 84 open) | 2.7 | 1.26 to 1.42 (bad) |
| 128 neurons, one skill taught at a time first | 16 (bad) | 7.8 | 2.5 | 1.06 to 1.20, and it does not count because a third of the tasks were wrong |

- **Parts do form, and related tasks share them.** Two tasks of the same skill share 16% of their open neurons. Two tasks of different skills share 1.7%. Each used neuron serves 2.35 tasks, against 1.4 in finding L5.
- **Why answering is still not cheaper.** A task opens about 8 neurons, and a separate network for the same task needs about 7. Sharing does not make a task need fewer neurons; it only lets some of them be the same neurons.
- **The saving is real in code, but not enough.** Picking out the open neurons first made answering 16 times faster than computing every neuron and then multiplying by the gate. It was still 1.9 times slower per question than separate networks, measured by the clock on one core.
- **If the switches are worked out afresh for every single question**, the learning compute ratio is about 39, which is very bad. The 1.29 assumes that many questions of one task arrive together.
- **Teaching.** The learning compute ratio (teaching work, shared over separate) was 0.15 when the separate networks are charged for their search over sizes, and 8.9 when only their final runs are charged. The 0.15 flatters the shared network, because its own tuning was not charged.
- **Memory.** The shared network stores 3.0 times the numbers of the separate networks, which is bad.
- **Held-back tasks.** The six tasks never trained were answered at 0.70 of questions right, and none was fully right. Copying the trained task with the nearest instruction would score 0.75. So the network has not learned a rule for new tasks.

**The coordinator's repeats.** On one new random start, running the agent's whole experiment, the 128-neuron network got all 24 tasks right with 8.1 neurons open for a task, an answering compute ratio of 1.14 (1.29 with the gates), and a memory ratio of 3.1. By the clock it was 1.3 times slower per question than separate networks, where the agent measured 1.9. On that start the set-up with an extra cost on neurons ever used kept 82 neurons open, the same failure the agent saw on one of its starts. On two further random starts, a shorter check gave 24 tasks right and 8.6 neurons open both times. These agree with the agent.

**So what.** This is the first design in the project where the network itself decides which of its parts run for a task, with every task right and the rule of no outside hands met. Parts form and are shared by skill without being asked for. But the answering compute ratio stays above 1, for a plain reason: each task still needs about as many neurons as it would need alone. Two directions follow. One is to make a shared neuron do more for each task than a private one does, for example by letting tasks that differ only in a threshold share one sum. The other is to train on many more tasks per skill, since the task bank is being doubled, and see whether new tasks then come nearly free.

**Records.** `e001-switches-from-instruction`; code in `growing_networks/work/experts/` (`exlib.py` is the network, `pilot1.py` a one-minute check); handoff `swarm/agents/experts/handoff.md`.

<a id="q3"></a>
### Finding Q3. The three pieces that worked in round eleven now run together as one ordinary PyTorch program that meets the rule of no outside hands on nine of its ten questions and learns every task on every run, but it costs 1.4 to 2.5 times separate networks to teach in measured seconds, and the tasks it shares are half forgotten when practice stops.

| | |
|---|---|
| **When** | 16 December 2026, about 00:50 UTC; round twelve |
| **Outcome** | Not yet (conviction 1, in compute), with a working base that meets the owner's rule |
| **How sure** | Good that the program learns every task, loads back identically and meets the rule as described: 10 runs on each of three sets of tasks, and the coordinator's three others agreed. Fair on the ratios, because at these sizes the formula overstates the program's cost and the seconds are dominated by the time to call the code. |

**Where the research stood.** The audit of [finding P4](#p4) found that most earlier results on sharing broke the owner's rule of no outside hands, usually because the program picked each task's answer neurons by the task's name, and that no compute figure had been timed. A plain program that met the rule kept every bracket task but cost 2.1 times separate networks in seconds; it had no rule for when to share. Three pieces had each worked in their own code in round eleven: a quick test of when to share ([finding P1](#p1)), a learner that runs its own practice ([finding P2](#p2)), and gates set by neurons from a written instruction ([finding P3](#p3)). A **gate** is a connection from one neuron that multiplies another neuron's output by exactly 0 or 1.

**Hypothesis.** We expected the three pieces, put into one program that meets the rule, to bring the cost of teaching near that of separate networks, as the quick test had done alone in [finding P1](#p1).

**Experiment.** The agent `oneprogram` wrote one PyTorch module and one loop.

- **The task reaches the network only as an instruction**: the task's own sentence from the task bank (for example "True if either input is true."), given as a count of each word on input neurons. No task number and no task name reaches the network.
- **All tasks answer on the same answer neurons**: one for "no", one for "yes", and one for each whole number that any task can answer. Nothing picks answer neurons by task.
- **Gates are set by the instruction neurons**, and a neuron that is switched off is really skipped when the network answers.
- **Every decision is a rule in the loop**: the quick test, the choice of the next task, tests, practice on slipped tasks, adding neurons, giving up and removing neurons.
- The trained network is saved and loaded with the standard tools, and its answers are checked to be identical.

It was run on the four bracket tasks (small sums with brackets, each containing the one before), the task ladder of 16 tasks, and a chain of six counting tasks from the task bank. Separate networks, one for each task, were given the same rules. Ten random starts each. Cost was measured by formula and in seconds.

**Result.** A ratio is the one program's figure divided by the figure for separate networks. Below 1 is good.

| Measure | Four bracket tasks | Task ladder, 16 tasks | Six counting tasks |
|---|---|---|---|
| Runs, of 10, with every task learned | 10 (good) | 10 (good) | 10 (good) |
| Learning compute ratio, in measured seconds | 1.4 (bad) | 2.5 (bad) | 2.0 (bad) |
| Learning compute ratio, by formula | 3.9 | 20 | 6.4 |
| Memory ratio (stored numbers) | 2.4 (bad) | 6.1 (bad) | 2.3 (bad) |
| Exposures to learn, as a ratio | 1.00 (level) | 0.95 (level) | 1.11 |
| Expected cost to answer one question, all tasks asked equally often, in multiplications and additions: one program / separate networks | 343 / 247 | 1,649 / 105 | 159 / 56 |
| Seconds to answer one question, as a ratio | 1.9 | 1.95 | 1.9 |

- **The rule of no outside hands is met on nine of the ten questions** of section 0 of `wiki/Formal definitions.md`. The one "no", narrowly: the arithmetic of the rule that sets the gates, and of removing neurons, is not counted in the bill.
- **Durability is poor where tasks share.** After the task ladder, an old task that got no practice kept 0.47 of its questions right. When no task shared neurons, durability was 1.0, because later tasks never touch a neuron that is switched off for them.
- **Sharing did not happen where it should.** The bracket tasks did not pass the quick test, even when it was given 128 questions. On the counting chain, teaching in the chain's order needed 1.8 times the exposures of a shuffled order, which is the opposite of what was hoped.
- **Forward help was small and mixed.** On the task ladder the calculator needed 0.24 fewer exposures and bracket task 1 needed 0.18 fewer than alone. The smallest logic tasks were hurt: "not" needed 90 showings of each question against 10 alone.
- **The pieces, taken out one at a time on the task ladder.** Without practice, no run learned all 16 tasks. Without the quick test, teaching cost 1.3 times as much. Without gates, answering cost 2.5 times as much. Without the learner's own choice of the next task, teaching cost 1.13 times as much. With no sharing at all, teaching cost 1.3 times as much and memory rose, but answering was cheaper.
- **Where the cost is.** In teaching, every training step still computes every neuron on every input. In answering, working out the gates for a question costs instruction neurons times hidden neurons, and every open neuron reads all 49 inputs.

The coordinator's repeat on three other random starts, task ladder: every task learned, identical after loading, learning compute ratio 2.3 to 3.2 in seconds and 17 to 23 by formula, memory ratio 6.1 to 6.6, exposures 0.94 to 1.08 times. These agree with the agent.

One point for the separate networks: something must choose which of them answers a question, and that chooser was not counted. It would itself be an outside hand.

**So what.** There is now a base that meets the owner's rule: one program, no look-up by task name, shared answer neurons, saved and loaded as a whole. Every later experiment on sharing should start from it. It is not yet cheap, and it shows two real problems that the earlier code hid. First, with shared answer neurons and a described task, tasks disturb each other, so shared tasks are half forgotten without practice; showing learned tasks again at growing intervals ([finding Q2](#q2)) is the known remedy and belongs in this program. Second, the quick test that worked on its own does not fire here for the bracket tasks, so the saving of [finding P1](#p1) did not carry over. Both are "not yet" for conviction 1, with the obstacles named.

**Records.** `op001` to `op008` (four recorded as supported, four as refuted); code in `growing_networks/work/oneprogram/` (`op.py` is the program); handoff `swarm/agents/oneprogram/handoff.md`. The agent added options and logging to `op.py` after the first five experiments ran; with default settings the task-ladder total moved by under 0.1%.

<a id="q6"></a>
### Finding Q6. On one network of 128 neurons that sets its own gates, the cost to answer a question stayed level as tasks were added from 2 to 32, at about 1.2 to 1.5 times a separate network, and rules that make frequent tasks cheaper lowered the expected cost by only 3% to 6%.

| | |
|---|---|
| **When** | 16 December 2026, about 01:27 UTC; round twelve |
| **Outcome** | A measurement. The owner's guess that cost grows like a logarithm could not be told from a straight line, because the cost did not grow at all in the range tested |
| **How sure** | Fair. Six random starts, and the coordinator's one other agreed. The pool of tasks has only four skills and is easier than earlier pools. The flat cost holds only while 128 neurons are enough. |

**Where the research stood.** One shared network had never answered a question more cheaply than a separate network made for that one task ([findings P1](#p1) to [P4](#p4)). On 15 December 2026 the project owner changed the question: measure the **expected cost to answer**, which is the compute to answer one question of each task, averaged with each task weighted by how often it is asked, and see how it grows as skills are added. The owner's guess was that it grows like the logarithm of the number of skills, and that a learner should make its most frequent tasks its cheapest. On 16 December the owner put the cost to answer third in priority, after the cost of learning and memory. The starting point was the network of [finding P3](#p3), in which a small group of neurons reads a written instruction and sets a **gate** on each hidden neuron (a gate switches the neuron on or off), leaving about 8 of 128 on for a task.

**Hypothesis.** We expected the expected cost to answer to grow slowly with the number of tasks, more like a logarithm than a straight line, and a rule that charges frequent tasks more for each open neuron to cut it by at least 15%.

**Experiment.** The agent `frequency` taught one network 2, 4, 8, 16, 32 and 64 tasks drawn from four skills (arithmetic and logic on two four-bit numbers), with every task required to end with every question right. It counted the multiplications really done to answer a question, with switched-off neurons really skipped. For separate networks it also counted a chooser, the thing that must decide which network answers. Then it gave tasks uneven frequencies (the most frequent task was 44% of all questions) and tried two rules: a cost on each open neuron that is larger for a task asked more often; and a rule inside the learner that counts, from a stream of questions, which tasks are asked most, and shortens their path through the network.

**Result.**

| Tasks on one network of 128 neurons | Cost to answer one question, in multiplications (lower is better; a separate network costs about 50) | The coordinator's repeat |
|---|---|---|
| 2 | 66 | 64 |
| 8 | 61 | 66 |
| 16 | 58 | 52 |
| 32 | 62 | 63 |
| 64 | not learned: 50 to 57 of 64 tasks right (bad) | not run |

- **The cost is level, not rising**, from 2 to 32 tasks, at 1.15 to 1.5 times a separate network. Neither a straight line nor a logarithm fits better, because there is no growth to fit.
- **The level has an edge.** At 64 tasks, 128 neurons were not enough. A network grown to 256 neurons learned all 64, but its gates did not close: about 160 neurons stayed on for a task and the cost was 1,441, which is very bad.
- **Working out the gates is the larger cost if it is done for every question.** Setting the gates from the instruction costs about 2,560 multiplications at 128 neurons. Asked a run of questions on one task, that is paid once. Asked one question at a time on changing tasks, it swamps everything else.
- **Separate networks with their chooser counted.** In that one-question-at-a-time case the ratio of shared to separate cost falls from 30.7 at 2 tasks to 2.45 at 64, since the chooser grows with the number of tasks. Drawn on as straight lines the two would cross near 160 tasks, which depends on the chooser the agent assumed.
- **Making frequent tasks cheap worked a little.** The frequency-weighted cost on open neurons lowered the expected cost from 70.7 to 66.2 (6%; five of six runs fell). The rule that learns frequencies from a stream lowered it from 71 to 69 (3%), named the five most frequent tasks correctly on six of six runs, and lost no task. Both are far short of the 15% predicted. The rare tasks paid: they kept 9.2 neurons on against 6.6.
- **In seconds** the shared network was 1.8 to 1.9 times slower at every number of tasks.

**So what.** The owner's picture holds in one respect: adding skills to one network did not make each answer dearer, up to 32 tasks. It does not yet hold in the others: the cost is level and above a separate network, the gates fail to close when the network must grow, and experience made frequent tasks only slightly cheaper. In line with the owner's ruling of 16 December, this line of work now waits behind the cost of learning and memory. What is worth carrying forward is the failure at 64 tasks: gates that do not close in a larger network are also a problem for keeping tasks apart, which matters for durability ([finding Q3](#q3)).

**Records.** `f001` to `f003` (all three recorded as refuted against the agent's predictions); code in `growing_networks/work/frequency/`; handoff `swarm/agents/frequency/handoff.md`. The stream settings of `f003` were tuned once on a separate random start after the predictions were written.

<a id="part-2"></a>
## Part 2. Transfer: learning one task helps with a related one

This part tests the project's central hypothesis, conviction 2: a network that has learned related tasks learns the next related task with less work than a network starting from nothing. (Here a network is a set of neurons joined by connections, a task is one thing the network is asked to do, and a task is learned when the network answers every one of its questions correctly.) The evidence has come this far. When the new task can be answered by a neuron the network already has, the new task is learned about twenty times faster and needs no new neuron ([finding B1](#b1)). When the new task needs something the network does not have, nothing is saved ([finding B2](#b2)). Between games, a network that had learned one game reached a good level in another game in half the training games ([finding B3](#b3)), but with a harder second game the head start was small and faded, and it was not a saving once the cost of the first game was counted ([finding B8](#b8), [finding J8](#j8)). So far, then, carry-over has meant reusing a part that was already finished. We have not yet seen a task become easier because the network had learned something general that it can build on. What stands in the way is that a new neuron could at first only read the inputs, not the neurons built earlier; letting new neurons read old ones was the first thing that changed this ([finding B6](#b6)), and later findings carry the question further (for example [finding K1](#k1) for tasks taught in turn on one network, [finding M3](#m3) for the first time easier tasks first made a harder task quicker to learn, and [finding N5](#n5) for new tasks in a world the network already predicts). Read B1 and B2 first, then J8.

<a id="b1"></a>
### Finding B1. A new task that can be answered by a neuron the network already has is learned about twenty times faster and needs no new neuron.

| | |
|---|---|
| **When** | 12 December 2026, about 00:57 UTC (first result); the task ladder result followed at 11:03 UTC; rounds one to three |
| **Outcome** | Supports the hypothesis (a narrow form of conviction 2) |
| **How sure** | Solid on tiny tasks, because three agents found it with different tasks. It is a statement about reuse of a finished part, not about general learning. |

**Where the research stood.** The project had just shown that a network which adds a hidden neuron (a neuron between the inputs and the answer) whenever learning stalls ends up with very few neurons ([finding A1](#a1) shows how slowly the network grows as tasks are added when tasks share hidden neurons). The next question was the central one: does having learned one task make the next one cheaper?

**Hypothesis.** A network that has learned a task has built hidden neurons, and a new task whose answer can be computed from one of those neurons should be learned with very few training steps and without adding a neuron. This expectation rests on conviction 2 and on the sharing seen in [finding A1](#a1).

**Experiment.** A network learned one task on three true-or-false inputs a, b and c, for example "a equals b". It was then taught a second task, for example "a differs from b" or "a equals b and c is true", and the training steps were counted until the network answered every question of the second task correctly (a step is one pass over all questions). The comparison was a network of the same kind learning the second task from nothing. Twenty runs, each one training from a different random start, were made for each pair of tasks (`gr006`), and six pairs of related tasks were measured the same way (`gr014`). Two further tests used the task ladder of 16 tasks, which runs from the easiest (copy, not, and, or, same, different, a three-term expression) through number tasks to a calculator task and four bracket tasks. In one test one network climbed the task ladder with every earlier task kept (`t014`). In the other, a network learned "equal" on the numbers 0 to 7 after learning it on the numbers 0 to 5 (`t004`).

**Result.**

| Second task and how it was measured | Training steps with the earlier task learned first | Training steps from nothing |
|---|---|---|
| Three tasks that can be read off the first (`gr006`, 20 runs) | 5 to 7 | 106 to 131 |
| Six related pairs, average (`gr014`, 20 runs) | 5.3 | 113.7 |
| "Different" after "same", on the ladder (`t014`, one neuron per number code) | 11 | 207 |
| The first bracket task after the calculator task (`t014`) | 153 | 2,816 |
| "Equal" on 0 to 7 after 0 to 5 (`t004`) | 30 | 320 |

In each of the first three rows no new neuron was needed. The earlier task kept its answers exactly.

**So what.** Reuse of a finished neuron is real and large, and it is the strongest support so far for conviction 2. It is also narrow. About 100 of the 113 steps from nothing are spent waiting, because the growth rule adds a neuron only after learning has not improved for 100 steps. So most of the saving is the fact that the neuron is already there. The next finding, [finding B2](#b2), shows what happens when it is not.

**Records.** `gr006-transfer` (`growing_networks/work/growth/gr006_transfer.py`), `gr014-carry-over` (`growing_networks/work/growth/gr014_carryover.py`), `t014-one-network-ladder` (`growing_networks/work/tasks/t014_one_network_ladder.py`, table in `t014_table.txt`), `t004-carry-over-numbers` (`growing_networks/work/tasks/t004_carry_over.py`).

<a id="b2"></a>
### Finding B2. A new task that needs something the network does not have gets no help from earlier tasks, because with one layer of hidden neurons a new neuron cannot be built on top of an old one.

| | |
|---|---|
| **When** | 12 December 2026, about 04:21 UTC (the first of these results; the task ladder result followed at 11:03 UTC); rounds two and three |
| **Outcome** | Not yet (conviction 2). The saving appears only when the answer is already in the network. |
| **How sure** | Fair. The pattern held in five experiments from three agents, but each had few runs. |

**Where the research stood.** [Finding B1](#b1) showed a twenty-fold saving when the new task could be read off an existing neuron. The question was whether the saving also appears when the new task is only related, so that it needs a neuron that does not yet exist.

**Hypothesis.** If earlier learning has built something general, a task that needs a new feature should still be learned faster after related tasks. This rests on conviction 2.

**Experiment.** Four tests were made. (1) Pairs of tasks on three true-or-false inputs where the second task needs a feature the first lacks, such as "b equals c" after "a equals b", were run on 20 random starts (`gr006`, `gr014`). (2) One network climbed the ladder of 16 tasks, with all earlier tasks kept and each new task's answer neurons allowed to read every existing hidden neuron, and the steps for bracket tasks 2 to 4 were compared with learning each alone (`t014`). (3) A plain network with two layers of 32 hidden neurons was taught the bracket tasks in turn, on 3 random starts (`t009`). (4) A search over teaching rules, at four inputs, measured how much an earlier task saved (`s100`).

**Result.**

| Test | With the earlier tasks learned first | From nothing or alone |
|---|---|---|
| Unrelated second task, training steps (`gr006`, `gr014`) | 105 | 106 |
| Bracket tasks 2 to 4 on the ladder, climbing with earlier tasks kept (`t014`) | 0.8 to 1.1 times the steps | 1 time |
| Bracket task 3 after bracket tasks 1 and 2, plain network (`t009`) | learned on 1 of 3 runs | learned on 3 of 3 runs |
| Bracket task 4 after bracket task 3, plain network (`t009`) | 18,700 to 20,700 steps | about 5,200 steps |
| Four-input search, saving from the earlier task (`s100`) | about 0.02 | |

The sources differ on one point. The earlier written finding gave 0.8 to 1.1 times the steps for both the task ladder and the plain network of `t009`, but the record of `t009` shows the plain network slower than that, as in the two rows below. The four-input saving of 0.02 is a rough figure: the form of the saving used there swings widely when the cost alone is small, and the search's own verdict was reached partly through noise.

**So what.** Up to this point every case of carry-over was reuse of a finished part. We had not seen a task get easier because the network had learned something general. A likely cause on the task ladder is that with one layer of hidden neurons a new neuron can read only the inputs, so it cannot be built on top of an old neuron (note 3 of the Theory notes page). Two later findings moved this. Letting new hidden neurons read old hidden neurons halved what the bracket tasks need ([finding B6](#b6)), and teaching the four bracket tasks in turn on one network, with practice on old tasks, cost less in total than four separate networks ([finding K1](#k1)).

**Records.** `gr014-carry-over`, `t009-bridge-cost` (`growing_networks/work/tasks/t009_bridge_cost.py`), `t014-one-network-ladder`, `s100-search-with-carry-over` (`growing_networks/work/search/s100_register.py`).

<a id="b3"></a>
### Finding B3. A network that had learned tic-tac-toe reached a good level on a related falling-piece game in half the training games.

| | |
|---|---|
| **When** | 12 December 2026, about 11:53 UTC; round three |
| **Outcome** | Supports the hypothesis (conviction 2, in games) |
| **How sure** | Thin. There were three runs, one agent's code and a simple learner. |

**Where the research stood.** Until now carry-over had been measured only on tiny true-or-false and number tasks ([finding B1](#b1), [finding B2](#b2)). The project wanted to know whether the effect exists between games, which are closer to the real goal.

**Hypothesis.** A network that has learned tic-tac-toe has learned to see lines of marks on a board, so it should learn a related game that also needs lines of marks in fewer training games. This rests on conviction 2 and on the reuse seen in [finding B1](#b1).

**Experiment.** The agent `bridge` used self-play: the network plays itself, and learns the value of the position after its own move, using a one-move lookahead, and exact results at the end of a game. The network has a body of two convolution layers of 8 channels, whose weights fit any board size, and a head of 16 hidden neurons that is new for each game. The related game, called drop-three here, is played on a 4 by 4 board, needs three in a row, and pieces fall to the bottom of a column. The score is exact: the share of all reachable positions (4,520 for tic-tac-toe, 23,930 for drop-three) where the move chosen keeps the result that perfect play would reach. The network first trained on 60,000 games of tic-tac-toe, and then on drop-three, and was compared with a network that started drop-three from random weights. Three runs from different random starts (three runs, the seed numbers 0 to 2 fixing the random starts). A second test then moved on from drop-three to Connect Four, judged on a fixed ladder of 168 games against perfect-play programs.

**Result.**

| Measure | After tic-tac-toe | From nothing |
|---|---|---|
| Games to reach a score of 0.95 on drop-three, median (`exp-052`) | 5,760 (runs: 7,040, 3,840, 5,760) | 11,520 (runs: 11,520, 7,680, 12,800) |
| Games to reach 0.97 | 14,720 | 21,760 |
| Games to reach 0.90 | 1,280 to 1,920 | 2,560 to 4,480 |
| Score on the Connect Four ladder after about 50,000 games (`exp-053`) | 0.039 to 0.054 | 0.057 |

The network that had learned tic-tac-toe was faster on 3 of 3 paired runs. In the Connect Four test every arm ended between 0.01 and 0.10, so no difference could be seen.

**So what.** Carry-over between games exists in this small case, about two times fewer games. Two limits stand. The 60,000 games spent on tic-tac-toe are not counted in the saving. And the step up to Connect Four could not be measured, because 50,000 games is too few for that game. [Finding B8](#b8) made the next attempt with a longer run and a finer yardstick.

**Records.** `exp-050` to `exp-054` (`.worktrees/bridge/growing_networks/work/bridge/exp052.py`, `exp053.py`; main record `growing_networks/records/experiments.jsonl`).

<a id="b8"></a>
### Finding B8. Learning a small game first gave Connect Four an early head start that faded, and counting the cost of the small game removed it.

| | |
|---|---|
| **When** | 12 December 2026, about 23:03 UTC; round four |
| **Outcome** | Mixed |
| **How sure** | Fair. There were three paired runs, a reduced search of 50 positions per move, and runs capped at 2,400 Connect Four games. |

**Where the research stood.** [Finding B3](#b3) had shown a saving between two small games but could not measure the step to Connect Four. Round four tried again on Connect Four itself, with a longer run.

**Hypothesis.** A network that has first learned three in a row on a 4 by 4 board will reach a given Connect Four level in fewer Connect Four games than a network from random weights. This rests on [finding B3](#b3) and on conviction 2.

**Experiment.** One network, with every weight shared between the two games, trained on the small game (the 4 by 4, three in a row, pieces falling) up to a cap of 3,000 games, and then on Connect Four. It was compared with a network from random weights. Both used the same recipe, in which each move is chosen after a search of 50 positions (the champion's recipe uses 200). Connect Four strength was read on the fixed ladder of 168 games against perfect-play programs that look 1 to 6 moves ahead, scored by the share of points won, with the average of two successive tests used to say when a level was reached. Three runs from different random starts for each arm.

**Result.** Connect Four games needed to reach a ladder score of 0.20:

| Run | With the small game first | From random weights |
|---|---|---|
| Run 1 | 1,200 | 1,600 |
| Run 2 | 600 | 2,200 |
| Run 3 | 1,200 | 1,600 |

The head start was also there at 0.10 (median 400 games against 800). By 2,400 Connect Four games the networks from random weights were level or ahead on all three runs (solver ladder scores 0.351, 0.295 and 0.399 against 0.312, 0.292 and 0.378). The 3,000 small-game games cost about as much compute as 1,400 to 1,800 Connect Four games, so counting them the saving to 0.20 is about zero. After Connect Four training the small game had fallen from 0.92 to 0.94 to about 0.80 (the exact score: the share of the 23,930 reachable positions where the move keeps the perfect-play result). In a single run (`exp-061`) both games were trained in turns: each round had 50 small-game games and then 200 Connect Four games. The small game was held at 0.833 and Connect Four was not slowed (0.259 against 0.244).

**So what.** Carry-over between games is real early on, as [finding B3](#b3) found with a simpler learner, and it is not yet a saving. Training one network on two games in turns held part of the first game, which led to [finding J8](#j8).

**Records.** `exp-060-small-game-first`, `exp-061-interleave-games`; code `.worktrees/games/experiments/games_run.py`; tables from `swarm/agents/games/analyze.py`.

<a id="j8"></a>
### Finding J8. One network can hold a small game while learning Connect Four, but holding it slowed Connect Four, and the head start is not a saving.

| | |
|---|---|
| **When** | 13 December 2026, about 01:30 UTC; round five |
| **Outcome** | Mixed |
| **How sure** | Fair. There were three runs per arm, at most 4,000 games, and a smaller search than the champion's. The coordinator's reruns and tests agree. |

**Where the research stood.** [Finding B8](#b8) saw a head start that faded and a small game that was partly overwritten. The project owner's question was whether one network of fixed size can learn Connect Four and keep the earlier game above 0.90, without slowing Connect Four. This tests conviction 2 and also bears on conviction 1 (several skills in one set of neurons).

**Hypothesis.** If the network is given practice on the earlier game whenever it slips, it will keep the small game, and the head start will still show once all games are counted. This rests on [finding B8](#b8) and on the lessons idea (practice on old tasks while learning a new one).

**Experiment.** The agent `games` used the small game (4 by 4, three in a row, pieces falling), whose score is exact: the share of all 23,930 reachable positions where the move keeps the perfect-play result. Three arms with three runs each used a search of 50 positions per move. (1) Connect Four alone from random weights. (2) Small game first, then a fixed share of small-game games: each round 50 small-game games and 200 Connect Four games. (3) Small game first, then lessons: every 200 Connect Four games the small game is tested, and if its score is below 0.93, the network trains on the positions it got wrong, alongside a normal Connect Four batch, until it reaches 0.95 or 6 blocks of 30 steps have passed. The score for Connect Four is the 168-game solver ladder with no search at move time. A finer yardstick was added: the win rate against the programs that look one and two moves ahead, 400 games each.

**Result.**

| Arm | Small game at the end | Connect Four ladder score at 3,200 games | at 4,000 games |
|---|---|---|---|
| Connect Four only, from random weights | not taught | 0.384 | 0.423 |
| Small game first, then a fixed share of small-game games | 0.80 to 0.83 | on pace at 1,600 games (0.26 to 0.32 against 0.19 to 0.28) | not run |
| Small game first, then lessons | 0.972 to 0.977 | 0.286 | 0.256 |

- **Lessons held the small game.** It stayed at or above 0.93 on every test but one. The coordinator's rerun of three cycles from a different random start held it at 0.957 to 0.958.
- **Lessons slowed Connect Four.** Connect Four was behind from random weights on all three runs at 4,000 games. The cause was not separated. The coordinator's short rerun could not check this, because it stops at 600 games.
- **The head start was not a saving.** Counting the 3,000 small-game games played first, a solver ladder score of 0.20 was reached after 5,200 to 6,000 games, against 1,600 to 2,200 from random weights.
- **Three games on one network** (tic-tac-toe, the small game, Connect Four; one run): scores of 0.8996 and 0.955 on the first two, and a Connect Four solver ladder score of 0.092 after 800 games. Tic-tac-toe is the easiest to overwrite.

**So what.** The same pattern as on the task ladder ([finding J7](#j7)): earlier learning can be kept, but so far it does not make the next thing cheaper once its own cost is counted. The repair also uses a perfect solver for the small game, which Connect Four does not have. The next thing to try is a repair that uses only the network's own play, and a smaller repair that might keep the early head start.

**Records.** `exp-062-interleave-three-seeds` (the registered name), `exp-063-mixed-lessons-games`, `exp-064-head-start-saving`, `exp-065-three-games-one-network`; code `.worktrees/games/experiments/games_run.py` and `games_three.py`; tables `swarm/agents/games/analyze5.py`. The coordinator ran all 338 tests of the code and they passed.

---

<a id="o3"></a>
### Finding O3. A network that has learned one small game plays a second game well before playing it at all, and learns it in about a tenth of the games, when the two games share the rule for winning; when the winning rule changes, nothing carries over.

| | |
|---|---|
| **When** | 13 December 2026, about 23:10 UTC; round ten |
| **Outcome** | Supports conviction 2, within a stated limit |
| **How sure** | Fair to solid: six runs per arm from different random starts, exact scores, ranges that do not overlap, a control that rules out a mere head start, and the coordinator's repeat from two other random starts agreed. One network design and one learning setting were used. |

**Where the research stood.** Conviction 2 says that a network which has learned related tasks learns the next one with less work. Between games the evidence was thin and pointed both ways: a first result with three runs that did not count the cost of the first game ([finding B3](#b3)), then a head start that faded ([finding B8](#b8)), then no saving once the first game was counted ([finding J8](#j8)). Two rounds of Connect Four experiments had also shown that two runs of the same design differ by more than most effects we were looking for ([finding K7](#k7), [finding L7](#l7)). The project owner called transfer between games a key milestone and asked us to find out whether we had it, and what its limits are.

**Hypothesis.** We expected that a network which has learned one game reaches a set level on a related second game in fewer games than a network starting from nothing, by more than the difference between two runs of the same kind. This rested on [finding B3](#b3) and [finding B8](#b8). We did not know whether the gain would last or survive counting the first game.

**Experiment.** The games were small enough to repeat many times and to solve exactly: tic-tac-toe (three in a row, pieces placed anywhere on a 3 by 3 board); three in a row with pieces that fall to the bottom of their column, on boards 3 wide by 4 high, 4 by 4 and 5 wide by 4 high; and four in a row with falling pieces on a 4 by 4 board. The network was one whose weights do not depend on the size of the board. The **exact score** of a network on a game is the share of all positions in which the move it chooses keeps the best result that perfect play allows; 1.0 is perfect, and higher is better. A network was taught a first game until its exact score reached 0.95, then moved to a second game with its weights left open (free to change). We counted the games it had to play on the second game to reach set scores. Every arm had six runs from different random starts. Three kinds of pair were tried: the same rules on a different size of board; a different way of placing pieces; and a different number in a row needed to win. The control taught the "first game" for the same length with the winner decided at random, so that the network trained equally long and learned nothing true.

**Result.**

| Second game, and what came before it | Exact score on the second game before playing it (higher is better) | Games played on the second game to reach an exact score of 0.95 (fewer is better), median and range of six runs |
|---|---|---|
| Three in a row on a 4 by 4 board, from nothing | about 0.80 | 5,920 (4,480 to 9,600) |
| The same, after three in a row on a 3 by 4 board (a change of board size) | 0.92 to 0.97 | 320 (320 to 320) |
| The same, after tic-tac-toe (a change in how pieces are placed) | 0.92 to 0.97 | 640 (320 to 960) |
| The same, after a "first game" with the winner decided at random (the control) | about 0.80 | 6,560 (3,200 to 12,160) |
| Four in a row on a 4 by 4 board, from nothing, to reach 0.90 | about 0.78 | 6,880 (5,120 to 10,560) |
| The same, after three in a row on the same board (a change in the winning rule), to reach 0.90 | 0.81 | 6,240 (3,200 to 7,040): no gain |

The coordinator repeated the first lines from two other random starts. The carried network scored 0.955 and 0.951 on the bigger board before playing a game there, and 0.833 and 0.825 on four in a row. A network from nothing had reached only 0.873 and 0.850 after 2,000 games.

![Exact score against games played on the second game, one line per run](images/transfer_curves.png)

- **It is transfer and not a head start.** After a first game with random winners there was no gain at all.
- **The gain does not last for ever.** All the lines join above 0.97 by about 10,000 games, and after 20,000 games the carried networks stand at 0.987 against 0.980 from nothing. Having learned the first game makes the second quicker to learn; it does not make the network end up better.
- **Counting the first game.** If only the second game is wanted, there is no saving: learning tic-tac-toe first and then the 4 by 4 game took 11,840 games in total against 5,920 from nothing. If both games are wanted, one network needed 0.42 to 0.74 times as many games as two separate networks, which is good. But the first game's score then fell to 0.81 to 0.89 unless it was practised now and then.
- **What carries.** The early layers of the network, which look for patterns of pieces, hold most of the gain: carrying them over reached 0.95 in 960 games, and carrying only the last layers took 3,680. Locking the carried layers, so they could not change, hurt.
- **A third game.** After three earlier games, four in a row reached 0.90 in 2,560 games against 6,880 from nothing, but there was no gain at 0.95.

**So what.** We do have transfer between games, and its limit is clear. When the second game shares the first game's rule for winning, the network already plays it well and learns it in about a tenth of the games. When the rule for winning changes, here from three in a row to four in a row, nothing carries over, even on the same board. This agrees with what was found on exact tasks: a new task that can be answered from what the network already has is learned quickly ([finding B1](#b1)), and one that needs something new gets no help ([finding B2](#b2)). It also explains why moving from a small game to Connect Four gave only a fading head start ([finding B8](#b8)): Connect Four needs four in a row, and the small game taught three. The next question is how to make the idea of "a line of my pieces" carry over when its length changes. One caution: the network used here reads any size of board in the same way by design, and that may be why a change of board size was nearly free.

**Records.** `exp-120` to `exp-125` (registry in the games working copy); code in `growing_networks/work/transfer/`; tables in `swarm/agents/transfer/out/analysis.txt`; handoff `swarm/agents/transfer/handoff.md`; all 338 tests of the game code pass.

<a id="p7"></a>
### Finding P7. Nothing we tried made three in a row carry over to four in a row: telling the network the line length, repeating its detectors and giving it a layer that counts runs all left it barely above random play on the new game.

| | |
|---|---|
| **When** | 14 December 2026, about 01:20 UTC; round eleven |
| **Outcome** | Not yet (conviction 2, between games whose winning rule differs) |
| **How sure** | Good that the carry-over fails: five designs, six runs each, and the coordinator's run on another random start agreed. Fair that the networks ignore the length they are told. |

**Where the research stood.** [Finding O3](#o3) showed that a network which has learned one small game learns a second in about a tenth of the games when the two share the rule for winning, for example the same game on a larger board. When the winning rule changed, from three in a row to four in a row, nothing carried over. The project owner holds that related tasks must make the next task cheaper (conviction 2), and three in a row is plainly related to four in a row. The question was whether the network was missing a way to hold "a line" apart from "how long".

**Hypothesis.** We expected that a network told the winning length as an input, or built so that the idea of a line is kept apart from its length, would carry what it learned on two and three in a row to four in a row. This rested on [finding O3](#o3) and on [finding J6](#j6), where a written instruction let a network answer tasks it was not trained on.

**Experiment.** The agent `linelength` used a 4 by 4 board where pieces fall to the lowest empty cell and the first player to get k in a row wins, with k of 2, 3 or 4. Each game is solved by search, so the best result from every position is known. The **exact score** is the share of positions in which the network's move keeps the best result that perfect play allows; 1.0 is perfect, and choosing moves at random scores 0.769 on four in a row. The aim was 0.90 on four in a row before the network had played it. Five networks were tried, all ordinary PyTorch modules: the plain network of finding O3; one given the length k as an extra input; one whose pattern detectors are applied repeatedly, so that a detector for three can be reused inside four; one with a layer that counts the length of unbroken runs; and one where that layer also compares the run with k. Each was taught the shorter games and then given four in a row. A control taught the shorter games with the winner decided by a coin flip, to show what mere training gives. Every arm had six runs.

**Result.**

| Network, taught two and three in a row first | Exact score on four in a row before playing it (random play scores 0.769; the aim was 0.90) | Good or bad |
|---|---|---|
| Any network taught nothing | 0.77 | The same as random play |
| Plain network | 0.816 | Bad: barely above random play |
| Told the length as an input (best arm) | 0.836 | Bad |
| Repeated detectors | 0.812 | Bad |
| Layer that counts runs | 0.818 | Bad |
| Layer that counts runs and compares with the length | 0.815 | Bad |
| Coin-flip control | 0.76 to 0.77 | No gain, as it should be |

- **No design needed fewer games to reach 0.90 on four in a row** than a network started from nothing. Most runs of both kinds did not reach 0.90 within 9,000 games.
- **The networks barely use the length they are told.** On four in a row, telling the network "three" or "four" changed its play by less than 0.01. They learned "a line of at least three" as a single thing.
- **Carry-over ran the other way.** A network taught two and four in a row, then asked for three in a row, which it was never taught, scored 0.856 before playing against 0.68 from nothing, and reached 0.90 in 320 games against 1,920 to 3,200. A control showed that this came from having learned four in a row, not from the length input: a network taught only four in a row did as well. The longer line helps the shorter one, and not the reverse.

The coordinator ran the agent's check on another random start: 0.830 for the network taught two and three in a row, against 0.771 for one taught nothing, which agrees. All 346 tests of the games code pass, and the code is now on the `research` branch.

![Exact score while learning the new game, one line for each run](images/linelength_curves.png)

How to read the picture. Each line is one run. The left edge of a line is the exact score before the network has played the new game, and the dotted line is the aim of 0.90. In the first three panels the new game is four in a row, and the lines taught shorter games first start only a little above the lines taught nothing. In the fourth panel the new game is three in a row, and the networks taught four in a row first start higher and reach 0.90 sooner. In the legends, `plain` is the plain network, `kin` is the one told the length, `rec` has repeated detectors, `run` counts runs, and `runk` counts runs and compares with the length. `scratch` means taught nothing first, and `rw` marks the coin-flip control.

On the rule of no outside hands: the length reaches the network only as an input. The order of teaching and when each stage stops were fixed by the agent beforehand, not chosen by the learner.

**So what.** Putting a count of run length inside the network was not enough, and neither was telling it the length. What the network learns on three in a row is "three is enough", and that is wrong on four in a row, so it has to be unlearned. The other direction works because a network that can see a line of four can already see the three inside it. This matches the definition of "builds on" in this project: three in a row is contained in four in a row, so four helps three. For conviction 2 the lesson is to teach the task that contains the others first, or to find a way of learning a line so that its length is truly a separate input, which has not been found.

**Records.** `exp-130` to `exp-134` (the first four recorded as refuted, the fifth as supported); code in `growing_networks/work/linelength/` (`llib.py` holds the networks, `show_wrong.py` a three-minute check); tables in `swarm/agents/linelength/out/analysis.txt`; handoff `swarm/agents/linelength/handoff.md`.

<a id="q1"></a>
### Finding Q1. Across 51 links of the task bank, teaching the simpler task first cut the exposures needed for the complex task on about one link in five and raised them on one in three, and it made the complex task more durable on only two links; the help came where the complex task is the simpler task with more items.

| | |
|---|---|
| **When** | 16 December 2026, about 00:35 UTC; round twelve |
| **Outcome** | Not yet (conviction 2), with the first map of where a simpler task helps |
| **How sure** | Good on the links that help: 12 random starts on every link, 40 new random starts on the 17 best, and the coordinator's ten others agreed. Fair on the general picture, because it comes from one learner that has no instruction, reads each task's answer from neurons the program looks up, and memorises most of its tasks. |

**Where the research stood.** The project owner holds that a network which has learned related tasks learns the next related task with less work (conviction 2), and asked for a plain test of it: teach the complex task alone, or teach a simpler related task first, and count the questions needed for the complex task and how well it lasts. Until this round the evidence rested on a few cases: a task that can be read off what the network already has is learned about twenty times faster ([finding B1](#b1)), a later bracket task needs fewer training steps on a shared network ([finding K1](#k1)), and one game helps another when the rule for winning is shared ([finding O3](#o3)). The task bank now records 77 links of the form "task B builds on task A", each checked on every question, so the test could be run widely for the first time.

**Hypothesis.** We expected the simpler task first to reduce the exposures for the complex task on most links, and to make the complex task more durable. This rested on [finding B1](#b1) and [finding K1](#k1).

**Experiment.** The agent `stepping` took 70 links from the bank, in 12 skills. An **exposure** is one showing of one question, with its right answer, during learning. For each link it ran three arms on one learner. Arm A taught the complex task from nothing. Arm B taught the simpler task first, then the complex task. Arm C taught an unrelated task of about the same length first, to show what mere earlier training gives. The learner was one network with one layer of hidden neurons (a hidden neuron sits between the inputs and the answer), starting with 16 and adding neurons when learning stalled, with every weight free to change. A third of the complex task's questions were held back, which means kept out of training, to measure **held-back accuracy**. **Durability** is the share of the complex task's questions still answered right after three other tasks are then taught with no practice of it. Nineteen links were too easy to measure, because the complex task alone needed fewer than 10 training steps. That left 51 links, with 12 random starts each. The 17 complex tasks that looked best were then run again on 40 new random starts.

**Result.** The ratio in this finding is the exposures to learn the complex task after the simpler task, divided by the exposures to learn it from nothing. Below 1 means the simpler task helped.

| Over the 51 links | Figure | Good or bad |
|---|---|---|
| Middle ratio with the simpler task first | 1.11 | Slightly bad: on the middle link the simpler task first cost more |
| Middle ratio with an unrelated task first | 1.07 | Slightly bad, and about the same |
| Links with a clear saving (ratio below 0.8) | 10 | Good, on those links |
| Links made clearly dearer (ratio above 1.25) | 17 | Bad |
| Links where the simpler task plus the complex task cost fewer exposures in all than the complex task alone | 7 | Good, on those links |
| Durability of the complex task, nothing first / simpler task first / unrelated first | 0.41 / 0.42 / 0.42 | Poor in every arm: three later tasks wipe out more than half |
| Links where the complex task was memorised (held-back accuracy no better than always giving the commonest answer) | 33 | Bad: most tasks were learned as lists |

The links that held up on 40 new random starts:

| Simpler task, then complex task | What the two tasks are | Exposures for the complex task: nothing first / simpler first / unrelated first | Ratio (below 1 is good) |
|---|---|---|---|
| `or3`, then `or4` | "is any of three inputs on?", then the same for four | 44 / 11 / 22 | 0.33 |
| `and3`, then `and4` | "are all three inputs on?", then the same for four | 44 / 11 / 22 | 0.37 |
| `max3`, then `max4` | the largest of three numbers, then of four | 6,925 / 3,163 / 7,866 | 0.52 |
| `count4`, then `parity4` | how many of four inputs are on, then whether that count is odd | 110 / 55 / 77 | 0.52 |
| `full_rows`, then `any_row_full` | how many rows of a grid are fully lit, then whether any is | 12,787 / 7,331 / 13,469 | 0.55 |
| `n_compare`, then `n_equal` | which of two numbers is bigger, then whether they are equal | 1,075 / 666 / 1,161 | 0.57 |
| `two_steps`, then `three_steps` | where a ball is after two steps, then after three | 9,180 / 6,910 / 10,965 | 0.68 |

- **What the helpful links share.** The complex task asks about the same inputs as the simpler one, or is the simpler task with more items, and the simpler task is not much easier than the complex one. Where the simpler task needed more than half the complex task's exposures, the middle ratio was 0.79; where it was much smaller, 1.12.
- **Where it did not help.** A small, easy task followed by a long new calculation: adding two numbers before adding three (ratio 1.00), bracket task 1 before bracket task 2 (1.01). The coordinator's repeat gave the same two figures.
- **The bank's map does not predict help.** By the map, every one of the 51 links is a "builds on" link. The kind of link made no difference either.
- **Durability rose on two links only**: by 0.14 for "after two steps, then after three" and for subtraction before absolute difference. On the first of these the complex task was memorised (held-back accuracy 0.0), so what lasted was a list and not a rule.
- **The quick test of [finding O1](#o1) is a weak guide here.** Asked before teaching whether the simpler task would help, it was right 7 times and raised 24 false alarms.
- **The best case does not pay for itself.** The two-step task cost 16,544 exposures to learn, to save about 2,270 on the three-step task.

The coordinator ran the agent's check on ten other random starts: ratios 0.25 for `or4`, 0.42 for `max4` and 0.69 for `three_steps`, which agree.

**So what.** The conviction is not met by this learner on most links, and the reason is visible in how the learner is built. A complex task "builds on" a simpler one when its answer can be made from the simpler task's answer plus one small rule. This learner never gets to use the simpler task's answer: it learns the complex task as a fresh job on the same hidden neurons. Help appeared only where the complex task is nearly the same job again. Two earlier results show the other way: when a new task could read the old task's answer directly, it was learned about twenty times faster ([finding B1](#b1)), and reading old answers cost 0.18 times separate networks on a chain ([finding M6](#m6)). The next test should give the complex task a way to call on the simpler task's answer, and should use a learner that learns rules and does not memorise ([finding P6](#p6)), since a memorised list has nothing in it for a later task to use. Durability needs its own work: nothing here protects a task once practice stops.

Under the rule of no outside hands this experiment falls short on three of the ten questions: there is no instruction, the program looks up each task's answer neurons, and compute was counted by formula. Every task came from the bank, so nothing false was taught.

**Records.** `st001` (recorded as refuted: the agent expected more help than it found), `st002`, `st003` and `st004`; code and every run in `growing_networks/work/stepping/` (`st.py` is the learner, `main_table.md` has all 70 links); handoff `swarm/agents/stepping/handoff.md`, whose section 12 is a one-minute check on new random starts.

<a id="r2"></a>
### Finding R2. When a later task may read the answers of earlier tasks, the simpler task informed the complex task on 13 of 51 pairs, against 5 for a learner that reads nothing; the gain came where the simpler task's answer is a step inside the complex task's answer, and much of the rest of the saving was spare room.

| | |
|---|---|
| **When** | 16 December 2026, about 02:55 UTC; round thirteen |
| **Outcome** | Supports conviction 5 and conviction 2 where the simpler answer is a step of the complex one; not yet in general |
| **How sure** | Good on the pairs that are informed: 12 random starts on 51 pairs, 40 new random starts on 13 of them, and the coordinator's twelve other starts agreed on 8 of 9 pairs. Fair on the general picture, because the learner locks earlier tasks, has outside hands (stated below), and still memorises most tasks. |

**Where the research stood.** [Finding Q1](#q1) ran the owner's two-arm test on 51 pairs of tasks from the task bank and found that the simpler task first helped on about one pair in five. It named the obstacle: the learner could not use the simpler task's answer; it learned the complex task as a fresh job on the same neurons. The owner's definition is that task A **informs** task B when, once A is learned, B takes fewer exposures (an exposure is one showing of one question), measured against an unrelated true task taught first. [Finding Q7](#q7) added a warning: in a network that has grown, spare neurons alone make a later task cheaper, so a second control is needed.

**Hypothesis.** We expected that if a later task can call on what an earlier task learned, the simpler task first would inform the complex task on most pairs. This rested on [finding B1](#b1) (a task that could read an old answer was learned twenty times faster) and [finding M6](#m6).

**Experiment.** The agent `callon` built a network as a list of blocks, one block of neurons for each task taught. A new block may read the question's inputs and the outputs of earlier blocks, and learning sets which of them it uses; nothing outside chooses. A block is locked once its task is learned, so earlier tasks cannot be forgotten. Four versions were compared: the new block reads earlier hidden neurons and earlier answers; reads earlier answers only; reads nothing from earlier blocks; reads everything with nothing locked. The same 51 pairs as finding Q1 were used, with 12 random starts each, and three arms: the complex task alone; the simpler task first; an unrelated task first. A fourth arm put a random, untaught block of the same size first, to measure what spare room alone gives. "A informs B" was counted only where the simpler task clearly beat both controls.

**Result.** The ratio is exposures to learn the complex task, divided by exposures to learn it alone. Below 1 is good.

| Measure, over the 51 pairs | Reads earlier hidden neurons and answers | Reads earlier answers only | Finding Q1's learner, which reads nothing |
|---|---|---|---|
| Ratio after the simpler task (middle pair) | 0.71 | 0.89 | 1.11 |
| Ratio after an unrelated task | 0.77 | 0.91 | 1.07 |
| Ratio after a random untaught block | 0.84 | 0.91 | not run |
| Pairs where the simpler task informs the complex one | 6 | 13 (best) | 5 |
| Pairs made clearly dearer by the simpler task | 7 | 2 (best) | 17 |
| Pairs where the simpler task pays for itself in exposures | 24 | 20 | 7 |
| Learning compute ratio against separate networks (below 1 is good) | 1.52 (bad) | 1.10 (slightly bad) | not measured |
| Memory ratio against separate networks | 1.69 (bad) | 1.15 | not measured |

- **Reading earlier hidden neurons gives the biggest saving, but most of it is spare room.** A random untaught block gave 0.84 where the simpler task gave 0.71. Reading only answers leaves little spare room (both controls 0.91), so its wins are real.
- **Where the simpler task informs.** The 13 pairs are those where the simpler task's answer is a step inside the complex task's answer: counting four inputs, then "is the count odd?" (ratio 0.21 on 40 new random starts); which of two numbers is bigger, then "are they equal?" (0.31); how many rows of a grid are full, then "is any row full?". On 13 chosen pairs and 40 new random starts the middle ratio was 0.59 against 0.90 for both controls.
- **Reading is what saves.** A version that cannot read earlier blocks gave 0.98.
- **It did not make learning deeper.** Held-back accuracy on the complex task was 0.57 alone and 0.60 after the simpler task; 34 of 51 complex tasks were still memorised.
- **Chains.** Along chains of three to seven tasks the last task needed 0.55 of its exposures alone, but unrelated tasks first saved as much on the counting chains. The snowball is not shown.
- **Locking has a price.** Three pairs that helped in finding Q1 (largest of three numbers then of four; a ball after two steps then three) no longer helped, because a locked earlier block cannot be adapted. With nothing locked, the complex task after the simpler one was less durable (0.31 against 0.60 alone). With locking, durability is 1.00 by construction.

The coordinator ran the agent's check on twelve other random starts: the simpler task clearly beat both controls on 8 of 9 pairs (ratios 0.18 to 0.61 against 0.50 to 1.29 for the controls). That agrees.

Outside hands, declared by the agent: a table saying which answer neurons belong to which task; the order of tasks; padding of inputs. The learner fails four of the ten questions of the rule of no outside hands. Every task taught was true.

**So what.** The obstacle named in finding Q1 was real: letting a later task read earlier answers raised the count of informed pairs from 5 to 13 and almost removed the cases where the simpler task hurt. It also sharpens what "simple first" needs. It works when the simpler task's answer is a step the complex task would otherwise have to work out for itself, which is the first of the three conditions the literature gives. It is not yet a snowball: along chains the gain was no better than spare room, held-back accuracy did not rise, and total compute is still a little above separate networks. Two things to build next: a gate, set by neurons, that chooses which earlier answers to read, so that reading stays cheap as tasks multiply; and a way to adapt an earlier block without forgetting it.

**Records.** `call001` to `call007` (`call003`, `call005`, `call006` supported; `call001`, `call002`, `call004`, `call007` refuted against the agent's predictions of larger gains); code in `growing_networks/work/callon/` (`call.py` is the learner); handoff `swarm/agents/callon/handoff.md`, whose section 7 is a 33-second check.

<a id="part-3"></a>
## Part 3. How the network learns: loss, growing, removing, kinds of neuron

This part asks how a network should be trained, and how it should be built up, so that it needs as little as possible. A network is made of neurons joined by connections, and each connection carries a number called a weight; training changes the weights. The part covers four things: the error measure that training tries to reduce (the loss), the rule that adds a hidden neuron when learning stops improving ("growing") and the rule that deletes neurons and connections that are not needed ("removing"), the kinds of neuron a network can be given, and the checks that the formal language can write the learning rules we use. Today the picture is this. Growing from nothing and then removing what is idle works on small tasks and gave the smallest known networks ([finding C2](#c2)). Growing has a weakness: a rule that judges a new neuron by how fast the training loss falls can choose a neuron that learns a shortcut ([finding N3](#n3)). Neurons that multiply two sums, and groups of neurons whose outputs are shares, make networks about half the size on the tasks that need them ([finding K5](#k5), [finding L2](#l2)). This part supplies the building blocks for the two convictions that [Part 1](#part-1) and [Part 2](#part-2) test, namely that shared neurons learn skills faster and with fewer neurons (conviction 1), and that learning related tasks makes the next one cheaper (conviction 2). Read [finding C2](#c2) first, then [finding C1](#c1), [finding K5](#k5), [finding L2](#l2), [finding M2](#m2) and [finding N3](#n3).

<a id="c2"></a>
### Finding C2. A network that adds a hidden neuron when learning stalls learns tasks that plain training cannot, and deleting the neurons and connections it did not need afterwards gave the smallest known network on 180 of 180 runs.

| | |
|---|---|
| **When** | 12 December 2026, about 01:00 UTC (the three experiments reported at 00:43, 00:54 and 00:59 UTC); rounds one and two |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid on true-or-false tasks of two and three inputs, because every claim was repeated on 100 to 180 runs; nothing here has been shown on a larger task. |

**Where the research stood.** The project started with a network that has no hidden neurons, and some tasks cannot be learned without one. The question was whether a network could add the missing hidden neuron by itself, and then give back what it did not need. This was the first experiment of the project, so no earlier finding led to it. The three experiments below were run in order, and each repaired a weakness of the one before.

**Hypothesis.** A network with no hidden neuron cannot learn "same" (are the two inputs equal?) or "different", because neither can be answered by adding up weighted inputs alone. We expected that a rule which adds one hidden neuron whenever the error stops falling would get out of the stall, and would add nothing on "and" and "or", which need no hidden neuron.

**Experiment.** The tasks were true-or-false tasks of two or three inputs, each with every possible question asked (for example "same", "different", "a equals b with c ignored", "b equals c", and "an odd number of the three inputs are true"). A task counts as learned when every answer has the right sign. The tests used tanh neurons, true and false written as +1 and -1, a learning rate of 0.5, and at most 6 hidden neurons. Each experiment used 10 or 20 runs, each from a different random start. Three experiments were registered, each with a written prediction:

- `g000` compared a network that adds neurons when stalled with one that never adds any (10 runs each).
- `gr005` compared two ways of giving a new neuron its starting weights, on five tasks with 20 runs each.
- `gr007` grew a network with the simple rule of `g000`, then deleted what was idle, on nine tasks with 20 runs each, and compared the result with the smallest known network for each task. That smallest network came from an exact search by the agent `tasks`. The number of hidden neurons in it is proven; the number of connections is proven when there is one hidden neuron, and for more hidden neurons the search covered only neurons that are fully on or off.

The project owner asked three questions about this finding. The answers below come from the code in `growing_networks/work/growth/` and the handoffs in `swarm/agents/growth/`.

*1. What are the criteria for removing?* Removal ran after the network had learned the task. There was one criterion, and no threshold on how idle a neuron or connection had to look. The code (`gr007_prune.py`) did this:

1. Rank the hidden neurons by how much switching each one off hurts. The measure is the fall in the share of questions answered right when that neuron's output is set to zero. The neuron whose loss hurts least comes first.
2. Take the first neuron in that order. Delete it with every connection that touches it. Then train the smaller network with ordinary gradient descent, with every remaining weight free to change, for at most 300 steps. Keep the deletion only if every question is answered right within those 300 steps (a network that is right straight away also passes). Otherwise put the neuron back and try the next one.
3. After every kept deletion, rank the neurons again and start over. Stop when no neuron can be deleted.
4. In the third arm only, do the same for connections: try the connections in order of the smallest absolute weight first, keep a deletion if the network re-learns within 300 steps, start over after each kept deletion, and stop when none can be deleted.

The cost of these trials, in training steps, was not measured.

*2. How are new neurons started?* Two ways were tested.

- **Plain start** (the rule of `g000` and `gr007`). The new neuron receives a connection from every input and a connection to every output, and each of these weights is a random number from a bell curve with spread 0.1, so the neuron starts almost silent. In `gr002` a larger spread of 1.0 made the one-neuron result more reliable (20 of 20 runs against 11 of 20 at 0.1), and a spread of 0.3 was fragile on three-input tasks.
- **Lined-up start** (the rule of `gr005`, borrowed from the cascade-correlation method of Fahlman and Lebiere, 1990). The code trains 24 candidate neurons for 80 steps each. Each candidate is fed by every input and every existing hidden neuron, and is trained so that its output moves together with the error the network still makes. The candidate that moves most together with that error is kept, together with its weights and bias. Its connections to the outputs start at +0.1 or -0.1, with the sign chosen so that the neuron reduces the error. The idea is that a small random neuron is nearly unrelated to an equality task's error, so it sits on a flat patch and never gets going.

*3. What was our policy?* The rule we ended round two with (handoff of `growth`, written 12 December 2026, 01:11 UTC) is: when the error has fallen by less than 1% over 50 divided by the learning rate steps (100 steps at rate 0.5), and the size of the gradient is not more than 1.05 times its size 25 divided by the learning rate steps earlier (50 steps), and the task is not learned, add one neuron with the lined-up start. The gradient test is there because a flat patch can look the same as a network that is simply full, and on a full network the gradient stays at or falls to zero. The simpler test of `g000` omitted the gradient clause and waited 200 steps. After the task is learned, delete neurons and then connections as described under question 1. Two caveats apply. The lined-up start and the deletion were tested in separate experiments, and no experiment combined them; `gr007` grew with the plain start. The false-add rate of the final rule on a network that already had its neuron was 5% at rate 0.5 and 15% at rates 0.2 and 0.1 (`gr010`, 20 runs each), and that was not solved.

**Result.**

| What was compared | Learned | Hidden neurons at the end |
|---|---|---|
| "Same", with growing (`g000`) | 10 of 10 runs | 1 neuron on 6 runs, 2 on 2 runs, 3 on 2 runs |
| "Same", with no growing | 0 of 10 runs | none |
| "Different", with growing | 10 of 10 runs | the same counts as "same" |
| "And", "or" and the two three-input logic tasks, with growing | 10 of 10 runs each | 0 on every run |
| Five tasks, plain start, spread 0.3 (`gr005`) | 97 of 100 runs ended with exactly one hidden neuron | |
| The same five tasks, lined-up start (`gr005`) | 100 of 100 runs ended with exactly one hidden neuron, median 105 steps, of which 100 were the wait | |

After growing with the plain start (`gr007`), the networks averaged 2.0 hidden neurons on "same" and "different", 2.15 on "a equals b" and 2.05 on "b equals c", and 1.55 on three-input parity. Deleting neurons brought every task to the smallest known number of hidden neurons, on 180 of 180 runs, with every task still learned. Deleting neurons alone left 2 connections too many on "a equals b" and "b equals c". Deleting connections as well reached the smallest known number of both neurons and connections on all 180 runs (1 hidden neuron and 5 connections for the equality tasks, 1 and 7 for parity, and no hidden neuron for "and", "or" and the two three-input logic tasks). The growing step alone reached the smallest known network on only 103 of the 180 runs.

**So what.** Growing is a reliable way to find the number of neurons a task needs, and removing is a reliable way to give back what growing over-supplied. This is the method that later findings build on, for example the growth with weight decay of [finding M2](#m2) and the choice of parts in [finding N3](#n3). It does not yet carry over to every setting: [finding C3](#c3) shows the growth rule failing in a game.

**Records.** `g000-grow-when-stuck` (`growing_networks/experiments/g000_grow_when_stuck.py`); `gr002` and `gr010` in `growing_networks/work/growth/`; `gr005-aligned-new-node` (`gr005_aligned_node.py`, with `align.py`); `gr007-grow-then-remove` (`gr007_prune.py`, helpers in `ma.py`). Handoff: `swarm/agents/growth/handoff.md`. Smallest-network table: `growing_networks/work/tasks/smallest_networks_summary.json`.

<a id="c6"></a>
### Finding C6. Plain training never learned the expressions with brackets, but a per-connection step size learned all 486 questions of the hardest one with 128 hidden neurons on 5 of 5 runs.

| | |
|---|---|
| **When** | 12 December 2026, about 04:04 UTC; rounds one and two. A second agent repeated it at 12:16 UTC (round three). |
| **Outcome** | Mixed |
| **How sure** | Solid, because two agents' code and the project's unchanged scorer agree on all five runs; the smallest working size is not known. |

**Where the research stood.** The project was building a ladder of 16 tasks, easiest first. The bracket tasks stopped the climb. In round one the network never learned bracket task 3, in which a question is an expression such as (2 - 1) x 2 or 2 - (1 x 2) over the numbers 0, 1 and 2, with one input that says which bracketing applies. It has 486 questions. We did not know whether the network lacked room or was trained badly.

**Hypothesis.** The tasks failed because of how the network was trained, not for lack of room. We expected that a step rule that gives every weight its own step size (Adam, which scales each weight's step by the recent size of its slope), together with more steps, would let networks of 64 to 128 hidden neurons learn every question.

**Experiment.** `t007` trained networks on bracket task 3 on 5 runs each from different random starts. Round one's plain gradient descent was run for 5,000 steps and for 60,000 steps. Adam was run on one layer of 128 hidden neurons, one layer of 64, two layers of 32, and three layers of 16. A second agent (`language`) then wrote the same step rule as data in the formal language, ran it on the same five starts as `l017`, and scored the networks with the project's unchanged scorer.

**Result.**

| Network and training | Runs that learned all 486 questions | Share of questions right (mean) |
|---|---|---|
| Plain descent, 5,000 steps | 0 of 5 | 0.712 |
| Plain descent, 60,000 steps | 0 of 5 | 0.856 |
| Adam, one layer of 128 neurons | 5 of 5 (in 5,850 to 13,550 steps) | 1.000 |
| Adam, one layer of 64 neurons | 0 of 5 | 0.980 |
| Adam, two layers of 32 neurons | 1 of 5 | 0.997 |
| Adam, three layers of 16 neurons | 0 of 5 | 0.991 |

The second agent's version learned all five runs, in 15,050, 9,400, 5,900, 7,400 and 7,650 steps, against 13,550, 9,550, 5,850, 7,300 and 7,600 for the first. Its registered prediction was that the step counts would agree to within 100 steps. They differed by more than 100 on 2 of the 5 runs (by 1,500 and 150 steps), so that experiment was recorded as refuted although every run learned. The two versions agreed on the weights to 10^-15 after 300 steps.

**So what.** The bracket tasks are hard because of the training rule, not because of the room: the same network that never learned them learns them when each weight has its own step size. The expectation that 64 neurons would be enough was not met in one layer. The smallest working size was unknown here. Later work found much smaller networks: 24 neurons for the same task with two layers and cross-entropy ([finding J5](#j5)), and 10 with product neurons ([finding L2](#l2)).

**Records.** `t007-brackets-room-or-training` (`growing_networks/work/tasks/t007_brackets_room_or_training.py`, table in `t007_table.txt`); `l017-step-rule-as-data-on-brackets` (`growing_networks/work/language/l017_bracket_step_rule_as_data.py`). Handoffs: `swarm/agents/tasks/handoff-round2.md`, `swarm/agents/language/handoff-round3.md`.

<a id="c1"></a>
### Finding C1. A network that was stuck with one question wrong learned all 12 test tasks on 120 of 120 runs, with no neuron added, once it was trained on an error whose pull does not fade.

| | |
|---|---|
| **When** | 12 December 2026, about 11:00 UTC; round three. A search over training rules found a second route at about 11:57 UTC. |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid, because it holds on 120 runs and in both ways of writing true and false, and the coordinator repeated it. |

**Where the research stood.** The growing rule of [finding C2](#c2) often stopped with exactly one question wrong, a flat output, and no way forward, even when the network already had the hidden neuron the task needs. This was called "wall one". We wanted to know whether the fault lay in the growing rule or somewhere else.

**Hypothesis.** The loss is the cause. Squared error pulls a weight in proportion to the output neuron's own slope, and that slope is almost zero once the output is pinned near +1 or -1, even if the answer is wrong. We expected that an error without the output's own slope would learn at least 95% of the 12 tasks at their smallest size, against under 70% for squared error. This is the pull that cross-entropy, the standard error for choosing between answers, gives. The expectation rested on the plateau seen in [finding C2](#c2), where a network that already had its neuron could not be told apart from a full network by the error alone.

**Experiment.** The test tasks were 12 true-or-false functions of three inputs, each needing exactly one hidden neuron, and the parity of four inputs, which needs two. Each network had its smallest known size, and nothing was grown. Each arm was run on 10 runs from different random starts per task (120 runs for the 12 functions), for at most 6,000 steps at rate 0.5. The arms were: squared error (the control); error without the output's own slope; the same with one randomly chosen hidden neuron given fresh random weights every 400 steps; squared error with a separate step size for each connection; and the first three again with true and false written as 1 and 0 instead of +1 and -1.

**Result.**

| Training | Of the 120 runs on the 12 functions, how many learned every question | Four-input parity with 2 hidden neurons, runs of 10 that learned |
|---|---|---|
| Squared error, true and false as +1 and -1 | 55.8% (6 of the 12 functions never) | 0 |
| Error without the output's own slope | 100% (120 of 120), median 60 steps | 7 |
| The same, with a fresh neuron every 400 steps | 100% | 10 |
| Squared error, a step size for each connection | 98.3% | 0 |
| Squared error, true and false as 1 and 0 | 72.5% | 0 |
| Error without the output's own slope, 1 and 0 | 100%, median 404 steps | 6 |
| The same, with a fresh neuron every 400 steps, 1 and 0 | 100% | 0 |

Six of the seven predicted parts held. The one that failed was parity with a fresh neuron when true and false are 1 and 0: that way of writing learns about seven times slower, so the 400-step restart cut runs short. A longer restart period was not tried. A second, independent route came from a search over thousands of training rules (`s202`): on three held-back functions the best rule learned all of them on 5 of 5 runs. The search found that two choices only worked together: calling a stall when the error falls by under 5% in 10 steps instead of 1%, and a smaller step (0.16 instead of 0.56). That route costs 4 to 7 times more compute than the search's other best rules on sequences of tasks. The project's notes say the coordinator repeated the main result on other random starts and found it held, but the repeat's numbers were not kept.

**So what.** The wall was a choice about how the task is posed to the learner, and it mattered more than any growing rule. Cross-entropy is now the default error. It also cut the climb up the task ladder from 99 hidden neurons to 30 ([finding J7](#j7)). The fix works with +1 and -1 and with 1 and 0, but about seven times slower with 1 and 0.

**Records.** `gr020-wall-one-fixed-size` (`growing_networks/work/growth/gr020_wall_one.py`); `s202-search-at-wall-one` (`growing_networks/work/search/s202.py`). Handoffs: `swarm/agents/growth/handoff-round3.md`, `swarm/agents/search/handoff-round3.md`.

<a id="c4"></a>
### Finding C4. Small tasks were learned with no error passed backwards, at less compute than any gradient rule the search tried, but only in the search agent's own fast code.

| | |
|---|---|
| **When** | 12 December 2026, about 11:43 UTC; round three |
| **Outcome** | Supports the hypothesis |
| **How sure** | Thin, because the result exists only in the search agent's fast engine and no other code has reproduced it. |

**Where the research stood.** The agent `search` was trying thousands of random learning rules to see whether the rules we had written by hand were the best available. Earlier, in round two, it had rediscovered the hand-written rules ([finding F1](#f1)). In round three it opened up new ways of changing weights, including rules that never pass an error backwards through the network (backpropagation, the usual way of finding how a hidden neuron's weights should change).

**Hypothesis.** A learner whose hidden neurons are never trained after they are created, and whose only learning is on the output's connections, can learn small tasks, because choosing a good random hidden neuron in the first place supplies the useful feature. Theory suggested this should stop working as the number of inputs grows.

**Experiment.** Each of about 40,000 random learning rules was run on 6 sequences of 4 to 8 three-input tasks, taught one after another, with one output neuron per task and at most 300 steps per task. The best 757 were run again from 4 fresh random starts, and the winners were tested on new, held-back sequences on 5 runs. The rule in question works as follows. Each new hidden neuron is the best of 32 random neurons, chosen by how well it fits the error the output still makes. It is never trained afterwards. Only the connections into the output neurons change, by the delta rule, which uses only the numbers at the two ends of a connection: the output's error times the activity at the other end. Compute is counted in connection uses, which includes every question asked in a test.

**Result.**

| Test | Tasks learned | Compute |
|---|---|---|
| New three-input sequences | 0.989 | 6,240 connection uses, against 8,510 for the best gradient rule and 9,051 for freeze-and-read |
| New four-input sequences | 0.992 | |
| 12 four-input tasks, up to 16 hidden neurons | 0.900 | |

Giving the same rule gradient steps made it worse on the larger tasks (0.692 against 0.900 on the 12 four-input tasks). A rule that jiggles each neuron's input sum and keeps what lowers the error, with no derivative anywhere, learned 0.988 of the tasks at 6.5 times the compute. Of the 50 best rules overall, 26 were of the no-backward-error kind. The experiment as a whole was recorded as refuted, because the prediction that an extra reward for shared neurons would raise sharing by at least 1.2 times reached only 1.13 times; the result above is the other part of the same experiment, which held.

**So what.** On small tasks, choosing good random neurons and training only the output's connections can be both cheaper and as accurate as gradient training. The result is not trustworthy until another agent's code reproduces it, and theory says it should fail as inputs grow. It has not been tried on bracket tasks or games.

**Records.** `s200-search-work-reuse-strength-rules-local` (`growing_networks/work/search/search3.py`, `final3.py`, `engine3.py`). Handoff: `swarm/agents/search/handoff-round3.md`.

<a id="c5"></a>
### Finding C5. One small rule applied at every neuron kept working when the network doubled in size.

| | |
|---|---|
| **When** | 12 December 2026, about 11:46 UTC; round three |
| **Outcome** | Supports the hypothesis |
| **How sure** | Thin, because the held-back sets were small and part of the lead may come from a second difference between the two rules. |

**Where the research stood.** The search of [finding C4](#c4) had also been asked for a different kind of rule: one rule, applied identically at every neuron, which looks only at that neuron. A rule that looks only at a neuron cannot be tied to a particular network size. The aim was to find out whether such a rule keeps working when the network grows.

**Hypothesis.** A local rule found on small networks keeps most of the lead of a whole-network rule on bigger tasks, and switching it off loses accuracy.

**Experiment.** The rule is run at every neuron every 5 steps and sees only that neuron's activity, the pull on the output it feeds, its outgoing weights to tasks already learned, and its age. It decides to freeze the neuron (a learned task depends on it), to remove it (idle, quiet and old enough), or to grow or recycle (the output it serves is wrong and its pull is not falling). It was found on three-input networks of at most 8 hidden neurons. It was then tested on 12 four-input tasks (two sequences) with up to 16 hidden neurons, and on 6 five-input tasks, on 5 runs each, against the best rule that looks at the whole network.

**Result.**

| Test | Local rule, share of tasks learned | Best whole-network rule |
|---|---|---|
| 12 four-input tasks, up to 16 neurons | 0.992 | 0.817 |
| 6 five-input tasks | 0.950 | 0.800 |

Switching the local rule off inside the same rule dropped it to 0.867, at three times the compute. The local rule costs about 3 times the compute of the best whole-network rule on small three-input sequences (28,897 against 8,510 connection uses). It only worked with sign-only steps (each connection moves a fixed amount in the direction of its pull); with ordinary gradient steps no local rule learned everything. The whole-network rule never lets a new task read old neurons, so part of the gap is reading and not locality.

**So what.** A single local rule is a plausible shape for a learning rule that must work at any size, which is the project's aim. It is not shown to be better than a global one until the reading difference is removed.

**Records.** `s201-local-rule-scales-ablations` (`growing_networks/work/search/s201.py`). Handoff: `swarm/agents/search/handoff-round3.md`.

<a id="c3"></a>
### Finding C3. In tic-tac-toe the rule that adds a neuron when learning stalls ended with a network that played worse than a network of fixed size, and the cause was not found.

| | |
|---|---|
| **When** | 12 December 2026, about 12:03 UTC (the experiments reported at 11:36 and 12:03 UTC); round three |
| **Outcome** | Against the hypothesis |
| **How sure** | Thin, because there were three runs per setting and the cause was not isolated. |

**Where the research stood.** [Finding C2](#c2) showed growing and removing working on tiny true-or-false tasks. The next question was whether the same idea works for a network that learns to play a game. The agent `bridge` used tic-tac-toe because its every position can be solved exactly.

**Hypothesis.** A head that starts too small and adds a neuron when learning stalls would end with a smaller network than a size guessed in advance. A fixed head of 2 neurons would be too small, and a fixed head of 64 would waste compute and still be larger than needed after removal.

**Experiment.** The network reads the board with two layers of 3 by 3 filters (8 channels each) and has a head of hidden neurons that scores the position after a move. It learns by playing itself for 60,000 games, on 3 runs from different random starts. The score is the share of all 4,520 reachable positions where the chosen move keeps the best result a perfect player could get. The growing rule starts at 2 head neurons and adds one when 8 checks in a row (5,120 games) bring no gain of 0.002 (`exp-051`); a second experiment waits only 3 checks (1,920 games) (`exp-054`). These were compared with heads of 2, 8, 16, 32 and 64 neurons.

**Result.**

| Head | Score |
|---|---|
| Grown, slow stall test (`exp-051`) | 0.90 to 0.94, ending at 4 to 6 neurons |
| Grown, faster stall test (`exp-054`) | 0.934 to 0.940, ending at 12 to 20 neurons |
| Fixed 16 neurons | 0.980 to 0.990 |
| Fixed 32 neurons | 0.984 to 0.986 |

Two of the grown runs ended on exactly the same score of 0.9400. Removing the least useful head neuron one at a time without retraining kept the score within 0.002 in 12 of 12 runs: 16 neurons became 10 to 11, 32 became 22 to 24, 64 became 44 to 50, and 8 became 1 to 4.

**So what.** Growing as we have written it does not carry over to this game, though removal does. The cause was not isolated. Two guesses were that late neurons are trained under a step size that has already decayed, and that the game has a plateau like the tiny-network wall of [finding C1](#c1). Neither was tested. Growing should not be assumed to work wherever the network is trained by self-play.

**Records.** `exp-051-ttt-grow-vs-fixed-then-prune` (`exp051.py`); `exp-054-ttt-grow-faster-and-sizes` (`exp054.py`), both in `growing_networks/work/bridge/` inside the worktree `.worktrees/bridge`. Handoff: `swarm/agents/bridge/handoff.md`.

<a id="c7"></a>
### Finding C7. The formal language can write the standard optimisers and reproduce PyTorch's weights to rounding.

| | |
|---|---|
| **When** | 12 December 2026, about 20:44 UTC; round four |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid, because two independent runs matched an outside reference. |

**Where the research stood.** The project describes learning rules in a small formal language so that a rule found by search can be compared fairly with the rules people use today. That comparison is only fair if the language can write the standard rules exactly. This was an open question at the start of round four.

**Hypothesis.** Each optimiser, written as rule state (numbers a rule keeps between steps) plus one update applied to every weight and bias, reaches weights within 1e-9 of PyTorch's own version after 100 steps from identical starting numbers. Rounding is about 1e-15, so 1e-9 leaves room for a real mismatch to show.

**Experiment.** Gradient descent, momentum, RMSProp, Adam, AdamW and sign descent were each written as a rule in the language. Each was run for 100 steps on the same small network and data as PyTorch's `torch.optim` (64-bit numbers), on 2 tasks and 5 random starts, which gives ten runs per optimiser. Sign descent has no PyTorch version, so its reference was a hand-written `torch.sign` step.

**Result.** The largest difference over every weight and bias in the 60 runs was 9.1e-15, which is rounding. The weights moved by at least 0.26 in every run, so the agreement is not the result of nothing happening. The coordinator repeated it on three fresh random starts with the same result.

**So what.** Any way of changing weights that people use today can be written in our system and compared with new rules fairly. Nothing had to be added to the language to say them.

**Records.** `l020-optimisers-vs-torch` (`growing_networks/work/language/l020_optimisers_vs_torch.py`). Handoff: `swarm/agents/language/handoff-round4.md`.

<a id="c8"></a>
### Finding C8. One connection with a delay is enough for a network to learn a first memory task.

| | |
|---|---|
| **When** | 12 December 2026, about 20:58 UTC; round four |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because there is one task, one agent's code, and a network that was extended beyond the project's standard one. |

**Where the research stood.** All earlier tasks were answered from the present inputs alone. A network that must remember the previous input needs a new building block. The question was how little it takes.

**Hypothesis.** A network with one connection that delivers its value one step late can answer "is this input the same as the one before it?" on at least 8 of 10 runs. The same network with the delay set to zero cannot do better than half right, because a network that sees only the present input is right on exactly half of the answered steps at best.

**Experiment.** The task is shown as all 16 streams of 4 inputs, each +1 or -1, and the network must answer at steps 2, 3 and 4. The network has one input neuron, neuron `a` that reads the input now, neuron `b` that reads it through the delayed connection, a few middle neurons that read `a` and `b`, and one output. It was trained by Adam with cross-entropy, on 10 runs from different random starts. The first try (`l021`) used 3 middle neurons and 2,000 steps. The second (`l022`) used 6 middle neurons and 1,500 steps, with settings chosen on other random starts.

**Result.**

| Network | Runs of 10 that learned every answer |
|---|---|
| One delayed connection, 3 middle neurons (`l021`) | 4 (the failures were local minima) |
| One delayed connection, 6 middle neurons (`l022`) | 10 |
| The same with the delay set to zero (control) | 0 (none was above 0.5 of the answers right) |

The earlier text of this finding called the first design "larger". The handoff and the code show that it was smaller (3 middle neurons against 6).

**So what.** One delayed connection is enough to give a network a one-step memory, and the control shows the delay is what supplies it. A later check ([finding J1](#j1)) found 9 of 10 on the project's shared network. The open question is whether a growth rule can find the delay by itself.

**Records.** `l021-memory-with-a-delayed-connection` and `l022-memory-with-a-delayed-connection` (`growing_networks/work/language/`, using `extnet.py`). Handoff: `swarm/agents/language/handoff-round4.md`.

<a id="c9"></a>
### Finding C9. A vector stored at every neuron, in its simplest form, did not make growth or protection of old tasks cheaper, although the record itself was accurate.

| | |
|---|---|
| **When** | 12 December 2026, about 21:28 UTC (six experiments, 20:48 to 21:28 UTC); round four |
| **Outcome** | Against the hypothesis |
| **How sure** | Fair that the simple form does not help; Thin as a verdict on the idea, because no task was ever reviewed, the vectors were plain lists and not learned, and protection was per neuron. |

**Where the research stood.** [Finding A4](#a4) showed that freezing protects every old task but blocks tighter sharing. We hoped that each neuron could carry a record of which tasks lean on it, and that this record would steer where a new neuron reads from, what to protect, and which neurons to switch off.

**Hypothesis.** A vector at every neuron (one number per task) improves growth and protection. The project owner's expectation, tested separately, was that a strong protection setting would keep as many of 32 tasks as freezing with fewer hidden neurons. Freezing means locking the weights that lead into a neuron so that learning a new task cannot change them.

**Experiment.** Each hidden neuron kept, for each task, a running average of how much it contributed while that task was trained. This is the vector. Six experiments tested it on 32 tasks taught one after another, with 10 runs per setting. One task set was 32 random true-or-false tables of 5 inputs; the other was 32 tasks of three skills on 6 inputs (logic on the first three inputs, logic on the last three, and arithmetic and comparison of the two 3-bit numbers they spell). They were: `v001`, whether the vector agrees with the expensive test of switching a neuron off; `v002`, wiring a new neuron to the neurons that related tasks lean on; `v003`, scaling how easily a neuron may change by how much other tasks lean on it; `v004`, deleting connections in the order given by the vector; `v005`, switching neurons on and off by a gate taken from the vector; `v006`, whether neurons with similar vectors form groups that match skills.

**Result.**

- **The record is accurate** (`v001`). It agrees with the switch-off test: the chance that a neuron that matters is ranked above one that does not was 0.94 to 0.98, and the rank agreement within a task was 0.84 to 0.92.
- **Wiring by vector helps nothing** (`v002`). On random tables with freezing, the median hidden neurons were 24, 23 and 23 for reading inputs only, everything, or the vector; on the three-skill set 14, 16 and 16. Reading the inputs only was cheapest once the stored vectors were counted as memory.
- **Protection by vector kept fewer tasks than freezing** (`v003`). Protection by vector kept up to 30 of the 32 tasks where freezing kept all 32, with no fewer neurons. The coordinator repeated it on three fresh random starts and got 28, 30 and 31 tasks kept, against 32 for freezing.
- **Gates kept at most 18.5 of the 32 tasks** (`v005`), and neurons specialised by skill only slightly above chance (`v006`: 0.53 to 0.56 of a neuron's reliance on one skill, against 0.48 to 0.49 for shuffled labels).
- **Deleting by the vector's order removed only 2 to 8% of connections** (`v004`).

With nothing protected, the network ended with 8 hidden neurons on the random tables and 5.5 on the three-skill set, where freezing used 22.5 and 15.5. Without protection it kept only 1 and 6 of the 32 tasks, and its mean accuracy over all 32 tasks was 0.68 and 0.86. The earlier text of this finding gave "5 or 6 against 13 to 17" and "0.87 to 0.90"; these match the three-skill set only, and the figures above come from the stored results.

**So what.** The vector as a record works, but it did not steer anything better than the simple alternatives in this setup. With open weights, the network gave up a few questions on many tasks rather than whole tasks, which is a lesson that bears on conviction 1 (fewer neurons by leaving old tasks free to slip) and is followed up in [finding A5](#a5) and [finding M7](#m7). [Finding J2](#j2) tests whether the stored vector is even needed.

**Records.** `v001-record-against-ablation` to `v006-regions` (`growing_networks/work/vectors/`, results in `v00N_results.json`). Handoff: `swarm/agents/vectors/handoff.md`.

<a id="j1"></a>
### Finding J1. The round-four pieces are now in one shared network, and the round-four results reproduce on it.

| | |
|---|---|
| **When** | 12 December 2026, about 23:44 UTC; round five |
| **Outcome** | A fact about method |
| **How sure** | Solid for the gate and the optimisers, because the gate result has been obtained by two agents' code and three sets of random starts. |

**Where the research stood.** Until round four, each agent used its own network code, so a result in one place could not be trusted to carry over to another. The agent `core` rebuilt the shared network (`growing_networks/core/network.py`, version 0.3) so that every agent could use one set of parts.

**Hypothesis.** This was a check, not a test of a new idea: three round-four results should reproduce on the shared network, each registered beforehand with the old number as the prediction.

**Experiment.** The shared network has an activation function for each neuron, connections with a delay, the gate, the cross-entropy loss, and counts of compute and memory. A gate is a switch on a neuron: its output is multiplied by a number set by something else, here the task being asked. The three checks were: the six optimisers of [finding C7](#c7) against PyTorch (`c001`); eight logic tasks (and, or, same, different, and three-input versions) on one shared answer neuron with four hidden neurons, where the gate runs from -1 to +1, from 0 to 1, or the task is added as extra inputs (`c002b`); and the one delayed connection of [finding C8](#c8) (`c003`). The gate checks ran for 1,000 steps by Adam with cross-entropy, 10 runs per setting.

**Result.**

| Result | Round four | On the shared network | Coordinator's rerun on other random starts |
|---|---|---|---|
| Six optimisers against PyTorch | agree to 9.1e-15 | agree to 1.0e-14 | not rerun |
| Eight tasks on one answer neuron, gate from -1 to +1 | 10 of 10 runs | 10 of 10 | 10 of 10 |
| The same with a gate from 0 to 1 | 0 of 10 | 0 of 10 | 0 of 10 |
| The same with the task added as inputs | 4 of 10 | 4 of 10 | 2 of 10 |
| One delayed connection learns "same as the one before" | 10 of 10 | 9 of 10 | not rerun |

The one run that failed in the last row was a random start that got stuck; on the earlier experiment's own starts the shared network gave 10 of 10. All 162 tests pass when the coordinator runs them. The backward pass is 2.8 to 5.8 times faster on wide networks.

**So what.** The project now has one network that every later agent can build on, and results can be checked against it. The gate from -1 to +1 is the version that works for one shared answer neuron ([finding D5](#d5)).

**Records.** `c001-optimisers-vs-torch-on-the-shared-network`, `c002b-signed-gate-on-the-shared-network`, `c003-delay-memory-on-the-shared-network` (`growing_networks/work/core_next/`). Handoff: `swarm/agents/core/handoff.md`.

<a id="j2"></a>
### Finding J2. Recomputing the record of which neurons support a task when it is needed is as good as storing it at every neuron, and just watching which neurons are active does not work in these networks.

| | |
|---|---|
| **When** | 13 December 2026, about 00:10 UTC; round five |
| **Outcome** | Against the hypothesis |
| **How sure** | Fair, because there were ten runs, one coordinator script, and only tanh networks with separate outputs. |

**Where the research stood.** [Finding C9](#c9) showed that the stored vector is an accurate record. The project owner asked whether it must be stored at every neuron at all, or whether a quick look at the finished network would do.

**Hypothesis.** A stored vector is worth having, because it is the cheapest accurate way to know which neurons support which task. This was a check built on the `vectors` agent's code, not a registered experiment.

**Experiment.** For each task and each hidden neuron, five ways of saying "this neuron supports this task" were compared with the ground truth, which is to switch the neuron off and count the questions that go wrong. The five ways: the stored vector; the same quantity recomputed on the finished network (a gradient probe, one forward and one backward pass per task); how strongly the neuron is active; its activity times the size of its direct connection to the answer; and how well its activity lines up with the task's answers. Two sets of tasks were used with frozen networks, 10 runs each: 16 random true-or-false tables of 5 inputs, and 32 tasks of three skills on 6 inputs.

**Result.** The score is the chance that a neuron that matters is ranked above one that does not (1.0 is perfect, 0.5 is a coin toss).

| Way of scoring a neuron | Random tables | Three-skill tasks |
|---|---|---|
| Stored vector | 0.939 | 0.931 |
| Gradient probe on the finished network | 0.945 | 0.964 |
| Activity times connection to the answer | 0.807 | 0.903 |
| Watching which neurons are active | 0.601 | 0.509 |

**So what.** The vector is a measurement to make when a rule needs it, not something each neuron must store. Watching activity fails here because every task is asked on the same questions and tanh neurons are never silent. It has not been tried on a network whose neurons can be silent; [finding K4](#k4) later found that on such a network, watching which neurons fire does identify a task's neurons. Full table and reasoning: the wiki page "From skills to language".

**Records.** `growing_networks/work/coordinator/probe_vs_vector.py` (results in `probe_vs_vector.json`), using the code in `growing_networks/work/vectors/`.

<a id="j5"></a>
### Finding J5. A gate set by the operators did not make the calculator and the bracket tasks smaller or cheaper.

| | |
|---|---|
| **When** | 13 December 2026, about 00:48 UTC; round five |
| **Outcome** | Against the hypothesis |
| **How sure** | Fair, because the direction held on every task and on the coordinator's random starts, but differences of one size step are within the coarseness of the size grid and one learning rate was used. |

**Where the research stood.** The ladder cost more than separate networks ([finding B4](#b4)), and most of that cost sat in the bracket tasks. The next idea was a multiplying connection: if the operator input could switch what a neuron does, one neuron could serve every operator. [Finding D5](#d5) had shown a gate helping a shared output.

**Hypothesis.** An adding-only neuron cannot let the operator choose what is done to the two numbers, so it needs a separate circuit for each operator. A gate set by the operator would make each neuron a different function for each operator, and should cut the neurons needed.

**Experiment.** The agent `brackets` studied the calculator task (a, an operator, b, with numbers 0 to 3, 48 questions) and bracket tasks 1 to 3 (27, 243 and 486 questions; see [finding C6](#c6)). The network had two hidden layers of tanh neurons, the second reading the inputs and every first-layer neuron, and was trained by Adam (step 0.03) with cross-entropy for at most 8,000 steps. In the gated version the operator inputs (and the bracket-shape input) set a number from -1 to +1 that multiplies each hidden neuron. For each task the agent found the smallest number of hidden neurons at which at least 8 of 10 runs learned every question.

**Result.** Smallest size that works, with the connections used to answer one question in brackets.

| Task (questions) | Adding only | With the gate |
|---|---|---|
| Calculator (48) | 10 neurons (288 connections) | 10 (338) |
| Bracket task 1, two terms (27) | 6 (214) | 6 (244) |
| Bracket task 2, three terms (243) | 16 (684) | 20 (1,032) |
| Bracket task 3, either bracketing (486) | 24 (1,068) | 20 (1,072) |

The coordinator reran bracket tasks 1 and 2 on ten other random starts and got the same sizes. Bracket task 1 works at 6 for both. Bracket task 2 works at 16 for adding only (9 of 10 runs) and at 20 with the gate (6 of 10 runs at 16, 10 of 10 at 20). Bracket task 4 was not run.

- **The network does not choose the operators as gates.** When any input may gate any neuron, the share of gate weight on the operator inputs stayed at chance (0.17 and 0.21 against 0.20).
- **Reuse of the inner task is real but partly a warm start.** After bracket tasks 1 and 2 were taught, bracket task 3 took a median of 362 steps against 1,300 alone. A control that first taught bracket task 1 with shuffled answers also sped it up, to 788 steps, so about half of the gain came from having trained at all.
- **Held-back operator pairs were not answered** above the floor of always giving the commonest answer (0.44 against a floor of 0.43; 0.24 with the gate).
- **Side finding.** With this network and cross-entropy, bracket task 3 needs 24 hidden neurons, not the 128 of earlier rounds ([finding C6](#c6)).

**So what.** A gate on a whole neuron is not the multiplying circuit these tasks want. It helped a shared output ([finding D5](#d5)) because there the task must flip a neuron's sign; here it only added connections. The untried form was a true product of two sums, which [finding K5](#k5) then tested.

**Records.** `b001-multiplying-connection-size` (`growing_networks/work/brackets/b001_smallest.py`, `b002_which_inputs.py`, `b003_reuse.py`, `b003c_control.py`, `b004_held_back.py`). Handoff: `swarm/agents/brackets/handoff.md`.

<a id="k5"></a>
### Finding K5. A neuron that multiplies two sums halves the network on selection, the calculator task and bracket task 1, and a network given both kinds keeps only the multiplying ones.

| | |
|---|---|
| **When** | 13 December 2026, about 15:08 UTC (experiments between 02:24 and 15:08, with a machine restart in between); round six |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid for the sizes on the pointer task, the calculator and bracket task 1, because two agents' random starts and the coordinator's agree; weaker for bracket task 2 and for the growth rule. |

**Where the research stood.** In round five a gate on a whole neuron did not pay ([finding J5](#j5)). The untried form was a product neuron. The project owner also asked whether this road leads to attention, the mechanism that lets a network pick out the part of its input that matters.

**Hypothesis.** A neuron whose output is the product of two weighted sums of its inputs (a product neuron) should need fewer neurons than an adding neuron on tasks that are pure selection, because selection is a multiplication. [Finding J5](#j5) was the reason to try the true product.

**Experiment.** The agent `pointer` built the pointer task, the smallest task that is purely selection. Its input is k items and a pointer naming one, and the answer is the item named. Four kinds of network were compared by the smallest number of hidden neurons at which at least 8 of 10 runs learn every question: adding neurons only; a gate on a whole neuron; product neurons; and a softmax group, a group of neurons whose outputs are made to add up to one, so they act as shares of attention. All had one hidden layer, were trained by Adam (step 0.03) with cross-entropy, and had up to 8,000 steps. The agent also tried the calculator task and bracket tasks 1 and 2 with product neurons. Starting with 8 adding and 8 product neurons, it removed every neuron that was not needed. A growth rule that tries both kinds when learning stalls was tried on 6 runs.

**Result.** Smallest number of hidden neurons that works.

| Pointer task with k items | Adding only | Gate | Product neurons | Softmax group |
|---|---|---|---|---|
| k = 2 | 2 | 2 | 1 | 1 |
| k = 4 | 5 | 4 | 2 | 2 |
| k = 8 | 8 | 8 | 4 | 3 |

| Task | Adding only | Product neurons | Training work, product against adding |
|---|---|---|---|
| Calculator | 8 neurons | 4 | 0.59 times |
| Bracket task 1 | 6 | 3 | 0.29 times |
| Bracket task 2 | 20 | not learned up to 48 | |

The coordinator's reruns on random starts the agents did not use agree. On the pointer task with 8 items, 4 product neurons learned on 10 of 10 runs and 4 adding neurons on 0 of 10. On the calculator, 4 product neurons learned on 10 of 10 runs, 3 product neurons on 0 of 10, 8 adding neurons on 10 of 10, and 4 adding neurons on 0 of 10, with training work 0.37 times. On bracket task 1, 3 product neurons learned on 10 of 10.

- **The network chooses multiplication.** Starting with 8 adding and 8 product neurons and removing every one not needed, no adding neuron was kept, on 60 of 60 runs.
- **A growth rule does not, yet.** A rule that tries both kinds for 150 steps when learning stalls and keeps the one whose loss fell most per connection added picked a product neuron only a third of the time, and ended with a larger, costlier network than always adding product neurons (six runs).
- **Shares that add up to one generalise.** The softmax group answered held-back pairings of pointer and item at 1.00 on 10 of 10 runs. Adding, gate and product networks scored about 0.00, below the floor of 0.25 for always giving the commonest answer. But the softmax circuit was built by hand, with one small circuit reused at every position, so this is not attention arising by itself.
- **Limits.** A product neuron failed on bracket task 2, which has three terms, because one layer of products combines only two things. It also learned nothing when the pointer was given as a binary code and not as one input per item.

**So what.** The right multiplying building block is a product of two sums, not a gate on a whole neuron. With it, the calculator needs half the neurons and about half the training work. On whether this road supports attention: a product gives the score, a softmax group gives the shares, and reusing one circuit at every position gives generalisation. The first two were tested here; the third, a reusable module, is still missing from the formal language, and growth does not yet find these parts by itself. The three-term limit is lifted by a second layer ([finding L2](#l2)).

**Records.** `p001-pointer-smallest-size` to `p007-mixed-no-penalty` (`growing_networks/work/pointer/`; `verify.py` for the repeat). Handoff: `swarm/agents/pointer/handoff.md`.

<a id="l2"></a>
### Finding L2. Two layers of product neurons learn the large bracket tasks with half the neurons, and a growth rule now chooses product neurons by itself.

| | |
|---|---|
| **When** | 13 December 2026, about 17:20 UTC; round seven |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid for the sizes on bracket tasks 1, 2 and 4; less for bracket task 3, where the product network learned on 9 of 10 runs and its training cost more. The adding sizes for bracket tasks 2 to 4 are upper bounds, since sizes below 12 were skipped. |

**Where the research stood.** [Finding K5](#k5) found that one layer of product neurons halved the calculator and bracket task 1 but could not learn bracket task 2, and that a growth rule did not choose product neurons well. The aim in round seven was to lift the three-term limit, repair the growth rule, and see whether a softmax group can be found by a rule and not built by hand.

**Hypothesis.** One layer of products combines only two things, so two layers should handle three terms and more. The old growth rule scored a trial neuron by the fall in loss per connection added, which cancels the product neuron's faster learning against its higher cost, so scoring by the fall in loss per unit of work should choose products. Both expectations rested on [finding K5](#k5).

**Experiment.** The agent `products` used two hidden layers on both sides, with the second layer reading the inputs and the first layer. It found, for each task, the smallest number of hidden neurons at which at least 8 of 10 runs learn every question, trained by Adam (step 0.03) with cross-entropy. It also tested growth rules that score trials differently, held-back pairings on the calculator and bracket task 1, and a growth rule offered a softmax group as one of three kinds of part, scored partly on pairings held back from training. Parity of 3 or 4 inputs, the product of all of them, served as the smallest case that needs a high-order term.

**Result.** Smallest number of hidden neurons that works, two hidden layers.

| Task | Adding only | Product neurons | Training work, product against adding |
|---|---|---|---|
| Bracket task 2 | 16 | 8 | about 4 times lower |
| Bracket task 3 | 24 | 10 | 1.6 times higher |
| Bracket task 4 | 16 | 6 | about 6 times lower |

The coordinator's rerun on ten random starts the agent did not use: 8 product neurons learned bracket task 2 on 10 of 10 runs and 8 adding neurons on 0 of 10; 3 product neurons learned bracket task 1 on 10 of 10 and 3 adding neurons on 0 of 10.

- **Why one layer failed.** One layer of products can combine two things, and bracket task 2 has three terms. Parity of 3 or 4 inputs is learned by 2 neurons in two product layers, and by no single product layer up to 24. The second layer is the one that matters; a first layer of adding neurons did as well.
- **The growth rule now chooses products.** Scoring by the fall in loss per unit of work chose products on 70 to 100% of additions and ended with half the neurons of always adding.
- **A softmax group was chosen by a rule**, on 10 of 10 runs, when the rule's score included held-back pairings, and then scored 1.00 on test pairings. With training loss alone it was never chosen. The reuse of one circuit at every position was offered ready-made, not found; without it the group scored 0.16.
- **Products do not help on held-back pairings** of operator and number on the calculator and bracket task 1. They were at or below the commonest-answer baseline (0.06 to 0.09 against 0.19).

**So what.** Multiplication pays on the tasks that carry most of the task ladder's cost, bracket tasks 2 to 4, which are 99% of it. It makes networks smaller and mostly cheaper to train. It does not by itself make them answer combinations they have not seen: that came only from shares that add up to one together with reuse at every position, and a rule chooses that only if it is scored on held-back questions ([finding N3](#n3)).

**Records.** `pr001-two-layers-of-products` to `pr005-parity-degree` (`growing_networks/work/products/`, with `pnet2.py`). Handoff: `swarm/agents/products/handoff.md`.

<a id="m2"></a>
### Finding M2. Growing a network from one neuron with weight decay, and stopping at the first size that fits, made it answer far more questions it had not seen where a rule is within reach, and where no rule is within reach no amount of squeezing helped.

| | |
|---|---|
| **When** | 13 December 2026, about 19:20 UTC (experiments 18:13 to 19:10 UTC); round eight |
| **Outcome** | Mixed |
| **How sure** | Solid on sums and differences (forty runs on four sets of random starts, the same direction every time, though the size of the gain ranges from 0.28 to 0.52); Fair on comparisons; Thin on the calculator, whose held-back set has only 16 questions. |

**Where the research stood.** Round seven left a hint: the network that does the least work to fit its training questions may be the one that answers the most questions it has not seen. The agent `squeeze` tested this on purpose. The result bears on the project's central aim of building networks up rather than shrinking them down ([finding C2](#c2)).

**Hypothesis.** The smaller network, found by a squeezing method, answers more of the questions kept out of training. Weight decay is a small pull of every weight toward zero at each step, and it should push a network toward the simple rule if one exists.

**Experiment.** There were four kinds of task, each with a third of its questions held back for testing only, a different third on each run. "Sums and differences" has 100 questions on digits 0 to 7 (67 trained, 33 held back). "Comparisons" (less, equal, greater) has 64 pairs of digits (43 trained, 21 held back). The calculator is a, an operator and b, with numbers 0 to 3; the held-back questions are the pairings of operator and number that follow a pattern (16 questions). The pointer task has four items and a pointer (324 questions, 108 held back). All networks had one hidden layer and were trained by Adam with cross-entropy. The measure is the share of held-back questions answered right at the first moment every training question is right, over runs that fitted. Nine experiments were registered, with 10 runs each.

**Result.**

| Task | Large network (20 hidden neurons) | Grown from one neuron with weight decay, stopped at the first fit | A simple rule a person might use |
|---|---|---|---|
| Sums and differences | 0.03 to 0.05 | 0.35 to 0.46, with 2 to 3 hidden neurons | "a + b equals b + a": 0.38 to 0.46. Knowing arithmetic: 1.00 |
| The same, coordinator's ten other random starts | 0.02 | 0.28; 0.44 with stronger decay; 0.52 when waiting longer before adding a neuron | |
| Comparisons | 0.75 to 0.79 | 0.90 to 0.94, with 1 hidden neuron | |
| The same, coordinator's random starts | 0.77 | 0.92 | |
| Calculator | 0.14 to 0.28 at every size | no better | always the commonest answer: 0.24 |
| Pointer task, plain network | 0.00 to 0.04 at every size | no better | |
| Pointer task, softmax group | 0.97 to 1.00 at every size | | |

- **It is the way of growing, not the size alone.** A network fixed at 3 or 4 hidden neurons from the start mostly failed to fit at all, and one fixed at 6 answered 0.08. Starting small and adding a neuron only when learning stalls is what found the small solution.
- **Squeezing a network that is already large does nothing.** Weight decay or a cost on activity on 20 neurons changed nothing: the network is right on its training questions within tens of steps, before any pressure can act.
- **Waiting longer before adding a neuron helps:** 0.56 on sums with a wait of 1,000 steps instead of 200, at about twice the training steps.
- **Removing connections after training** cut compute per question 3 to 12 times with held-back accuracy unchanged. (The agent's summary says 3 to 10 times in one place and 3 to 12 in another.)
- **Training on long after the fit** raised held-back sums only slowly, from 0.04 to 0.14 over 40,000 steps, at about 700 times the work. There was no sudden late jump.

A run that never fitted was scored as -1 in three of the agent's experiments, which distorts their medians; the figures above use only runs that fitted.

**So what.** Where a task has a rule that a small network can hold, growing from nothing under a pull toward small weights finds a network that answers about ten times more held-back questions than one given room. That is an argument for building networks up, as this project does. One caution belongs here: on sums, the grown network's held-back accuracy (0.35 to 0.46) is the same as the share a person would get by knowing only that "a + b equals b + a" (0.38 to 0.46), so this result does not show that the network found the rule of addition. It also only goes as far as the building blocks reach: on the calculator and the pointer task no size or pressure helped, and what answered held-back pointer questions was a different part, the softmax group ([finding K5](#k5)). Two things are needed for rules: the right parts, and the least of them. For the growth rules: grow with weight decay on, wait before adding, stop at the first size that fits, and shrink afterwards only to save work.

**Records.** `sq001-size-vs-held-back` to `sq009-how-patient-to-grow` (`growing_networks/work/squeeze/`, with `sq.py`). Handoff: `swarm/agents/squeeze/handoff.md`.

<a id="n3"></a>
### Finding N3. One growth rule, offered four kinds of part and told nothing about the task, picked the right part on the selection task and the calculator, and picked the wrong one on a task where a shortcut was available.

| | |
|---|---|
| **When** | 13 December 2026, about 20:50 UTC (experiments 19:59 to 20:45 UTC); round nine |
| **Outcome** | Mixed |
| **How sure** | Solid for the pointer and calculator choices and for the wrong choice on shape and colour (25 runs on three sets of random starts, and the coordinator's 8); Fair that the checking slice helps a little. Five tasks are five examples, not five families. |

**Where the research stood.** Different tasks have turned out to need different building blocks: ordinary adding neurons for sums, product neurons for the calculator ([finding K5](#k5), [finding L2](#l2)), a softmax group for selection, and a hard gate (exactly 0 or 1) for ignoring inputs. Until now a person found these one task at a time. The question was whether one rule could.

**Hypothesis.** A growth rule that tries each kind of part and keeps the one that lowers the loss most per unit of work will find the right part for each task. [Finding L2](#l2) gave the scoring by work, and [finding M2](#m2) gave the growing with weight decay.

**Experiment.** The agent `parts` wrote one rule. It starts with no part and trains by Adam with weight decay 0.01. When the loss has fallen less than 1% in 200 steps and a training question is still wrong, it copies the network, adds one part of each kind (adding neuron, product neuron, gated neuron, softmax group), trains each copy 150 steps, and keeps the copy whose training loss fell most per unit of work. It stops at the first network that gets every training question right, with at most 12 parts. It ran on five tasks with a third of each task's questions held back for testing only, 10 runs each. The softmax group was told which inputs are the items to choose among, which is a designed help. The tasks were sums and differences, comparisons, the calculator and the pointer task (all as in [finding M2](#m2)), and shape and colour: eight shapes and eight colours written as inputs of +1 and -1, with colour c shown only with four of the shapes, so that reading the colour inputs is a shortcut that fails on unseen pairs.

**Result.** Held-back accuracy is the share of held-back questions answered right.

| Task | Part the rule chose | Held-back accuracy, the rule's network | Held-back accuracy, adding neurons only | Held-back accuracy, always the commonest answer |
|---|---|---|---|---|
| Pointer | softmax group, 10 of 10 runs | 0.98 | 0.00 | 0.25 |
| Calculator | product neurons, 10 of 10 | 0.21 | about the same | 0.24 |
| Sums | product and gated neurons | 0.54 | 0.50 | |
| Comparisons | product and gated neurons | 0.90 | 0.94 | |
| Shape and colour | product neurons, 10 of 10 | 0.53 | 0.91 (a hard gate: 0.93) | |

The coordinator's rerun from eight other random starts: pointer, softmax group on 8 of 8 with held-back accuracy 1.00; calculator, product neurons with held-back accuracy 0.23; shape and colour, product neurons on 8 of 8 with held-back accuracy 0.56 against 0.80 for adding neurons only.

- **Why it failed on shape and colour.** The product neuron fits the training questions fastest, and it does so by using the shortcut (colour as a hint for shape). A rule scored only on how fast training loss falls cannot see that.
- **Checking on questions set aside helps a little.** Scoring trials partly on a small slice of training questions not trained on raised shape and colour from 0.43 to 0.64, against 0.77 for a hard gate at the same training size. One question set aside out of 21 was enough.
- **Two layers.** Allowed to place parts in a second layer, the rule learned bracket task 3 on 13 of 15 runs against 7 of 15, and nearly all the second-layer parts it chose were product neurons.

**So what.** A rule can choose building blocks, which moves this from "a person tries parts" toward "the network grows what it needs". But "fits fastest" is the wrong test wherever the fastest fit is a shortcut. The rule needs to be judged on questions it has not trained on, and even then it only partly recovers. On the calculator no part answers held-back pairings, so the right part there is still unknown.

**Records.** `parts001-one-rule-five-tasks` to `parts006-slice-control` (`growing_networks/work/parts/`, with `parts.py`, `run_main.py`, `run_layers.py`). Handoff: `swarm/agents/parts/handoff.md`.

<a id="o2"></a>
### Finding O2. The policy "add a neuron when learning stalls, then remove what is not needed" reached the smallest possible network on 360 of 360 new runs on small tasks, and we now know which of its choices matter; it has not yet been shown on tasks that need several neurons.

| | |
|---|---|
| **When** | 13 December 2026, about 22:55 UTC; round ten |
| **Outcome** | Supports the hypothesis on small tasks; untested on larger ones |
| **How sure** | Solid for tasks that need at most one hidden neuron (360 runs from random starts not used before, and the coordinator ran the agent's check on others). Thin for tasks that need several hidden neurons, where none of the choices was really tested. |

**Where the research stood.** [Finding C2](#c2), from the first hours of the project, said that a network which adds a hidden neuron when learning stops improving, and afterwards removes what it did not need, ends at the smallest network that can do the task. The project owner called it a great finding and asked: how are new neurons started, what are the criteria for removing, and what exactly was our policy? The record of C2 did not say, and it had never been tested beyond true-or-false tasks of two and three inputs.

**Hypothesis.** We expected the result of [finding C2](#c2) to hold on new random starts, and we expected that some of the policy's choices matter and others do not. Which ones was the question.

**Experiment.** The agent first wrote down the policy exactly, from the code. It found that C2 had not been one policy: the experiment that grew and then removed had started each new neuron from small random weights, and the experiment that showed "exactly one neuron" had started it a different way and never removed anything. It then repeated the original result on 360 runs from random starts not used before (nine true-or-false tasks, 20 runs each, two versions of the policy), and varied one choice at a time, 12 runs per setting: how a new neuron is started, how long to wait before adding one, and how removals are tested. Last, it tried larger tasks. A task counts as learned when the network answers every one of its questions correctly. The "smallest network" for each small task is known from an exact search.

**Result.**

| Choice in the policy | What was found | Does it matter? |
|---|---|---|
| How a new neuron is started | A neuron first trained for 80 steps to move together with the error that remains needed 1 neuron and about 105 steps on the task "are the two inputs the same?". Random starting weights needed 155 to 793 steps. Very small random weights learned the task on only 1 of 12 runs, which is bad | Yes, a lot |
| How many candidate neurons are tried | One candidate did almost as well as 24 | No. The benefit comes from the 80 steps of lining the neuron up, not from choosing among candidates |
| How long to wait before adding a neuron | Waits from 25 to 1,000 steps all gave the same single neuron | No, for network size |
| Adding several neurons at once | Always left neurons that were not needed | Yes: add one at a time |
| Testing each removal | Each removal must be followed by up to 300 steps of training and kept only if every question is then right. Without that, an unneeded neuron stayed on 3 to 5 of 12 runs | Yes |
| The order in which neurons are tried for removal | No difference | No, but every task here needed at most one neuron, so this is weak |
| Removing single connections | Can be done with no retraining. A cheaper policy built this way reached the smallest network on 108 of 108 runs at 11% of the compute | A saving |

On the repeat, the policy learned every task and ended at the proven smallest network, in both hidden neurons and connections, on 360 of 360 runs, which is as good as it can be. The coordinator ran the agent's check on other random starts and it passed.

On larger tasks:

- **Four-input true-or-false tasks**: five of six were learned and ended at or below the smallest fixed-size network. The sixth, "is the number of true inputs odd?", was learned by nothing that was tried, growing or not. The cause was not found.
- **The calculator task and bracket task 1** were not learned by any policy within 4,000 steps in this agent's set-up, so that test says nothing either way.
- **Sums**: a third of the sums were held back from training. A network grown from one neuron answered 35% of them, and waiting 1,000 steps instead of 200 before adding a neuron raised that to 59%. This is the held-back accuracy on sums; higher is better, and 59% is the best figure so far for sums.
- **Three tasks taught one after another**: when each removal was tested on every task taught so far, all three tasks were kept on 12 of 12 runs and the network ended with 17 connections instead of 30. When a removal was tested only on the newest task, all three were kept on 0 of 12 runs, which is as bad as it can be. The removal tests cost about 7 times the compute of training.

**So what.** The method is reliable where it has been tried, and its important parts are now known: start a new neuron lined up with the remaining error, add one at a time, and keep a removal only if the network gets every question right again after a little training. A longer wait before adding does not change the size of the network but does raise the held-back accuracy, which agrees with [finding M2](#m2). Two gaps remain. The method has not been shown on a task that needs several hidden neurons, and removing costs several times as much compute as training. Both need closing before this becomes the standard way to size a network.

**Records.** `gp01` to `gp11`; the exact policy is the first section of `swarm/agents/growprune/handoff.md`; code in `growing_networks/work/growprune/`; the check that repeats the result is `growing_networks/work/growprune/wrongcheck.sh`.

<a id="p5"></a>
### Finding P5. Four kinds of neuron give the smallest known network on eight of nine tasks and a fifth covers the ninth, but a growth rule choosing among them did little better than ordinary neurons alone, a charge for each extra kind changed nothing, and no bundle of neurons helped.

| | |
|---|---|
| **When** | 14 December 2026, about 01:00 UTC; round eleven |
| **Outcome** | Mixed: a short list of kinds is supported; the charge for each kind and the bundles went against the working hypothesis |
| **How sure** | Fair. Each experiment ran on 4 to 6 random starts, fewer than the agent had registered (10 for one of them). The two surest results were repeated by the coordinator on four other random starts and held. |

**Where the research stood.** A kind of neuron is a rule for what a neuron computes from its inputs. The ordinary neuron adds its weighted inputs and applies an activation function. Two other kinds had already earned a place: the product neuron, which multiplies two weighted sums ([finding L2](#l2)), and the softmax group, a group of neurons whose outputs are made to add up to one, so that they act as "how much weight to give each item" ([finding K5](#k5)). A growth rule had been shown to pick between kinds by itself ([finding N3](#n3)). The project owner asked for more kinds to be tried, then for a cost on having too many, in the way DNA uses four letters, and for dense general-purpose bundles of neurons that work together.

**Hypothesis.** We expected a small set of kinds to cover all our tasks, a charge for each new kind to push a growth rule toward fewer kinds, and a few small bundles (two neurons added as one unit) to be reused across many tasks. This rested on [finding N3](#n3) and [finding L2](#l2).

**Experiment.** The agent `kinds` defined nine kinds: the ordinary adding neuron, the product neuron, the softmax group, and six others. The six were a maximum neuron (passes on the largest of its inputs), a running-total neuron (the same small sum repeated over every item), two hard gates (switches that are exactly 0 or 1), an equality neuron and a division neuron. It used nine tasks, two of them new: "largest of four numbers" and "count how many of eight inputs are on". A third of each task's questions were held back, which means never trained on, and used only to test. Three numbers are reported. **Held-back accuracy** is the fraction of held-back questions answered correctly; higher is better. **Connections per answer** is the count of multiplications and additions one answer costs after training; lower is better. **Hidden neurons** is the count of neurons between inputs and answers; lower is better. First each kind was tried alone at fixed sizes. Then a growth rule was given a menu of kinds: when learning stalls it tries each kind for 150 training steps and keeps the one that lowers the loss most for its cost.

**Result.**

What each kind is for, tried alone (5 random starts):

| Kind | Where it wins | The figures |
|---|---|---|
| Softmax group | The pointer task (give the item that a pointer names) | Held-back accuracy 1.00 with 1 neuron; every other kind scores 0.00 to 0.01 (as bad as it can be) |
| Maximum neuron (new) | Largest of four numbers | 1 hidden neuron and 18 connections per answer; ordinary neurons need 8 neurons and 85 connections |
| Product neuron | Sums and differences; bracket task 2 | Sums: 2 neurons against 6, held-back accuracy 0.73 against 0.15. Bracket task 2: 5 neurons against 8 |
| Running-total neuron (new) | Counting | The same size of network, learned with about a third of the work |
| A hard gate on each input | Comparing two numbers | 11 connections per answer against 19 |
| Hard gate from a neuron, equality neuron, division neuron | Nowhere | None gave the smallest network on any task |

So the short list is four kinds: adding, product, softmax group and maximum. They give a network within a quarter of the smallest known on eight of the nine tasks. A hard gate on each input covers the ninth.

When the growth rule had to choose (6 random starts, all nine tasks pooled):

| Menu given to the growth rule | Connections per answer, median (lower is better) | Runs that learned every training question | Held-back accuracy (higher is better) |
|---|---|---|---|
| Adding neurons only | 63 | 54 of 54 | 0.56 |
| All nine kinds | 50 | 84 of 90 (worse) | 0.65 to 0.68 |
| Adding, product, softmax group | 51 | 54 of 54 | 0.68 |
| Adding, product, softmax group, maximum | 44 (best) | 54 of 54 | 0.69 (best) |

- **A smaller menu was both safer and better than the full menu.** With nine kinds the rule sometimes failed to learn.
- **The rule did not make the most of the kinds.** Counted task by task, the best menu came within a quarter of the smallest known network on seven of nine tasks, and so did adding neurons alone. Adding neurons alone fail on exactly the two tasks the new kinds are for: the pointer task and largest of four. The agent's reading is that the 150-step trial is too short to judge a kind.
- **A charge for each new kind did nothing.** With charges of 0.5, 3 and 10 the mean number of kinds in a network was 1.67, 1.59 and 1.54, against 1.69 with no charge. The kinds differ in how much they help by more than any of these charges, and most networks hold only one or two kinds anyway. What reduced the number of kinds was a shorter menu.
- **No bundle helped.** Six bundles of two neurons were taken from networks the rule had already built. The rule chose each of them on 3 to 7 different tasks, but networks then needed 57 to 65 connections per answer against 44 without bundles. Bundles cut the work of learning on three tasks and made answering dearer.

The coordinator's repeat on four other random starts: the four-kind menu answered 1.00 of held-back pointer questions (adding only: 0.00), and built largest-of-four in 18 connections per answer (adding only: 55). Both agree with the agent. On comparing two numbers and on counting, the four-kind menu built larger networks than adding neurons alone (33 against 19, and 37 against 27 connections), which agrees with the agent's remark that the rule does not always choose well.

One caution on the rule of no outside hands. Every kind is computed from the neuron's own inputs and stored numbers, and the growth rule runs by itself with its work counted. But the softmax group and the running-total neuron were offered only on tasks where the agent had written down which inputs are the items. That is a choice by a person for each task, which the rule does not allow.

**So what.** The owner's picture of a few kinds is supported: four kinds cover almost everything we have, and each new kind should have to earn its place on a task where nothing else works, as the softmax group and the maximum neuron do. The way to keep the list short is to offer a short menu, not to charge for kinds. Bundles of two neurons are not the dense general-purpose units the owner asked for; the one form not yet tried is a single small circuit repeated at many places with the same weights. The weak point is the growth rule's short trial, and the hand-written list of which inputs are items.

**Records.** `kinds001` to `kinds006` (three recorded as supported, four as refuted, counting the two charge experiments apart); code in `growing_networks/work/kinds/` (`kinds.py` holds the kinds and the growth rule); the formula for each kind is in `swarm/agents/kinds/definitions.md`; handoff `swarm/agents/kinds/handoff.md`.

<a id="p6"></a>
### Finding P6. On tasks that need several hidden neurons, "grow from one neuron, then remove" still ended at the smallest known network, and it raised the held-back accuracy on sums to about 0.7, but on the calculator and the bracket tasks every network only memorised.

| | |
|---|---|
| **When** | 14 December 2026, about 01:20 UTC; round eleven |
| **Outcome** | Supports the hypothesis on network size; on held-back questions, supports it for sums and comparisons and goes against it for the calculator and bracket tasks |
| **How sure** | Good on sizes with product neurons (10 of 10 runs, and the coordinator's 3 of 3 on other random starts). Fair on held-back sums: the agent's best figure was the best of five settings tried on the same six random starts, and the coordinator's repeat on six others came out a little lower. |

**Where the research stood.** The policy "start from one neuron, add a neuron when learning stalls, then remove what is not needed" reached the proven smallest network on 360 of 360 runs ([finding O2](#o2)), but only on tasks that need at most one hidden neuron. (A hidden neuron sits between the inputs and the answer.) The same policy with weight decay answered 35% to 59% of sums it had never been shown ([finding M2](#m2), [finding O2](#o2)). Weight decay is a small pull of every weight toward zero at each training step. Two questions were open: does the policy work on tasks that need several neurons, and can a small grown network be made to learn the rule and not only its training questions?

**Hypothesis.** We expected the policy to end at the smallest known network on larger tasks too, and a longer wait before adding a neuron to raise the held-back accuracy on sums well past half. This rested on [finding O2](#o2), where a longer wait raised that share from 35% to 59%.

**Experiment.** The agent `growrules` ran the policy on the calculator task (a, an operator, b) and on bracket tasks 1 and 2 (small sums with brackets), with ordinary adding neurons and with product neurons. A product neuron multiplies two weighted sums of its inputs. Each case had 10 runs from different random starts, and the result was compared with the smallest fixed-size network known to learn the task. It also varied the choices that finding O2 had studied, and four ways of doing the removal. For held-back questions, a third of each task's questions were held back, which means kept out of training and used only for testing. The **held-back share** is the share of those questions answered right; higher is better. It is compared with the share one would get by always giving the commonest answer.

**Result.**

Size of the network at the end:

| Task and kind of neuron | Runs that learned every question, of 10 | Hidden neurons at the end (lower is better) | Smallest fixed-size network known |
|---|---|---|---|
| Calculator, product neurons | 10 | 4 | 4 |
| Bracket task 1, product neurons | 10 | 3 | 3 |
| Bracket task 2, product neurons, two layers | 10 | 8 | 8 |
| Bracket task 1, adding neurons | 10 | 5 (one fewer, which is good) | 6 |
| Calculator, adding neurons | 6 (bad) | 8 | 8 |
| Bracket task 2, adding neurons | 0 (bad) | none | 16 |

- **With product neurons the policy matched the smallest known size every time**, and ended with fewer connections than a fixed network of that size (143 against 161 on the calculator, 80 against 184 on bracket task 1). With adding neurons it failed on the hardest task, where a fixed network of the right size learned on 5 of 10 runs.
- **Choices.** How a new neuron is started, and the order in which neurons are tried for removal, made no difference to the final size, as in finding O2. One thing differed from O2: adding three neurons at a time learned in about half the training steps (1,065 against 2,280 on the calculator), and removal then took the surplus away, so the final size was the same.
- **Removal is where the cost is.** Testing every removal by retraining ended with the fewest connections (95 on the calculator) but cost 42 times the compute of growing. Retraining only when a neuron is removed, and removing connections with no retraining, cost 0.7 times the compute of growing and reached the same number of neurons, but left a third to a half more connections (143). Compute means multiplications and additions performed.

Held-back questions (six runs for each setting):

| Task | Best held-back share (higher is better) | Share from always giving the commonest answer | What the network did |
|---|---|---|---|
| Comparisons (less, equal, greater) | 0.88 to 0.90, with 1 neuron | 0.36 | Learned the rule |
| Sums and differences | 0.71, with 2 neurons, weight decay 0.03 and a wait of 1,000 to 3,000 steps. The coordinator's repeat: 0.67 | 0.03 | Learned the rule in part |
| Sums and differences, fixed network of 20 neurons | 0.03 (as bad as guessing) | 0.03 | Memorised |
| Calculator, bracket task 1, bracket task 2 | 0.00 to 0.30, for every setting and both kinds of neuron | 0.19 to 0.33 | Memorised |

- **A longer wait helped only together with weight decay** (0.32 to 0.59 on sums with decay; 0.08 to 0.09 without).
- **A steady pull of every weight toward zero, with a weight deleted when it reaches zero, did nothing.** The steps of the training method were far larger than the pull.
- **0.71 is above the shortcut noted in finding M2.** Knowing only that "a + b equals b + a" gives 0.38 to 0.46, so the network has more than that, though not the whole rule, which would give 1.00.

The coordinator's repeats on other random starts: the calculator ended at 4 product neurons and bracket task 1 at 3, on 3 of 3 runs each, which agrees. On held-back sums, six new random starts gave a median held-back share of 0.67 with weight decay 0.03 (range 0.36 to 0.85) and also 0.67 with weight decay 0.01 (range 0.24 to 0.85). So about 0.7 holds, the spread between runs is wide, and the agent's preference for 0.03 over 0.01 was not seen.

On the rule of no outside hands: every decision is made by one program with fixed rules, and none reads the held-back questions. Set by hand: the largest number of neurons allowed, the cap on training steps, and which kind of neuron a run uses.

**So what.** The growth policy now holds on tasks that need up to eight neurons, provided the right kind of neuron is on offer. For held-back questions the pattern is clear. Where one weighted sum of the inputs can express the rule (comparisons, sums), a small grown network with weight decay finds much of it. Where an operator must choose which arithmetic to apply, and the held-back questions are pairings of operator and number never shown, nothing we have learns the rule; the network memorises however small it is. That is the wall for "learning meaning and not memorising": it needs a part that can apply an operation it knows to a number it has not seen that operation with, which neither adding nor product neurons gave here. Removal should retrain only for neurons unless the smallest count of connections is worth 40 times the compute.

**Records.** `gr01` to `gr05` (`gr01`, `gr02` and `gr03` are recorded as refuted because one part of each prediction failed; `gr04` and `gr05` as supported); code and tables in `growing_networks/work/growrules/` (`gr.py` is the policy); handoff `swarm/agents/growrules/handoff.md`, which holds the exact policy.

<a id="q5"></a>
### Finding Q5. A training method that uses curvature cut the showings of each question needed to learn a task from hundreds or thousands to tens, on all 30 tasks tried, but only for the questions the learner was shown; it answered held-back questions no better, so fewer exposures did not mean deeper learning.

| | |
|---|---|
| **When** | 16 December 2026, about 01:28 UTC; round twelve |
| **Outcome** | Supports the aim of few exposures for questions that are shown; goes against the hope that few exposures bring learning of the rule |
| **How sure** | Good on the main comparison: 10 random starts on 30 tasks, three more by the agent and three more by the coordinator, all agreeing. Fair on compute, which was estimated by formula. The method was tried only on networks of at most a few dozen neurons. |

**Where the research stood.** An **exposure** is one showing of one question, with its right answer, to the learner. On 15 December 2026 the project owner asked how few exposures a learner can need, with a baby's "tens" as the first aim. On 16 December the owner withdrew "tens" for tasks such as adding, where a person also needs much practice, and asked for the fewest exposures we can reach. Before this round, a task learned alone needed 10 to 30 showings of each question for the 15 easiest tasks of the task bank, 295 for the middle task, and 500 to 1,450 for the calculator and bracket tasks.

**Hypothesis.** We expected that the number of showings could be cut several times by changing how each showing is used, without changing the network, and that showing fewer different questions would be enough where a task has a rule. This rested on [finding O2](#o2) (a new neuron lined up with the remaining error learns in fewer steps) and [finding P6](#p6) (a small grown network answers about 0.7 of held-back sums).

**Experiment.** The agent `exposures` took 30 tasks from the task bank: 12 easy, 12 from the middle, and 6 hard ones (adding two numbers, adding three, the calculator, bracket tasks 1 and 2, and one more). It counted two things. **Showings of each question**: how many times the same question is shown before every question is right. **Different questions shown**: how many of the task's questions the learner must see at all before it answers every question right, including those it was never shown. Every pass that reads a question's answer counted as an exposure, including trial steps. It changed one thing at a time against today's learner, which trains by the Adam method on cross-entropy: the size of the step, the method, the loss, the starting weights, the size of the network, how a number is shown, and showing only the questions still wrong.

**Result.**

| Group of tasks | Showings of each question, today's learner (fewer is good) | Showings with the best method on the same networks | The coordinator's repeat: today / best |
|---|---|---|---|
| 12 easy tasks | 20 | 3 (good) | 20 / 3 |
| 12 middle tasks | 417 | 24 (good) | 362 / 27 |
| 6 hard tasks | 1,683 | 33 (good) | 855 / 41 |

The best method was **Levenberg-Marquardt**, a way of taking training steps that uses the curvature of the error as well as its slope, with a squared hinge loss (a loss that stops caring about a question once it is right by a margin). It learned all 30 tasks, where today's learner learned 27. Every task came in at 53 showings or fewer: adding two numbers went from 900 to 30, the calculator from 882 to 32, bracket task 2 from 1,290 to 53.

| Change, one at a time | Showings as a share of today's learner (lower is better) | Note |
|---|---|---|
| Levenberg-Marquardt with a hinge loss | 0.08 | Learned 30 of 30 |
| Show only the questions still wrong | 0.20, or 0.71 once the looks needed to find the wrong ones are counted | The saving is mostly an effect of not counting the looks |
| A larger step for Adam | 0.23 | Learned only 25 of 30 |
| Another curvature method (L-BFGS) | 0.27 | Learned only 23 of 30 |
| Twice as many hidden neurons | 0.60 | Buys exposures with a bigger network |
| Hinge loss with Adam | 0.67 | |
| Showing each number as one value | worse | Learned only 17 of 30 |

- **The saving in compute is much smaller than the saving in exposures.** On the hard tasks the method saved about 50 times in exposures and about 2.5 times in multiplications and additions, because each of its steps does far more arithmetic. Its cost also grows quickly with the size of the network, so it suits small networks.
- **It did not learn the rule any better.** Where part of a task's questions were held back, Levenberg-Marquardt answered the held-back ones no better than Adam.
- **Different questions shown.** On four comparison tasks (for example "is a less than b"), showing 30% to 50% of the questions gave a held-back accuracy of 0.80 to 0.97, against 0.45 to 0.66 for always giving the commonest answer, which is good. But every question, shown or not, was right on 8 of 10 runs only when 70% to 90% had been shown. On equality, sums, counting and parity the learner never got every question right from a part: for adding two numbers, held-back accuracy was 0.00 at every share shown. Weight decay did not help here.
- **A lookup table needs one showing.** A wide network of random neurons, with as many neurons as questions, fitted all 30 tasks after one showing of each question. That is memory and not learning, and its held-back accuracy was not measured.

The agent found and fixed a fault in a routine it used, and reran the affected parts.

**So what.** The count of exposures depends as much on how each showing is used as on the task: with a better method for taking steps, "tens of showings" is reached for every task we tried, including adding. That answers the owner's first question. It does not answer the second, deeper one. The network still has to be shown nearly every question, and it answers unshown questions no better, so this is fast memorising. By the owner's conviction 4 the aim is learning that lasts and transfers, and this finding shows that few exposures alone is not a sign of it. Two uses follow. Levenberg-Marquardt can replace Adam inside the small growing networks where its cost is bearable, to cut exposures. And "different questions shown", with held-back accuracy, is the number that tells memorising from learning the rule, so it should be reported with every count of exposures. The agent's wording for how to count exposures is now in section 2 of `wiki/Formal definitions.md`.

**Records.** `ex01` to `ex05`, `ex03b`, `ex03c` (`ex03` and `ex03c` supported; `ex04` and `ex05` refuted; others in part); code in `growing_networks/work/exposures/` (`check_other_seeds.py` is a 75-second check); handoff `swarm/agents/exposures/handoff.md`, whose section 3 has all 30 tasks.

<a id="r6"></a>
### Finding R6. Over 27 rules of teaching, none that the network follows by itself gave learning that both learns the rule and lasts; it appeared, in 60% of runs, only when two things were added to growing from one neuron with weight decay: later tasks leave the earlier task's answer values alone, and the earlier task's neurons are locked.

| | |
|---|---|
| **When** | 16 December 2026, about 03:45 UTC; round thirteen |
| **Outcome** | Supports conviction 4 as reachable, with two declared outside hands; not yet without them |
| **How sure** | Good: 2,340 runs (27 rules on six tasks and ten random starts, then two further experiments on other random starts), and the coordinator's five other random starts agreed. The effect was found by reading the first results and then confirmed on random starts not used before. It fails on two of the six tasks, for stated reasons. |

**Where the research stood.** The project owner's conviction 4 is that deep learning of a task is to be preferred over memorising it, where deep means learning that lasts and transfers. [Finding Q7](#q7) had shown that the qualities come apart: a network grown from one neuron with weight decay (a small pull of every weight toward zero) learned the rule best and was the least durable. **Held-back accuracy** is the share of questions kept out of training that are answered right. **Durability** is the share of a task's questions still right after later tasks are taught with no practice of it. Both are reported here as the amount above what always giving the commonest answer would score.

**Hypothesis.** We expected some combination of known rules of teaching to give both a high held-back accuracy and a high durability, and a signal read early in learning to predict which kind of learning a run would end with. This rested on [finding Q7](#q7) and [finding Q2](#q2).

**Experiment.** The agent `deepshallow` wrote down four kinds of learning with thresholds before any run. **Memorised**: training questions right, held-back accuracy at most 0.10 above the commonest answer. **Rule learned but fragile**: held-back accuracy high, durability low. **Lasting but memorised**. **Deep**: held-back accuracy at least 0.25 above the commonest answer and durability at least 0.25 above it. It ran 27 rules of teaching on six tasks of the task bank (three kinds of sums, counting six inputs, comparing two strips of a picture, bracket task 2), ten random starts each: 1,620 runs. The rules combined weight decay, growing from one neuron, removing neurons, noise, teaching related tasks together, spaced showings again, the curvature method of [finding Q5](#q5), and others. Durability was measured after two later tasks with no practice of the first. A second experiment on other random starts tested two additions, and a third confirmed them on new random starts.

**Result.**

| Rule of teaching | Share of runs that learned the rule (higher is good) | Durability above the commonest answer, with no practice (higher is good) | Share of runs that were deep |
|---|---|---|---|
| Large fixed network | lower | below zero (bad) | 0 |
| Grown from one neuron with weight decay | 0.82 (good) | -0.14 (bad: nothing is kept) | 0 |
| Any of the 27 rules without practice | | | at most 0.07 |
| Grown with weight decay, later tasks trained only on the answer values they use | as above | +0.05 | near 0 |
| Grown with weight decay, old neurons locked | as above | no gain | near 0 |
| **Both additions together** | unchanged | high | **0.60 (good)** |
| Both, with the related simpler tasks taught together with the target | | | 0.70 |

- **The two additions.** First, **answer range**: when a later task is taught, its loss is counted only over the answer values that task uses, so it stops pushing down the answer neurons of values it never gives. Second, **lock**: the neurons the earlier task grew, and the bias of the outputs, are locked while later tasks are taught; only new neurons learn. Neither worked alone.
- **Both are outside hands.** The teacher supplies each task's range of answers, and says when a later task begins.
- **Where it fails.** On comparing two strips, 0 of 20 runs were deep: the later tasks answer yes or no, the same two values as the target, so the answer neurons still clash. On bracket task 2, 2 of 20, because the rule is only weakly learned there. On the three sums and on counting, 15 to 20 of 20 runs were deep.
- **What did not raise durability without practice:** weight decay, removing neurons, noise, dropout, related tasks, a smaller step for later tasks, widening after growth. Spaced showings raised it by 0.08 to 0.13, and they are practice.
- **The curvature method** learned in 17 showings of each question against 287, and memorised in 68% of runs.
- **Cost.** With both additions the later tasks needed about 2.5 times the exposures and about 4.6 new neurons. Learning compute was 0.34 of the plain fixed network by formula, but about ten times slower by the clock.
- **The early sign.** Small weights in the first layer, read when the task is first learned, went with held-back accuracy across all runs (rank correlation 0.51 on new random starts). A threshold on it predicted "rule learned" with accuracy 0.72 to 0.81, against 0.65 for always guessing the commoner kind. It separates rules of teaching, not runs of one rule.

The coordinator's check on five other random starts, on two of the tasks: with both additions 10 of 10 runs were deep; with answer range alone 1 of 10; grown with weight decay alone 0 of 10; a large fixed network 0 of 10. Durability above the commonest answer was +0.60 against -0.18. That agrees.

Every answer taught was true; no shuffled-answer control was used.

**So what.** Deep learning in the owner's sense can be reached on these tasks, and the result says where forgetting comes from. It is not mainly that later tasks overwrite hidden neurons: locking them alone did nothing. It is that later tasks push down the answer neurons of values they never give, and so erase what the earlier task wrote there. Keeping each task to its own answers, together with locking, stopped it. This fits [finding R5](#r5): different meanings need their own output channels, and here even the same channel must not be trampled by tasks that do not use a value. The next step is to make both additions rules of the network itself: an output scheme in which a task cannot disturb answers it does not give, and a rule by which the learner protects neurons it relies on. The second matters because the owner dislikes locking as a method; here it is a diagnosis, not a recommendation.

**Records.** `ds01`, `ds03`, `ds04` (recorded as refuted, refuted and inconclusive; the judge compares medians of yes-or-no lists, so the handoff gives the shares); code and tables in `growing_networks/work/deepshallow/`; handoff `swarm/agents/deepshallow/handoff.md`, whose section 7 is a 36-second check.

<a id="part-4"></a>
## Part 4. Telling the network which task is being asked

A network has a fixed set of inputs and a fixed set of answer neurons, yet the project wants one network to learn many tasks. Something must therefore say which task a question belongs to, and something must decide how the question and the answer are written as numbers. This part collects the findings about those two choices: how a task is shown to the network (its representation), how a task is named, and whether a task the network has never been trained on can be answered from its name alone. The second question matters for conviction 2, because a network that can answer a new task from a description has carried something over from the tasks it already knows. Read [finding D5](#d5) first for how one shared answer neuron can serve many tasks, then [finding J6](#j6), which is the strongest result so far on answering tasks never trained and which says what is still in the way: the network cannot yet write the description for itself.

<a id="d2"></a>
### Finding D2. Writing true and false as +1 and -1 let a network learn faster and with fewer neurons than writing them as 1 and 0.

| | |
|---|---|
| **When** | 12 December 2026, about 00:58 UTC (first measurement, experiment t001); confirmed at about 11:48 UTC on 32 tasks; round one |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because the effect was large on every measure, 10 runs each, and a reason from published work and from the arithmetic of training is known |

**Where the research stood.** The first round had to choose how a yes-or-no value enters a network, and nobody had compared the options. A network is made of neurons joined by connections, and each connection carries a number called a weight. Training changes the weights. A later round needed the same choice for tasks with 32 questions each, so the first measurement was repeated at that size (see [finding D1](#d1)).

**Hypothesis.** We expected that a value written as 0 would teach the network less than a value written as -1, because a connection that carries 0 delivers nothing and therefore receives no correction. The correction a connection receives is proportional to the number it carries. The expectation came from published work on training networks, not from an earlier finding of ours.

**Experiment.** Seven small yes-or-no tasks were each learned by a network with one layer of hidden neurons (a hidden neuron sits between the inputs and the answer). True and false were written three ways: +1 and -1, 1 and 0, and two input lines per value (one line high for true, the other high for false). Each way was run 10 times from different random starts. A task counted as learned when the network answered every one of its questions correctly. The measures were how many hidden neurons a task needed and how many training steps it took.

**Result.**

| What was measured | +1 and -1 | 1 and 0 |
|---|---|---|
| Hidden neurons needed for one task | the same as for 1 and 0 | the same as for +1 and -1 |
| Training steps to learn the task "same" with one hidden neuron | 24 | 319 (31 after the step size was tuned for it) |
| Hidden neurons needed for 32 five-input tasks sharing one network, old tasks frozen | 19 | 30 |

The two-line form was 1.75 times slower than +1 and -1 and reached the smallest size less often than the 1-and-0 form. The size of the step in a training update has to be matched to which activation function shapes the answer, which is why tuning closed most of the gap in the second row.

**So what.** Use values centred on zero by default, so that every value carries signal. The representation did not change how big a network is needed for one task, only how hard it is to find the weights. This agrees with the pattern in [finding D1](#d1).

**Records.** `t001-booleans-three-ways` (script `growing_networks/work/tasks/t001_booleans_three_ways.py`, table `t001_table.txt`); the 32-task figure is from `gr023-nodes-against-skills`. The reason is written up in the wiki page Theory notes, note 2, and in the wiki page Representations, section 1.

<a id="d4"></a>
### Finding D4. A description of each task learned by the network placed similar tasks close together but did not let the network find the description of a new task, and one shared answer neuron with a task signal lost to one answer neuron per task.

| | |
|---|---|
| **When** | 12 December 2026, about 03:40 UTC (experiments l010 to l014 reported 03:33 to 03:40; the comparison of answer neurons at 01:08); round two |
| **Outcome** | Against the hypothesis |
| **How sure** | Fair, because several experiments agree, but each used one network design and tasks with 8 questions |

**Where the research stood.** The first round showed that a network could keep many tasks. It also showed that a new task could be helped only when part of it already existed in the network (see [finding B1](#b1) and [finding B2](#b2)). The goal now was to let the network recognise a new task from a short description, so that it could use what it knew. We did not yet know whether a description could be learned from experience instead of being written by a person.

**Hypothesis.** We expected that if every task has a short learned description (four numbers per task, fed to the network as extra inputs), similar tasks would get similar descriptions, and that a new task's description could then be found from a few of its answers while the rest of the network stayed fixed. The expectation rested on [finding B1](#b1): a new task that resembles an old one is cheap.

**Experiment.** A pool of 40 three-input yes-or-no tasks was used. A network was trained on some of them, each with its own learned description. Three questions were asked.
1. Do similar tasks get similar descriptions? Task distance was the number of the 8 questions on which two tasks give different answers.
2. For a task left out of training (held back), can its description be found by fitting only those four numbers to 4 or 8 of its answered questions, with everything else in the network frozen? The score was the share of the other questions then answered correctly. It was compared with a fresh small network taught the same questions.
3. Does it help to train on more tasks (8 to 36), or to train the descriptions so that they are easy to find?

A separate experiment taught a network two tasks and compared a design with one answer neuron per task against a design with one shared answer neuron plus an extra input saying which task was meant. It ran 60 times.

**Result.**

| Question | Result |
|---|---|
| Closeness | Descriptions of similar tasks ended close: the rank correlation between description distance and task distance was +0.33, against 0.00 when the pairing was shuffled. The nearest neighbour differed on 2.18 of 8 answers, against 4.10 for a random partner. |
| Finding a new description | After fitting from 4 questions, 66% of the other questions were right, against 80% for a separate network taught the same questions. |
| More training tasks | The accuracy was 0.88, 0.79, 0.77, 0.69 and 0.77 with 8 to 36 training tasks, so it did not rise. |
| Training for findability | 0.69, against 0.80 for a fresh network. |
| Two tasks, two designs | One answer neuron per task learned both tasks in 60 of 60 runs. One shared answer neuron with a task signal did so in 45 of 60 runs and needed a larger network. |

Closeness was not just a count of "true" answers: among pairs of tasks with equal counts the correlation was still +0.32.

**So what.** A learned description organised the tasks but gave no access to a new task. The cost of the lesson was one network design (extra inputs) and one pool of tiny tasks. [Finding D5](#d5) shows a different way of naming the task that works for a shared answer neuron, and [finding D7](#d7) and [finding D6](#d6) show what the description must contain for a new task to be answerable.

**Records.** `l010-learned-task-descriptions`, `l011-new-task-description-from-examples`, `l012-more-training-tasks`, `l014-trained-to-be-findable`, and `l002-one-output-per-task-or-a-signal`; code in `growing_networks/work/language/` (`descr.py`, `descr_meta.py`, `l010` to `l014` scripts); the handoff is `swarm/agents/language/handoff-round2.md`.

<a id="d3"></a>
### Finding D3. No single way of writing a small whole number was best: the way that carried "equal" to numbers never taught built the largest network and could not learn the stones game.

| | |
|---|---|
| **When** | 12 December 2026, about 11:06 UTC (the last of the pieces; earlier pieces at 01:09, 04:55 and 11:03); round one to three |
| **Outcome** | Mixed |
| **How sure** | Fair, because each figure comes from 3 to 10 runs and the pieces point the same way |

**Where the research stood.** By round three the project had its first long ladder of tasks and wanted to know whether the way numbers enter the network decides how much one task helps the next. Earlier rounds had only used true and false. This was part of the same question as [finding D2](#d2).

**Hypothesis.** We expected the way of writing numbers to matter, and we expected a code with order in it to carry "equal" and "one more" to numbers the network had never been taught, because nearby numbers then look alike. This rested on [finding B1](#b1), where "equal" learned on 0 to 5 made 0 to 7 cheap.

**Experiment.** Numbers 0 to 7 were written four ways: one neuron per value (only the neuron for the value is on); one neuron holding the size of the number as a single value; binary digits; and a thermometer (the first n neurons on). The tasks were "equal" and "one more" on numbers, the 16-task ladder climbed in order by one network, and the stones game, in which a pile of 1 to 12 stones is reduced by taking 1 or 2 at a time and the player who takes the last stone wins. In the stones game the network learns only from wins and losses. "Carries" means the network was taught some numbers (for example 0, 1, 2, 5, 6, 7) and then answered "equal" correctly on the numbers it was not taught (3 and 4).

**Result.**

| Measurement | One neuron per value | One neuron holding the size | Binary digits |
|---|---|---|---|
| "Equal" on numbers never taught, inside the taught range, with all 28 held-back questions right | no | yes, on 8 of 10 runs | no |
| "Equal" beyond the taught range after long training (5 runs) | no | yes, on 5 of 5 runs | no |
| Training steps to finish "equal" on 0 to 7 after 0 to 5 is known (in brackets: starting from nothing) | 160 (290) | 30 (320) | 85 (225) |
| Hidden neurons in one network that climbed the 16-task ladder, median of 3 runs (in brackets: 16 separate networks) | 216 (301) | 497 (433) | 220 (285) |
| Stones game learned from wins and losses, runs that reached perfect play | 5 of 5 | 0 of 5 | 5 of 5 |

Learned codes (a few free numbers per value) lined up in order only for a task that depends on order, such as "less than". For "equal" they stayed scrambled.

**So what.** The size neuron is the only code that carried the idea of a number to numbers never shown, and it also made the task ladder network more than twice as large and could not learn the stones game, whose answer depends on the remainder after dividing by three, which a single size does not show. The right code depends on the task. This is why every later experiment must name its representation, and why the instruction in [finding J6](#j6) depends so much on how it is written.

**Records.** `t004-carry-over-numbers`, `t006-carry-over-robustness`, `t010-long-training-equal`, `t014-one-network-ladder`, `t015-stones-state-and-action`, `t003-learned-number-codes` (scripts in `growing_networks/work/tasks/`); the wiki page Representations, section 2, has the tables.

<a id="d1"></a>
### Finding D1. Every time the way a task is shown to the network was varied, the result changed, often several-fold.

| | |
|---|---|
| **When** | 12 December 2026, about 11:48 UTC (the last of the four comparisons; the others were reported at 11:00, 11:06 and 11:21); round three |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid as a pattern, because four comparisons, written by three different agents, each moved the result several-fold; each comparison on its own is Fair |

**Where the research stood.** Several agents were each measuring something else (how many neurons a set of tasks needs, how fast a stuck network recovers, how many games a player needs, whether a game can be learned from wins alone). They had each chosen a representation (how things become numbers) without comparing it. The question was whether that choice was a detail or a main cause. It follows [finding D2](#d2).

**Hypothesis.** We expected the representation to change results, and not merely by a few per cent. The grounds were [finding D2](#d2) and the failure in [finding C1](#c1), where the way the error was written, not the size of the network, explained a stuck network.

**Experiment.** Four measurements were each repeated with one thing changed, the way the task or the game is shown.
1. 32 random five-input tasks on one shared network, with true and false written as +1 and -1 or as 1 and 0. The measure was hidden neurons needed.
2. A set of 12 small tasks, each given the smallest network known to hold it and trained with an error that does not fade when the answer is confidently wrong (see [finding C1](#c1)). The measure was training steps until every task was learned, with true and false written as +1 and -1 or as 1 and 0.
3. Tic-tac-toe, with the board shown from the point of view of the player to move (two grids: my pieces, their pieces) or in fixed colours with a "who just moved" grid (three grids). The measure was games played until the player reached a score of 0.98, the share of positions in which it chose a best move, checked against an exact solution of the game, over 3 runs.
4. The stones game, learned only from wins and losses, with the pile shown one way per value, as binary digits, or as a single size, 5 runs each.

**Result.**

| Measurement | One way of showing | The other way |
|---|---|---|
| Hidden neurons for 32 five-input tasks (freeze old tasks, let new tasks read every neuron) | 19 with +1 and -1 | 30 with 1 and 0 |
| Training steps until all 12 small tasks were learned | median 60 steps with +1 and -1 | about 7 times more with 1 and 0 (median 404 steps) |
| Games to reach 0.98 at tic-tac-toe | 37,120 to 41,600 games, on 3 of 3 runs, with the two-grid form | 186,240 games on 1 of 3 runs with the three-grid form, about 5 times worse |
| Stones game learned from wins and losses | 5 of 5 runs, with one neuron per pile size | 0 of 5 runs with the pile as a single size |

**So what.** The representation is a main cause. Each experiment from now on has to name its representation and, where cheap, run a second one. [Finding D3](#d3) shows that no one way of writing numbers is best.

**Records.** `gr023-nodes-against-skills`, `gr020-wall-one-fixed-size` (code `growing_networks/work/growth/`), `exp-050-ttt-two-representations` (`growing_networks/work/bridge/`), `t015-stones-state-and-action` (`growing_networks/work/tasks/`); tables in the wiki page Representations.

<a id="d5"></a>
### Finding D5. One shared answer neuron can serve many tasks, provided the task can flip the sign of each hidden neuron.

| | |
|---|---|
| **When** | 12 December 2026, about 21:10 UTC (experiment s001); repeated on the shared network about 23:40 UTC; round four |
| **Outcome** | Supports conviction 1 |
| **How sure** | Solid for small logic tasks, since a second agent's code reproduced it; Thin for larger tasks, because each task has only 4 or 8 questions |

**Where the research stood.** Until round four, every task had its own answer neurons. One network that had learned 16 tasks therefore held 16 separate sets of outputs, which cannot scale, and a person sings, speaks and walks with the same voice and legs. The goal was a fixed set of outputs shared by all tasks. This builds on [finding A1](#a1), where tasks shared hidden neurons.

**Hypothesis.** We expected that if the task is named in an input and that name steers each hidden neuron, one answer neuron could serve all tasks, and that steering would work only if the steering number could be negative, so that one neuron can mean "same" for one task and "different" for another.

**Experiment.** Eight small logic tasks (and, or, same, different, and three-input and, or, parity and majority; 4 or 8 questions each) were learned by a network with 4 hidden neurons (neurons between the inputs and the answer) and one shared yes-or-no answer neuron. Four ways of naming the task were compared over 10 runs from different random starts: the task multiplies each hidden neuron's output by a number from -1 to +1 (a signed gate: a switch whose number is set by the task); the task multiplies it by a number from 0 to 1; the task is given as extra inputs; and a separate answer neuron per task (the control). A task counted as learned when every question was right. The cost was also measured at 16 tasks, and the design was extended to 40 tasks and to logic plus number tasks on one network.

**Result.**

| Way of naming the task | Runs, of 10, that learned all 8 tasks with 4 hidden neurons |
|---|---|
| The task multiplies each hidden neuron by a number from -1 to +1 | 10 |
| A separate answer neuron per task | 9 |
| The task as extra inputs | 4 |
| The task multiplies each hidden neuron by a number from 0 to 1 | 0 |

At 16 tasks the signed gate cost 1.2 times the work of one answer neuron per task; the other ways cost 1.8 to 2.9 times. Going from 8 to 40 tasks needed about 2 to 3 times as many hidden neurons, not 5 times. Two skills (logic and number comparison) shared one yes-or-no neuron, and six number tasks (add, one more, double, largest, smallest, absolute difference) shared one 7-neuron number output. A repeat by the agent `core`, on the shared network that all agents now use, gave 10 of 10 for the signed gate, 0 of 10 for the 0-to-1 gate and 4 of 10 for extra inputs. Two parts of the registered prediction were refuted: the control also failed once (9 of 10), and the signed gate learned 7 of 10 at 16 tasks with 6 hidden neurons.

**So what.** Shared outputs work, and they need a multiplier that can be negative. This is a step toward conviction 1, since many tasks sit on one set of neurons and one output. It does not yet show that the sharing is cheaper than separate networks. Taught one after another with nothing frozen, the signed gate kept only 3.1 of 8 tasks, the same as separate answer neurons (3.0), so the gate alone does not protect old tasks. [Finding J6](#j6) uses this design to answer tasks never trained.

**Records.** `s001-name-the-task`, `s003-gating-protects-old-tasks`, `s004-two-skills-one-output`, `s006-hard-gates`, `s007-shared-number-output`, `s010-forty-tasks` (code `growing_networks/work/shared_io/`, protocol at the top of `sio.py`); the repeat is `c002b-signed-gate-on-the-shared-network` in `growing_networks/work/core_next/`. The handoff is `swarm/agents/shared-io/handoff.md`.

<a id="d7"></a>
### Finding D7. A free label for each task, learned from experience, gave the network no way to answer a task it had not been trained on.

| | |
|---|---|
| **When** | 12 December 2026, about 21:21 UTC (experiment s005; s002 at 21:10); round four |
| **Outcome** | Against the hypothesis |
| **How sure** | Fair, because it agrees with [finding D4](#d4) from round two, but the tasks have only 8 questions |

**Where the research stood.** [Finding D4](#d4) had shown that a learned description did not let the network pick up a new task. We wanted to know whether the fault lay in the experiment or in the idea of a description with no structure.

**Hypothesis.** This tested whether the failure in [finding D4](#d4) came from that experiment's design. The hope was that a free learned label, with no structure, fitted from half of a held-back task's questions, would let the network answer the rest. It rested on the closeness found in [finding D4](#d4).

**Experiment.** There were 32 three-input tasks made of a base function (and, or, majority, if-then-else) with some inputs negated. Each task had its own free learned label (a few numbers, or a row of gate numbers per task). Six tasks were held back per run. A held-back task's label was found by fitting only its own numbers to half its questions, and the score was the share of the other half answered correctly, over 10 runs. The guess of the commonest answer in training scored 0.61.

**Result.** Fitted from half its questions, a held-back task was answered at 0.52 on the other half. That is no better than chance, and below 0.61 for guessing the commonest answer. A companion experiment (s002) showed that fitting on all of a task's questions gave 1.00 for every design, so that test is nearly empty: a new answer column fits any labelling. This agrees with the earlier result in round two (experiment l011, see [finding D4](#d4)).

**So what.** For skill to carry over to a new task, the description of the task must be built from parts that other tasks share. [Finding D6](#d6) tests exactly that.

**Records.** `s005-mastery-structured-family`, `s002-mastery-held-back-tasks` (script `growing_networks/work/shared_io/e2_mastery.py`); the earlier round-two experiment is `l011-new-task-description-from-examples`.

<a id="d6"></a>
### Finding D6. A network answered 83 to 86% of the questions of tasks it had never been trained on, when each task was named by an instruction built from shared parts.

| | |
|---|---|
| **When** | 12 December 2026, about 21:31 UTC (experiment s009; s008 at 21:24); round four |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, with one skill, one agent's code and 10 runs |

**Where the research stood.** [Finding D7](#d7) had shown that a free label carries nothing to a new task, and [finding D5](#d5) had shown that a task name can steer a shared network. The goal was a first measurement of mastery: how well a network answers tasks of a skill that it was never trained on. A skill is a family of related tasks, and mastery is the accuracy on tasks of the skill that were held back from training.

**Hypothesis.** We expected that if a task is described by parts (which basic function, and which inputs are negated), then a network trained on many combinations would answer new combinations from the description alone. This follows from the conclusion of [finding D7](#d7).

**Experiment.** There were 32 three-input tasks. An instruction of 7 numbers, each +1 or -1, named the task: four numbers said which basic function (and, or, majority, or if-then-else), and three said which of the three inputs were negated. Each run held back 6 combinations and trained on the other 26. The held-back combinations were then asked with only their instruction, with nothing fitted. Two ways of using the instruction were tried: as extra inputs, and as a signed multiplier on each hidden neuron. Each ran 10 times.

**Result.** The held-back combinations were answered at 83% to 86% accuracy. Guessing the commonest answer scores 35%. Copying the answer of the trained task with the nearest instruction scores 62%. Accuracy rose with the number of combinations trained.

| Combinations trained | 6 | 12 | 18 | 26 |
|---|---|---|---|---|
| Accuracy on the 6 held-back combinations (signed multiplier) | 65% | 80% | 82% | 86% |

With 12 combinations trained, the signed multiplier scored 80% against 70% for the same instruction as extra inputs. At 26 trained the multiplier did not beat the inputs, so the prediction that it would was refuted. On average 2.7 of the 6 held-back combinations were answered right on every question, so this is not complete mastery.

**So what.** Mastery of a held-back task from a description is possible, and it rose with the number of tasks trained. The description was written by a person, and the network did not find it. [Finding J6](#j6) pushes this further and asks the same question about learning the description itself.

**Records.** `s008-structured-instruction`, `s009-instruction-scale`, `s010-forty-tasks` and `s011-fewshot-instruction` (a correction from a few questions, which did not help); code `growing_networks/work/shared_io/e7_instruction.py`, `e8_scale.py`.

<a id="j6"></a>
### Finding J6. A network answered tasks it was never trained on at 0.99 accuracy when the instruction was written for it, but it could not learn that instruction itself, and writing the offset of a number task as one signed number instead of six on-or-off neurons lifted accuracy from 0.75 to 0.94 when the instruction was given as extra inputs.

| | |
|---|---|
| **When** | 13 December 2026, about 00:56 UTC (handoff; the experiments were reported between 23:27 on 12 December and 00:55); round five |
| **Outcome** | Mixed |
| **How sure** | Fair for four-input logic and for numbers, since gaps of 0.05 to 0.2 exceed the run-to-run spread of 0.04 to 0.1 and the coordinator's repeat agrees; Thin for the ranking of the three ways on three-input logic, whose tasks have only 8 questions |

**Where the research stood.** [Finding D6](#d6) had reached 86% on tasks never trained, from an instruction a person wrote. The goal now was to push mastery close to full, and to test two hopes. One was that the vector stored at every neuron, introduced in [finding J2](#j2), could serve as a key that decides which neurons a task uses. The other was that the network could learn the structure of an instruction for itself, which had failed in [finding D4](#d4) and [finding D7](#d7).

**Hypothesis.** We expected mastery to rise toward full as more of a skill is trained, and expected that the way the instruction is written would matter, because the instruction must say which tasks are near each other. A neuron-vector key should do at least as well as a direct gate, since it carries a stored description of what each neuron does.

**What the words mean.** Two small kinds of task were used, and the second needs a worked example.

*A number-relation task.* The question gives two numbers, a and b, each from 0 to 3. The task is a rule that says yes or no. One rule is "equal with an offset": the answer is yes when a equals b plus the offset. Take offset +1. Then a = 2 and b = 1 gives yes, a = 1 and b = 1 gives no, and a = 3 and b = 2 gives yes. With offset -2, a = 0 and b = 2 gives yes. The four relations used were equal (a = b + offset), less (a < b + offset), near (a is within 1 of b + offset) and sum (a + b is at least offset + 3). The offset runs from -3 to +3, and the answer can also be flipped. After repeated tasks were removed this left 40 tasks. Each run trained on 30 and held back 10.

*An instruction.* The network has the same inputs and one answer neuron for every task, so the question alone does not say which of the 40 rules is meant. An instruction is a short list of numbers, mostly +1 or -1, handed to the network together with the question and saying which task is being asked. For a number-relation task the instruction held 11 numbers: four for the relation (one of them +1), six for the offset, and one for the flip. The offset was the only part written in different ways. With the offset as one number the instruction held 6 numbers.

*Two ways of writing the offset into the instruction.*
1. As six on-or-off neurons (a thermometer). The first is +1 when the offset is at least -2, the second when it is at least -1, and so on up to at least 3. For offset +1 the six numbers are +1, +1, +1, +1, -1, -1. For offset +2 they are +1, +1, +1, +1, +1, -1. For offset -3 all six are -1.
2. As one signed number, the offset divided by 3. Offset +1 is 0.33, offset +2 is 0.67 and offset -3 is -1. Nearby offsets are nearby numbers, and the size of the number grows with the offset.

A third way, with one on-or-off neuron for each of the seven offsets and no order, was also tried.

**Experiment.** The agent `instructions` measured mastery: accuracy on tasks never trained, answered from the instruction alone with nothing fitted. It compared three ways of giving the instruction to the network. In the *direct gate*, each hidden neuron has learned weights that read the instruction and set a multiplier on that neuron (a gate). In the *key gate*, a small learned map turns the instruction into a task vector, which is compared with a learned vector stored at each neuron, and the result sets the gate (the neuron vector used as a key). In the *inputs* design, the instruction is extra input to the hidden neurons and cannot switch a neuron off. The skills were four-input logic (144 tasks, each made of one of five base functions, a choice of which of the four inputs are negated, and an optional flip of the answer) and the number relations above, ten runs each, nine registered experiments.

**Result.** Cells are mean accuracy on held-back tasks over 10 runs.

| Skill (tasks trained / held back) | Direct gate | Key gate | Inputs |
|---|---|---|---|
| Four-input logic (114 / 30) | 0.99 | 0.93 | 0.995 |
| The same, repeated by the coordinator on five other random starts | 0.977 | 0.932 | 0.989 |
| Four-input logic (50 / 30) | 0.745 | 0.681 | 0.842 |
| Four-input logic (10 / 30) | 0.48 | 0.48 | 0.51 |
| Number relations (30 / 10), offset as six on-or-off neurons | 0.58 | 0.63 | 0.75 |
| Number relations (30 / 10), offset as one signed number | 0.72 | 0.72 | 0.94 |
| Logic and number on one network with one answer neuron: the logic tasks | 0.90 | 0.80 | 0.92 |
| The same: the number tasks | 0.74 | 0.71 | 0.94 |

On four-input logic with 114 trained, the share of held-back tasks answered right on every one of their 16 questions was 81% for the direct gate, 40% for the key gate and 95% for inputs. Mastery with the direct gate rose with the share of the skill trained: 0.48, 0.57, 0.75, 0.89 and 0.99 for 10, 25, 50, 80 and 114 of 144 tasks, and below a quarter trained it was at chance.

- **The way the offset is written is a large lever.** With the offset as one signed number, the inputs design reached 0.94 against 0.75 with six on-or-off neurons, and 57% of held-back number tasks were right on every question against 13%. With one neuron per offset and no order it reached 0.66. A possible reason is that one number tells the network how near two offsets are. That was the registered hypothesis and was not tested separately.
- **A caution.** With the offset as one number, copying the answer of the trained task with the nearest instruction already scores 0.74. The gate designs (0.72) are therefore no better than copying a neighbour. Only the inputs design (0.94) is.
- **Neuron vectors used as keys do not beat the direct gate**, and cost 1.4 to 1.7 times as many stored numbers. This is the second negative result for the stored neuron vector after [finding J2](#j2). Neurons with similar or opposite vectors do similar jobs (pairs whose vectors had cosine above 0.5 or below -0.5 had a job correlation near 0.36, against 0.05 for pairs in between), but this does not turn into better answers on new tasks.
- **Learning the structure failed again.** A free learned vector for each task, fitted from 8 of a new task's 16 questions, gave 0.71 on the other 8, against 0.68 for a fresh small network and 0.63 for copying the nearest trained task. The hand-written instruction, with no questions at all, gave 0.96.
- **Two skills shared one network and one output** at 0.92 (logic) and 0.94 (number), but only with the instruction as inputs. Gates cost about half the compute (2.1 against 4.2 billion operations at 114 logic tasks) and lost about 0.2 on the number skill.
- **Nearly every neuron fired.** In the coordinator's repeat, 97 to 100% of hidden neurons fired for a task, so nothing here makes firing sparse.

**So what.** A skill can be mastered from instructions, close to full on four-input logic. This is the first clear case of mastery near 100% on tasks held back. The weakness is that a person wrote the instruction. This is the third round in which the network did not find the structure of a description for itself, and it is the main open problem on this line. The way forward the agent proposed is to let the network learn the coding, with a hidden layer and a pressure toward smoothness so that it puts the quantity on a line. The stored neuron vector as a key has not earned its cost. The result supports conviction 2 only in the sense that a task can be answered from a description of its parts. It does not show that the network learns a new task for less work.

**Records.** `i002-keys-vs-direct`, `i003-bigger-skills`, `i004-learn-the-structure`, `i005-two-skills`, `i006-new-base`, `i007-instruction-coding-numbers`, `i008-number-scalar-scale`, `i009-two-skills-scalar`, `i010-gate-and-inputs`; code in `growing_networks/work/instructions/` (`inst.py`, `e2_keys.py` to `e10_both.py`); handoff `swarm/agents/instructions/handoff.md`.

---

<a id="q4"></a>
### Finding Q4. A network chose for itself which form of output to answer on, with an evaluator that knew only which forms were acceptable: it learned all 11 taught tasks on 6 of 9 runs and 10 of 11 on the rest, and picked an acceptable form for tasks it was never taught, but that choice followed the words of the instruction and the values it gave for untaught tasks were mostly wrong.

| | |
|---|---|
| **When** | 16 December 2026, about 00:48 UTC; round twelve |
| **Outcome** | Supports the working hypothesis that a network can choose its own form of answer, at small scale; not yet shown that it understands what form an answer should take |
| **How sure** | Fair. Six random starts by the agent and three more by the coordinator, one size of network, eleven small tasks. The agent did not test whether the network reads meaning or only matches words. |

**Where the research stood.** In almost every experiment so far the program read a task's answer from neurons that it picked by the task's name. The audit of [finding P4](#p4) found this to be the commonest break of the rule of no outside hands: 20 of 85 findings. On 15 December 2026 the project owner set a new goal: "the network itself recommends which output should be used... I (the agent) decide what the output looks like... the evaluator will need to know the set of semantic forms an acceptable answer can take." One earlier result pointed the same way: a network that gave its answer as a single number could give a count it had never been shown ([finding L3](#l3)).

**Hypothesis.** We expected that a network could learn to choose an acceptable form of answer when it is told only whether its answer was right, at some extra cost in exposures compared with a network whose form is fixed by the program. This rested on [finding L3](#l3) and on [finding J6](#j6), where a written instruction let a network answer tasks it was not trained on.

**Experiment.** The agent `outputs` built a network with four **channels**. A channel is a named group of output neurons with one way of being read: one **number** neuron; ten **finger** neurons, where the answer is how many are on; one **yes-or-no** neuron; and a **left-or-right** pair for an action. Beside them sit four "answering here" neurons, one for each channel. The network's answer is whatever is on the channel whose "answering here" neuron is highest, so the choice is the network's own. The network has two layers of 128 hidden neurons. Its inputs are the question's numbers and the words of a written instruction.

The **evaluator** holds, for each task, the set of acceptable forms: for a sum, a number or fingers; for "a minus b", which can be negative, a number only; for "is a less than b", yes-or-no; for a push, an action. It marks a question right only when the answer is on an acceptable channel and the value is true. It never names a channel. While learning, the network picks a channel for each question, is told right or wrong, and is given the true value in the form of the channel it picked, when that channel can carry it. Eleven tasks were taught, and others were held back entirely. Two control arms had the program fix the channel; they break the rule of no outside hands and are labelled as controls. Every task's answers were true.

**Result.**

| Measure | The network chooses its channel | Control: the program fixes the number channel | Control: the program fixes fingers |
|---|---|---|---|
| Runs, of 6, with all 11 taught tasks learned within 600 rounds (a round shows every training question once) | 4 (the other 2 learned 10 of 11) | 6 | 6 |
| Showings of each question to learn a task, middle task (fewer is good) | 46.5 | 60.5 | not recorded |
| Held-back accuracy on the four tasks where a number or fingers would both do (1.00 is best) | 0.92 | 1.00 | 0.94 |

- **The network did learn to choose.** On taught tasks every answer came on an acceptable channel in the runs that learned, and choosing cost no more exposures than having the channel fixed.
- **The weak spot is a task with only one acceptable form.** "a minus b" may only be answered as a number. The choosing network failed to learn it within 600 rounds in 2 of 6 runs.
- **Number or fingers: the choice is all or nothing, and varies with the random start.** In the agent's runs the network put all four such tasks on fingers in 5 of 6 runs. In the coordinator's three runs it put them all on the number neuron in 2 and on fingers in 1. Fingers answered held-back questions a little worse than the number neuron (0.92 to 0.94 against 1.00).
- **Tasks never taught.** For three untaught tasks the network answered on an acceptable form in all 6 runs, and in all 3 of the coordinator's. The values were mostly wrong: about 0.3 of questions right. For ten untaught tasks it chose an acceptable form for 0.80 of questions, and for 0.42 when the instruction's words were blanked out. So the choice of form rides mostly on words shared with taught tasks.
- **One hopeful case.** A sum of four numbers was never taught. In the 3 runs that answered it on the number neuron, 70%, 87% and 94% of its questions were right.

The coordinator's repeat on three other random starts: 11, 11 and 10 of the 11 tasks learned; 51 to 73 showings of each question for the middle task; an acceptable form on every untaught question. These agree with the agent, except for which of number and fingers is preferred.

Under the rule of no outside hands, in the choosing arm the task is named only by inputs and the answer neurons are chosen by the network, which is what the owner asked for. Not met: the program runs a fixed number of rounds and records when a task was learned; no network was saved and loaded; compute was counted by formula.

**So what.** The owner's goal can be met in a first, small form: an evaluator that knows only the acceptable forms is enough for a network to learn where to put its answers, at no extra cost in exposures. The definitions of channel, acceptable form and evaluator that the agent proposed are now section 2b of `wiki/Formal definitions.md`. Three things are open. The choice of form follows the instruction's words, so it is not yet shown that the network understands what kind of answer a question calls for. A task with a single acceptable form sometimes sticks, perhaps because several tasks crowd one neuron. And the single number neuron answered held-back questions better than fingers, as [finding L3](#l3) suggested, yet the network often chose fingers, so "which form generalises" is not something it learns to prefer by itself.

**Records.** `o1` to `o5` (`o3` recorded as supported; `o1`, `o2`, `o4` and `o5` as refuted on a part of their predictions); code in `growing_networks/work/outputs/` (`chan.py` is the network and evaluator); handoff `swarm/agents/outputs/handoff.md`. The agent changed two files slightly after the first experiment ran.

<a id="r5"></a>
### Finding R5. Three output channels, one for each kind of answer (a quantity, a yes or no, a choice), with 14 answer neurons in all, served 37 tasks and a board game on one network, and in every run the network itself put every taught question on the right channel.

| | |
|---|---|
| **When** | 16 December 2026, about 03:30 UTC; round thirteen |
| **Outcome** | Supports the owner's goal that the network chooses its own output, with a formal scheme proposed; not yet for tasks never taught, and not cheap |
| **How sure** | Good on the main result (10 runs on 37 tasks; 44 runs on the smaller set; the coordinator's 10 other random starts agreed). Fair on which training signal is best. Compute was counted by formula and nothing was timed. |

**Where the research stood.** The project owner ruled on 16 December 2026 that answer neurons should be as few as possible ("I don't have a million hands or legs or voice boxes"), that outputs which mean different things need different channels even when both are whole numbers, and that the evaluator needs a formal way to know which output is in use. A **channel** is a named group of output neurons with one way of being read. [Finding Q4](#q4) had shown that a network with four channels and one "answering here" neuron for each could choose an acceptable channel, with an evaluator that knows only what is acceptable; but a task with a single acceptable channel sometimes stuck on a wrong one.

**Hypothesis.** We expected a small fixed set of channels to cover the task bank and a game, and the sticking of finding Q4 to come from offering two acceptable forms (a number neuron and "fingers") for the same task.

**Experiment.** The agent `channels` read the literature on how networks choose where to output, then proposed a scheme and tested it. Every answer has one **kind**: a **quantity** (a whole number that counts or measures), a **verdict** (yes or no), or a **choice** (one option of the actor's own doing, such as a push to the left or a cell to play). There is one channel for each kind: one number neuron; one yes-or-no neuron; nine option slots (nine because three in a row has nine cells). Three **answering neurons**, one for each channel, are ordinary outputs of the network; the channel in use is the one whose answering neuron is highest. The evaluator marks an answer right only if the channel in use is the channel of the task's kind and the value read is true. It never names a channel. That makes 14 output neurons in all. The network was taught 34 tasks of the task bank, two push tasks and the game three in a row (37 tasks), each told by a written instruction, on 10 random starts. Compared: adding the "fingers" channel of finding Q4; one number neuron for every kind of answer; and two training signals. Under the signal `right`, the network is rewarded when its answer is right. Under `form`, it is rewarded when the channel it chose is of an acceptable kind, whether or not the value was right; this is a declared outside hand, since it tells the network one bit about form.

**Result.**

| Measure | Three channels | Good or bad |
|---|---|---|
| Runs, of 10, in which every taught question was answered on an acceptable channel | 10 | Good |
| Runs, of 10, in which all 37 tasks were fully right at once | 9 (the tenth missed two number tasks) | Good |
| Held-back positions of three in a row given a perfect-play move, with a separate choice channel | 84% | Good |
| The same, with one number neuron used for every kind of answer | 24% | Bad: different meanings need different channels |

- **The owner's tenet is borne out.** Squeezing a board move and a sum onto the same number neuron wrecked play on positions not seen in training (24% against 84%).
- **Fingers were not the cause of sticking.** With or without the fingers channel, a task was sometimes answered wholly on a wrong channel (2 of 12 runs and 3 of 12).
- **The training signal was the cause.** On the 11 tasks of finding Q4, rewarding an acceptable form left no task on a wrong channel in 44 runs; rewarding only right answers left one in 8 of 44. The coordinator's repeat on ten other random starts: 0 of 10 against 2 of 10, with all 11 tasks right on 10 of 10 against 8 of 10. That agrees.
- **Tasks never taught are routed by the words of the instruction, and sometimes wrongly.** Untaught number tasks and an untaught push went to the right channel every time. Untaught yes-or-no tests about arithmetic ("is a minus b equal to c?") went to the number neuron every time; teaching three more such tests raised the share on an acceptable channel only from 0.04 to 0.39.
- **It is not cheap.** By formula, teaching the one network cost 9 to 56 times the compute of 37 separate networks, depending on how wide those are. It stored 0.045 times the numbers of 37 networks of 128 neurons, and about as many as 37 networks of 16 neurons.

Declared outside hands: the evaluator writes the true value on the channel the network chose; the `form` signal adds one bit; the program stops the run; game answers come from an exact solver. Every task taught was true.

**So what.** There is now a concrete answer to the owner's request: three kinds of answer, one channel for each, three answering neurons that say which channel is in use, and an evaluator that reads only that channel. It is written as a proposal in `swarm/agents/channels/proposed_2b.md`, and its rules are added to section 2b of `wiki/Formal definitions.md`. The number of answer neurons will grow only with the largest set of options (nine here); the agent suggests a pointer over the options to stop even that. Two things remain open. The network does not yet understand what kind of answer a question calls for; it matches words, so a new kind of question can go to the wrong channel. And the `form` signal is an outside hand that should be removed in time.

**Note added 16 December 2026, 09:30 UTC (the agent made an assumption that does not hold, and more investigation is needed).** The table above reads the 24% as "different meanings need different channels". The experiment does not show that. It compared a move written on the whole-number neuron that also carries sums with a move written on one of nine booleans. A move written on a whole-number neuron of its own was not tried, so the harm may come from sharing the neuron, or from writing a move as a number, or both. The project owner ruled at 09:10 UTC that separate channels for different meanings are allowed and not required, that one whole-number output for every whole-number answer would be "great" if it works, and that the evaluator expects an output type or a set of types and never a specific neuron. Section 2b of `wiki/Formal definitions.md` is rewritten to match, and the proposal of this finding (one channel for each kind of answer, exactly one acceptable channel for each task) is replaced. The missing arms go to the agent `protocol` in round fourteen.

**Records.** `ch001` to `ch007` (`ch001`, `ch005`, `ch006`, `ch007` supported; `ch002`, `ch003`, `ch004` refuted); code in `growing_networks/work/channels/`; handoff `swarm/agents/channels/handoff.md`; the proposed definitions `swarm/agents/channels/proposed_2b.md`; reading notes `swarm/agents/channels/reading.md`.

<a id="part-5"></a>
## Part 5. What to practise, and when

When a network learns tasks one after another, it can forget old tasks, and going back to practise them costs compute. This part asks when to go back, what looking for forgotten tasks costs, whether the choice of schedule should favour reusing old neurons, and whether a learner can choose its own next task. It bears on conviction 2, because a learner that practises old tasks well is the one that can start a new task from what it already knows. The shortest summary is that going back only to a task that has slipped is much cheaper than practising everything ([finding E1](#e1)), looking for slips is not free ([finding E2](#e2)), and the simplest chooser of the next task is to skip tasks already learned ([finding K3](#k3)). Read [finding E1](#e1) first.

<a id="e1"></a>
### Finding E1. Going back to practise only a task that has slipped learned as many tasks as practising everything, for about a fifth of the compute.

| | |
|---|---|
| **When** | 12 December 2026, about 11:16 UTC (experiment l016; earlier experiments l007 at 03:17 and l015 at 03:54); round three |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid for these tasks, since 40 paired sequences were used and the cost of the tests was paid |

**Where the research stood.** A network that learns tasks one after another forgets the earlier ones when nothing protects them. [Finding A4](#a4) showed that freezing protects old tasks but blocks tighter sharing. We needed a cheap rule, without freezing, for when to go back to an old task.

**Hypothesis.** We expected that practising only the tasks that had slipped (or were not yet learned) would keep nearly all tasks learned for far less work than practising all tasks at every step. In round two the cost of the looks had been left out, so round three charged for them.

**Experiment.** Sequences of 6 three-input yes-or-no tasks, drawn from a pool of 40, were learned one after another by one network that added a hidden neuron when learning stalled. A task was learned when every question was right, and the score was the share of the six tasks learned at the end of the run. Each schedule was run on the same 40 sequences (paired). Schedules compared: practise only a slipped task, looking every 5 steps; practise every task at every step; never go back; look at every step; look every 25 steps. Compute was counted in connection uses (one use is one multiplication and addition along a connection), and every test of an old task was charged.

**Result.**

| Schedule | Share of the 6 tasks learned at the end | Compute, in connection uses |
|---|---|---|
| Go back only to a slipped task, looking every 5 steps | 0.950 | 178,000 |
| Practise everything at every step | 0.950 | 896,000 |
| Never go back | 0.617 | 193,000 |
| Go back only to a slipped task, looking at every step | 0.971 | 371,000 |

Looking every 25 steps gave 0.942 and was 0.050 worse than every 5 steps at four tasks. Round two, counting training examples and not compute, had found the same ranking: 0.958 of tasks learned at about 4,000 examples against 0.967 at 21,900 for practising everything, and the ranking held under three other settings of the network rule.

**So what.** Practise only what has slipped, and look every few steps, not every step. With old tasks protected by freezing, never going back became the cheapest ([finding A4](#a4)).

**Records.** `l016-schedules-with-work`, `l007-simple-schedules`, `l013-schedule-space-search`, `l015-schedule-result-under-other-network-rules`; code `growing_networks/work/language/l016_work_schedules.py`, table `l016_paired.txt`; handoff `swarm/agents/language/handoff-round3.md`.

<a id="e2"></a>
### Finding E2. Testing old tasks costs compute and should be done rarely.

| | |
|---|---|
| **When** | 12 December 2026, about 11:16 UTC (experiment l016); round three |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because it rests on one experiment on six tasks of three inputs |

**Where the research stood.** The schedule in [finding E1](#e1) depends on looking at old tasks to see whether they have slipped. In round two a look had been free, which made frequent looking seem harmless. We needed the real price.

**Hypothesis.** We expected a look at an old task to cost as much as answering its questions, and that looking at every step would be too dear for what it bought.

**Experiment.** The same 40 sequences of 6 tasks as in [finding E1](#e1). A look at a task was charged at the compute of answering all its questions. Looking every step, every 5 steps and every 25 steps were compared with free looking.

**Result.** Counting the tests raised the compute 1.5 times when looking every 5 steps and 3.2 times when looking every step, against what free looking would have said (117,000 connection uses at every 5 steps). Looking every step bought 0.021 more of the tasks learned (interval +0.004 to +0.046) for 2.1 times the compute.

**So what.** Look rarely. One caution: a look was charged for each task separately although the six tasks share the same eight inputs, so looking is overstated, which favours schedules that look little.

**Records.** `l016-schedules-with-work`, as in [finding E1](#e1).

<a id="e3"></a>
### Finding E3. Ranking strategies on compute alone already favoured reuse of old neurons.

| | |
|---|---|
| **When** | 12 December 2026, about 11:43 UTC (experiment s200); round three |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because the held-back sets were small (6 sequences) and five repeats were run |

**Where the research stood.** The project owner had ruled that cost counts as compute and memory. The earlier search ([finding F2](#f2)) ranked strategies by a mix of scores, and [finding F3](#f3) found that this ranking was mostly luck. We needed to know whether a strict ranking, mastery first and then work, produces reuse of old neurons without being asked to.

**Hypothesis.** We expected that when compute is part of the score, strategies in which a new task reads old neurons would win, because reading is cheaper than building. An explicit reward for each neuron shared by two or more skills should add some more.

**Experiment.** 40,000 random teaching strategies were each run on 6 sequences of 4 to 8 three-input tasks and ranked by the share of tasks learned (in steps of 0.02), then by least work (every test question counted). The 757 best were re-scored on four fresh random starts. The best 50 were examined, and a second score B added a reward of a factor 0.8 per neuron that two or more skills depend on. Held-back sequences, five repeats.

**Result.** Of the 50 best strategies ranked on learned tasks and work, 78% let a new task read old neurons, against 50% of random strategies. The ten best ended with 0.89 neurons depending on two or more skills. With the extra reward the ten best ended with 1.03 such neurons at 0.985 of tasks learned against 0.982, a ratio of 1.13 at the median of 5 repeats, against the registered prediction of at least 1.2, so that part was refuted.

**So what.** Scoring on work already favours reuse. One caution: the single best strategy under score A shares nothing, so score A alone can pick a winner that does not share.

**Records.** `s200-search-work-reuse-strength-rules-local` (`growing_networks/work/search/`, handoff `swarm/agents/search/handoff-round3.md`).

<a id="k3"></a>
### Finding K3. A learner that chose its own next task learned the 16 tasks of the task ladder for less compute than a fixed order, and most of the saving came from skipping tasks already learned.

| | |
|---|---|
| **When** | 13 December 2026, about 03:12 UTC (chooser's report); whole-task-ladder check by the coordinator about 14:22 UTC; round six |
| **Outcome** | Mixed |
| **How sure** | Solid that choosing beats the fixed order, since the direction held on 30 of 30 runs over three sets of random starts; Fair for the whole-task-ladder learning compute ratio, with ten runs and sizes from a coarse list |

**Where the research stood.** Round six was working toward the one-network milestone: one shared network learning many tasks for no more compute than separate networks (conviction 1). The best results so far ([finding B4](#b4) and [finding J7](#j7)) cost more than separate networks. A learner that picks its own next task might close the gap by not wasting steps. [Finding E1](#e1) had already shown that skipping tasks that are right saves work.

**Hypothesis.** The project owner asked for a rule that trains the task whose loss is falling fastest ("learning progress"). We expected it to beat a fixed easy-to-hard order and a random order, and possibly to find the hand-written order of the ladder by itself.

**Experiment.** The agent `chooser` put all 16 tasks of the task ladder (copy, not, and, or, same, different, a three-term expression, equal, less, one more, add, a calculator task, and four bracket tasks) on one network of 40 hidden neurons. A hidden neuron sits between the inputs and the answers, and each task has its own group of answer neurons. All weights were left open, so learning one task could change what another task used. A chooser decided which task's questions the next training step used. Compute counted multiplications and additions in training and in tests, with a check of all 16 tasks every 25 steps. A task was learned when every question was right. Ten runs each.

**Result.** Compute in billions of multiplications and additions, median of 10 runs; every way learned all 16 tasks on every run.

| Way of choosing the next task | Compute (billion operations) |
|---|---|
| Learning progress | 3.06 |
| A random task among those not yet learned | 3.10 |
| The task with the largest loss | 3.17 |
| All tasks at every step | 3.55 |
| A random task at every step | 4.15 |
| The fixed order, easy to hard | 4.21 |
| Hard to easy | 5.41 |

The coordinator repeated it on five other random starts: learning progress 3.01, random among those not yet learned 3.60, fixed order 4.04.

- **Most of the saving is from skipping tasks already learned.** Learning progress was 1% below "random among the not yet learned" on the agent's first ten starts and 9% below on ten more. The agent does not count that as a result.
- **The learner did not rediscover the hand-written order.** Agreement with that order was 0.78 for learning progress and 0.79 for a random task each step (1 means identical). Small tasks come first whatever is chosen.
- **A stall signal pointed at the right tasks.** With only 12 hidden neurons, the first task to stall was the calculator task or a bracket task on 10 of 10 runs. Adding a neuron on each stall, from 4, learned all 16 and ended at 22 neurons, at about four times the compute of starting with 40.

*Whole-ladder check by the coordinator.* The coordinator trained each of the 16 tasks alone, at the size that made each cheapest, and compared (ten new random starts, `growing_networks/work/coordinator/ladder_ratio.py`).

| One shared network of | Compute against 16 separate networks (median) | Runs where it was below 1 |
|---|---|---|
| 24 hidden neurons | 7.80 times | 0 of 10 |
| 40 hidden neurons | 1.48 times | 0 of 10 |
| 56 hidden neurons | 1.14 times | 2 of 10 |
| 72 hidden neurons | 1.03 times | 4 of 10 |
| 96 hidden neurons | 1.03 times | 4 of 10 |

**So what.** A task chooser is worth having, and the simplest version (do not train what is learned) gets most of the benefit. Curiosity does not find the right order at this scale. With a larger network and a learner that chooses its own task, one network now costs about the same as 16 separate networks (1.03 times). That is down from 2.2 times in round five and 5.7 times in round three. It is not yet below 1, so this is **Not yet (conviction 1)**, and the size of the network mattered a great deal. The cheapest separate networks for the three largest bracket tasks were the largest size tried (56), so they might be cheaper still. [Finding L4](#l4) later reported 0.85 times, and [finding M4](#m4) and [finding N4](#n4) corrected that comparison.

**Records.** `ch001-choosers-fixed-size`, `ch002-stall-fixed-small`, `ch003-grow-on-stall`, `ch004-progress-vs-skipping-learned` (code `growing_networks/work/chooser/`, handoff `swarm/agents/chooser/handoff.md`, rule `proposal-rule.md`); whole-task-ladder check `growing_networks/work/coordinator/ladder_ratio.py` and `ladder_ratio.json`.

---

<a id="p2"></a>
### Finding P2. One learner that runs all of its own practice by five written rules learned the 16-task ladder with about 0.7 times the work of learners whose practice is laid out for them, and learned 16 unrelated tasks on one network with about 0.6 times the work of separate networks, but it was no better than the round-six chooser and it does not make answering cheaper.

| | |
|---|---|
| **When** | 13 December 2026, about 23:50 UTC (experiments 23:20 to 23:48 UTC); round eleven |
| **Outcome** | Supports the three core ideas working together; supports conviction 1 for teaching on unrelated tasks, with a caution about the comparison; not yet for answering |
| **How sure** | Fair to good on the task ladder (10 random starts, every task right in every run, and the coordinator's repeat on five others agreed). Fair on the unrelated tasks, because the shared learner had two advantages the separate networks did not have, described below. |

**Where the research stood.** The project owner named three findings as the core of the project. A learner that picks its own next task and leaves learned tasks alone used less work than a fixed order ([finding K3](#k3)). Going back only to a task that has slipped matched practising everything at a fraction of the work ([finding E1](#e1)). A rule that adds a neuron when learning stalls learned tasks that training alone could not ([finding C2](#c2)). These had been shown one at a time. Nobody had put them in one learner. The worst result so far for sharing was also waiting: 16 different operations on the same two numbers, taught to one network with practice laid out by hand, cost 2 to 49 times separate networks ([finding L6](#l6)).

**Hypothesis.** We expected one learner running all three ideas by itself to use less work than a learner whose order and practice are laid out for it. This rested on [finding K3](#k3), where most of the saving came from not training tasks already learned, and on [finding E1](#e1).

**Experiment.** The agent `selfpaced` built a learner that is handed a set of tasks and a small network, and nothing else. It follows five rules, and the cost of following them is charged.

1. **Choose.** Train the open task whose loss is falling fastest. (Loss is a measure of how wrong the answers are. A task is open if the learner does not believe it is right and has not given it up.)
2. **Test.** Every 25 training steps, test every task believed right.
3. **Practise.** A task that a test finds wrong becomes open again. Nothing else is practised.
4. **Grow.** Add 4 neurons when the summed loss of the open tasks has not fallen by 5% in 30 steps.
5. **Give up.** Drop a task after 3 additions of neurons that did not cut its loss by a fifth. The agent added this rule, because without it a task that cannot be learned would make the learner grow for ever.

It was compared on the task ladder (16 tasks ordered from easy to hard) with two learners whose practice is laid out, and with the round-six chooser of finding K3. It was also run on the unrelated tasks of finding L6. Work means multiplications and additions actually performed, counted the same way for every learner, with tests and growth included. A slip is a test finding a task wrong that the learner believed right.

**Result.**

| Learner, on the 16-task ladder, one shared network of 40 neurons | Work, in billions of multiplications and additions (less is good) | Slips (fewer is good) |
|---|---|---|
| Fixed easy-to-hard order, every earlier task practised at every step | 4.11 | 344 |
| Fixed order, practice only on tasks a test found wrong | 3.76 | 193 |
| The round-six chooser | 2.71 (best) | 70 |
| The self-paced learner | 2.91 (good: 0.71 and 0.77 times the two laid-out learners) | 122 |

Every learner got every task right on all 10 runs. The coordinator's repeat on five other random starts gave 0.68 times the second laid-out learner, which agrees.

- **It is not better than the round-six chooser.** It used 7% more work and slipped more often. The agent did not find out why. So choosing by "loss falling fastest" adds nothing over the chooser; the saving is from leaving learned tasks alone.
- **Tests are cheap.** They are 1% of the work, so cheaper ways of noticing a slip saved at most 3%.
- **Unrelated tasks.** On 4, 8 and 16 different operations on the same two numbers, the learning compute ratio was 0.76, 0.64 and 0.58. (The learning compute ratio is the work of teaching the one shared network divided by the work of teaching separate networks, one per task; below 1 is good.) The coordinator's repeat gave 0.59 at 16 tasks. The same network taught by laid-out practice cost 1.54 to 1.80 times separate networks, so the rules made the difference. With 32 neurons from the start and no growth, the self-paced learner was level (1.03), so the growth rule is needed for the saving.
- **A task that cannot be learned.** A task of coin-flip answers too large to memorise was given up on 9 of 10 runs, but it still cost 22% of the work before the learner gave up. A copy of a task already known cost 0.3%.
- **The other two ratios.** On the task ladder, against separate networks grown from small, teaching was about level (0.96 on the agent's ten runs, 1.12 to 1.17 on two repeats), answering one question cost 3.34 times as much (bad), and the stored numbers were 2.11 times as many (bad). On the 16 unrelated tasks the three ratios were 0.58 (good), 1.45 (bad) and 0.68 (good).

Cautions. On the unrelated tasks the comparison favours the shared learner in two ways: its answer neurons have direct links from the inputs, which the separate networks did not have, and it was tuned more. The separate networks there are the fixed-size tuned ones of finding L6, not the cheaper grown ones. The rule of no outside hands is met while learning, since every decision is made by the five rules. It is not met while answering: which answer neurons respond is chosen by the task's number, a look-up outside the network. A rewrite in PyTorch from the text of the rules gave the same cost (1.03 times).

**So what.** The three core ideas work as one learner with no outside schedule, and that learner turned the project's worst case for sharing (unrelated tasks, 2 to 49 times) into about 0.6 times, subject to the caution above. What it does not do is make answering cheaper: every question still runs every shared neuron. The next steps are to remove neurons after learning, to replace the look-up by task number with something inside the network, and to repeat the unrelated-task comparison against separate networks that have the same links and are grown from small.

**Records.** `sp001` to `sp008` (`sp001` is recorded as refuted, because the learner missed the agent's own 5% margin against the chooser); code in `growing_networks/work/selfpaced/` (`sp.py` holds the learner, `sp_torch.py` the PyTorch rewrite, `verify.py` a 49-second repeat on new random starts); handoff `swarm/agents/selfpaced/handoff.md`.

<a id="q2"></a>
### Finding Q2. Showing a network tasks it has already learned does make it forget them less: showing them again every 25 steps cut slips from 88 to about 20 on the task ladder and raised durability from 0.79 to 0.90, and spacing the showings out got most of that for less; of the self-paced learner's hand-set numbers, only the step size and the stall window changed the cost much.

| | |
|---|---|
| **When** | 16 December 2026, about 00:40 UTC; round twelve |
| **Outcome** | Supports the hypothesis that showing learned tasks again protects them; a measurement on the hand-set numbers |
| **How sure** | Good on slips (10 random starts on two sets of tasks, and the coordinator's five others agreed closely). Fair on durability (differences of 0.01 to 0.03 between arms on the task bank are inside the spread between random starts). Fair on the hand-set numbers (5 random starts, each number only halved and doubled). The cost in compute is not settled: see the coordinator's repeat. |

**Where the research stood.** The self-paced learner of [finding P2](#p2) follows five rules: train the open task whose loss is falling fastest; every 25 steps test every task it believes it has learned; train again only a task that a test found wrong; add 4 neurons when the open tasks stop improving; give up on a task after 3 additions of neurons that did not help. A **slip** is a task that was fully right and is found wrong again. Practising only slipped tasks had matched practising everything at about a fifth of the work ([finding E1](#e1)). The project owner asked two things: whether showing a network tasks it has already learned makes it less likely to forget them, and whether the learner's many hand-set numbers had been tested. The owner also asked that the durability of learning be measured.

**Hypothesis.** We expected that showing learned tasks again would cut slips and raise durability, at a cost in exposures, and that only a few of the hand-set numbers would matter. This rested on [finding E1](#e1) and on [finding M7](#m7), where slips grew from 8 to 100 as tasks were added.

**Experiment.** The agent `durable` gave the self-paced learner five other rules for practice, each run inside the learner:

- **Today's rule**: practise only a task a test found wrong.
- **Show again at a fixed interval**: every learned task gets one training step every 25 steps, or every 100.
- **Show again at growing intervals**: the interval starts at 25 steps and doubles each time the task is found still right.
- **Extra steps**: train a task for 10 or 30 more steps after every question is right, before counting it as learned.
- **Control**: no tests and no practice at all.

The tasks were the task ladder (16 tasks from easy to hard, on 40 hidden neurons) and 24 tasks of the task bank in an order mixed across skills. Ten random starts each. Slips were counted by a separate check every 25 steps that the learner never sees. An **exposure** is one showing of one question. **Durability** was measured in two phases: the first tasks were taught under each rule; then the remaining tasks were taught with no test and no practice of the first; durability is the share of the first tasks' questions still right. **Relearning saving** is how much cheaper a task is to learn again afterwards, from 0 (no cheaper) to 1 (free). For the hand-set numbers, each was halved and doubled in turn on the task ladder, 5 random starts.

**Result.**

| Rule for practice | Slips on the task ladder (fewer is good) | Slips on 24 tasks of the bank | Tasks still right at the end, ladder / bank |
|---|---|---|---|
| Today's rule: practise only what slipped | 88 | 94 | 16 of 16 / 24 of 24 |
| Show again every 25 steps | 19.5 (good) | 37.5 (good) | 16 / 24 |
| Show again every 100 steps | 55.5 | 80 | 16 / 24 |
| Show again at growing intervals | 36 (good) | 46.5 (good) | 16 / 24 |
| 30 extra steps after "every question right" | 77.5 (no real gain) | 154.5 (worse) | 16 / 24 |
| Control: no tests, no practice | few, because little is left to slip | | 4 of 16 / 3 of 24 (very bad) |

| Durability: share of the first tasks' questions still right after the later tasks (higher is good) | Today's rule | Show again every 25 steps | Growing intervals | 30 extra steps | Control |
|---|---|---|---|---|---|
| Task ladder, first 8 tasks, then 8 more | 0.79 | 0.90 | 0.89 | 0.97 | 0.75 |
| Task ladder, first 12 tasks, then 4 more | 0.81 | 0.87 | 0.86 | 0.89 | 0.73 |

- **Without tests and practice, almost everything is forgotten.** The control ended with 4 of 16 ladder tasks right and 3 of 24 bank tasks right.
- **Showing learned tasks again works, and spacing it out is the best value.** Growing intervals got about three quarters of the cut in slips of the 25-step rule for about half the extra compute.
- **Extra steps after learning** give the highest durability on small tasks but cost 10 to 100 times more for each exposure spent, and do not cut slips while learning goes on.
- **Relearning saving** was 0.64 to 0.92 across the rules and rose with durability: a task that had been shown again came back more cheaply.
- **Compute.** The agent found that the rules which show tasks again cost 1.08 to 1.15 times the compute of today's rule on the task ladder. The coordinator's repeat found them no dearer (0.86 to 1.00 times). The difference is inside the spread between random starts, so the cost in compute is small and not settled.

The hand-set numbers:

| What changing the number does | Numbers |
|---|---|
| Changes the cost much | The step size (a step half as large cost 1.41 times the compute; a step twice as large changed nothing). The stall window, which is the number of steps without progress before neurons are added (1.13 to 1.21 times the compute) |
| Changes exposures and slips, not compute | The number of neurons added at a time. The number of steps between tests (testing every 12 steps instead of 25 halved the slips for no more compute) |
| Changes nothing, within about 10% | The window for judging progress, the share of random choices, how large a fall counts as progress, the share of questions tested, the starting size, the spread of the starting weights |
| Never came into play on the task ladder | The cap on neurons and the two give-up numbers, which act only on a task that cannot be learned |

- **One number was replaced by something the learner measures.** Adding as many neurons as there are open tasks, in place of "add 4", cost 0.94 times the compute and 0.80 times the exposures on the task ladder. On the bank it cost 1.15 times the compute and 0.77 times the exposures. A stall test that the learner sets for itself was worse (1.24 times the compute).

The coordinator's repeat on five other random starts, task ladder: slips 91 for today's rule, 21 for every 25 steps, 58 for every 100 steps, 34 for growing intervals, 79 for 30 extra steps, and the control ended with 3 of 16 tasks right. These agree with the agent.

Under the rule of no outside hands this experiment, like [finding P2](#p2), picks each task's answer neurons by the task's number, and its code is not PyTorch. Every task was true.

**So what.** The answer to the owner's question is yes. Tasks already learned should be shown again now and then, at intervals that grow while the task stays right; this is cheaper than waiting for a task to slip and much cheaper than over-practising it at the start. It also means the learner's default should change: test more often (every 12 steps) and add neurons by the number of open tasks. What this does not give is learning that lasts with no practice at all. With practice stopped, a network forgot three quarters of its tasks. Durability without practice is still an open problem, and it is the one the owner cares most about.

**Records.** `dp001` to `dp009` (seven recorded as supported; `dp002` refuted because its first way of measuring durability left later tasks unlearned, and it was redone as `dp003` and `dp004`; `dp009` refuted because the rule for neurons added cost 1.15 times the compute on the bank, above the agent's own limit of 1.1). Code in `growing_networks/work/durable/` (`dp.py` is the learner); handoff `swarm/agents/durable/handoff.md`. The agent changed `dp.py` after the first seven experiments ran and did not re-run them.

<a id="part-6"></a>
## Part 6. Searching for rules

Instead of writing a teaching rule by hand, we can let a program draw many random rules from a small family, run each on a set of tasks, and keep the best. This part asks whether such a search finds rules that work on tasks it never saw, whether it can beat the best rule written by a person, and what goes wrong in the method. It bears on both convictions only indirectly: it is a way to find rules that share neurons and carry work over, but it has found no rule better than the hand-written ones. Read [finding F3](#f3) first for the main lesson on method.

<a id="f1"></a>
### Finding F1. A blind search over teaching strategies found rules that worked on tasks it never saw and rediscovered the hand-written ideas.

| | |
|---|---|
| **When** | 12 December 2026, about 02:37 UTC (experiment s000); with carry-over in the score, about 04:44 UTC (s100); round one |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because the search was large but the held-back sets were small and used five repeats |

**Where the research stood.** Hand-written rules for teaching one network several tasks (see [finding A1](#a1) and [finding C2](#c2)) had each been found by a person after many trials. We wondered whether a machine could find such rules faster and whether they would hold on harder tasks.

**Hypothesis.** We expected a search over a family of strategies, scored on tasks learned, examples used and neurons, to find rules at least as good as grow-when-stuck, the first hand-written rule (add a neuron when learning stalls), and to keep working on harder tasks than it had seen.

**Experiment.** The family had 15 choices (how long to wait before growing, how large the new neuron's connections start, which tasks the neuron feeds, whether to remove idle neurons afterwards, and so on). 264,000 strategies were scored (144,000 random and 120,000 bred over 80 generations), each on 8 sequences of 2 or 3 tasks of two inputs. The best were then tested on sequences the search had not seen: new two-input sequences, two-input functions never seen, and random three-input functions, with five repeats from different random starts.

**Result.** Share of tasks learned at the end, held back:

| Held-back set | Grow-when-stuck | Best strategy found | Mean of the ten best |
|---|---|---|---|
| New two-input sequences from the same pool | 0.975 | 1.000 | 1.000 |
| Random three-input functions | 0.438 | 0.646 | 0.607 |

On three-input functions the best strategy used 1.6 hidden neurons and 33% of the example budget; grow-when-stuck used 5.1 and 63%. Breeding raised the average but found nothing that random search had not. All 200 top strategies waited only 10 steps before growing, gave the new neuron large starting connections, and removed idle neurons once a task was learned. Carry-over was widened in a second search of about 72,000 strategies scored with reuse of old neurons in the score: 98% of the 50 best let a new task read old neurons (50% of all draws) and 98% started a new neuron lined up with what was still wrong (50%).

**So what.** A search can rediscover the hand-written ideas and add two: let the new neuron feed only the task being learned, and remove idle neurons afterwards. It had not beaten the hand-written rule on tasks learned, see [finding F2](#f2).

**Records.** `s000-search-over-strategies` and `s100-search-with-carry-over` (code `growing_networks/work/search/`, handoffs `swarm/agents/search/handoff.md` and `handoff-round2.md`).

<a id="f2"></a>
### Finding F2. Search tied the best hand-written rule on tasks learned, and did not beat it.

| | |
|---|---|
| **When** | 12 December 2026, about 04:44 UTC (experiment s100); round two |
| **Outcome** | Against the hypothesis |
| **How sure** | Fair, because the held-back sets were small, and the hand-written rules were the agent's own rendering of them |

**Where the research stood.** [Finding F1](#f1) showed that a search works. The next question was whether it improves on a person's best rule once reuse of old neurons is in the score.

**Hypothesis.** We expected the search to beat freeze-and-read (lock the connections old tasks need, then let the new task read every neuron). The expectation rested on [finding F1](#f1).

**Experiment.** About 72,000 random strategies were scored on 19 three-input sequences (related pairs and chains and unrelated pairs and triples), then the 3,000 best were re-scored on four fresh random starts. Held back: new three-input sequences, four-input sequences, and unseen kinds, five repeats.

**Result.** Share of tasks learned at the end:

| Held-back set | Hand-written freeze-and-read | Mean of the ten best found |
|---|---|---|
| New three-input sequences | 0.82 | 0.81 |
| Four-input sequences | 0.85 | 0.76 |

The single best strategy by the found-on score learned 0.65 on three-input sequences, below the hand-written 0.82. Search did better on size: 0.22 hidden neurons above the smallest known network against 1.10 for the hand-written rule, with about the same share of the example budget (0.243 against 0.228). Carry-over appeared on three-input sequences and did not carry to four inputs.

**So what.** Search ties; it does not beat. The weak point is carry-over at four inputs. The next step was to rank by tasks learned first, as in [finding E3](#e3).

**Records.** `s100-search-with-carry-over`; the handoff `swarm/agents/search/handoff-round2.md` has the verdict caveat.

<a id="f3"></a>
### Finding F3. A search finds whatever the score rewards, and a ranking made from one run is mostly luck.

| | |
|---|---|
| **When** | 12 December 2026, about 11:43 UTC (experiment s200); the first signs at 02:37 UTC and 04:44 UTC; rounds one to three |
| **Outcome** | A fact about method |
| **How sure** | Solid, because the same weakness showed up in three searches |

**Where the research stood.** The searches in [finding F1](#f1) and [finding F2](#f2) gave winners that behaved oddly. We needed to know why before trusting any ranking.

**Hypothesis.** This was a measurement, not a test of a hypothesis. We measured how much a ranking depended on what the score rewarded and on the number of runs it was based on.

**Experiment.** Three searches were compared. One scored without carry-over in the score; one scored on a single sum of mastery, examples, size and saving; and one ranked on learned tasks first and compute second, in steps. In each, the best strategies were re-scored on fresh random starts, and the agreement between the first ranking and the second was measured.

**Result.**
- Scored without carry-over in the score, every winner let the new neuron feed only the task being learned, and so kept tasks apart (experiment s000).
- Scored on a single sum, the top strategy gave up learned tasks for smallness: 0.65 learned against 0.82 for the hand-written rule (experiment s100).
- Agreement between a ranking made from one run and a ranking made from four runs was 0.15 (rank correlation, where 1 is identical). After the ranking was changed to learned tasks first and compute second, and re-scored on more starts, it was 0.72 (experiment s200).

**So what.** Score the thing you want, rank on more than one run, and never add the quantities into one number. [Finding E3](#e3) used the constrained ranking.

**Records.** `s000-search-over-strategies`, `s100-search-with-carry-over`, `s200-search-work-reuse-strength-rules-local`; `swarm/agents/search/handoff.md`, `handoff-round2.md`, `handoff-round3.md`.

<a id="r8"></a>
### Finding R8. A search over the learner's rules found rules that learn a set of tasks in 0.40 to 0.52 times the exposures of the best hand-written rules and keep more of what was learned, at 1.24 times the compute and about twice the neurons; the found rules replaced "go back only to what slipped" with regular showings again.

| | |
|---|---|
| **When** | 16 December 2026, about 03:50 UTC; round thirteen |
| **Outcome** | Supports the owner's direction that rules should be found by search; changes one of the three core ideas |
| **How sure** | Good on the main comparison: the search used 50 random starts, the test used 20 it never saw, and the coordinator's 10 others agreed. Fair on why the found rules win: the one-change-at-a-time study was not registered. Nothing here measures held-back accuracy, so it does not say whether the learning is deep. |

**Where the research stood.** The project owner asked on 16 December 2026 for rules found by search and not only written by hand: "I want this to be an evolved rule... heat seek on what we empirically see works. We need to balance following a gradient vs. coming up with refutable hypotheses." The owner also said the three core ideas may be replaced if a search finds better rules. The best hand-written learner so far was the self-paced learner of [finding P2](#p2) with the improvements of [finding Q2](#q2): show learned tasks again at intervals that double, test every 12 steps, and add as many neurons as there are unfinished tasks. An early search over teaching strategies had found whatever its score rewarded ([finding F3](#f3)), so the score has to be chosen with care.

**Hypothesis.** We expected a search to find rules that beat the hand-written rules on a score that counts compute, exposures and durability together, on random starts the search never saw.

**Experiment.** The agent `searchrules` wrote the learner's rules as 20 parts that can each be swapped: how the next task is chosen, when to test, what to show again and how often, when and how much to grow, when to give up, the size of the training step. The hand-written learner is one point in that space. The score, fixed before the search, was lower for less compute and fewer exposures, with large penalties for questions and tasks no longer right after a second set of tasks was taught, and for any task not learned. (An **exposure** is one showing of one question.) An evolutionary search, which changes a rule a little and keeps the best, ran on 50 random starts. The best rules were then tested against the hand-written rule on 20 random starts the search had never seen, on the task ladder of 16 tasks and on 24 tasks of the task bank. A second search added a charge for neurons. One refutable hypothesis was then stated and tested on new random starts.

**Result.**

| Measure, on random starts the search never saw | Task ladder: found rule | Task ladder: hand-written rule | 24 bank tasks: found rule | 24 bank tasks: hand-written rule |
|---|---|---|---|---|
| Exposures, in thousands (fewer is good) | 99 (good: 0.40 times) | 245 | 139 (good: 0.52 times) | 268 |
| Share of first-phase questions still right after a second set of tasks (higher is good) | 0.96 | 0.90 | 0.86 | 0.78 |
| Hidden neurons at the end (fewer is good) | 165 (bad) | 61 | 167 (bad) | 92 |

The found rule beat the hand-written rule's score on 20 of 20 random starts on both sets, and learned every task on every run. It used 1.24 times the compute.

- **What the three best found rules share.** A random choice of the next task 40% of the time (the hand-written rule: 10%). Every learned task shown again every 25 steps. Neurons added in number twice the unfinished tasks. Only 10 steps without progress before adding neurons (hand-written: 30). A training step two and a half times larger.
- **What happened to the three core ideas.** Choosing the next task by progress survived, diluted by the larger random share. Adding neurons when stuck survived, but sooner and in larger lots. Going back only to a task that slipped was replaced by showing every learned task again at regular intervals.
- **With a charge for neurons** the gain shrank: 0.83 to 0.92 times the hand-written rule's exposures, with under half the neurons of the first found rule.
- **The refutable hypothesis was refuted.** The agent predicted that the gain came mainly from spare room. Capping the found rule at about 90 neurons kept most of the gain, and on the task ladder it scored better than uncapped.
- **The search cost** about 54 minutes on one core.

The coordinator's check on ten other random starts: exposures 0.43 times the hand-written rule on the task ladder and 0.59 times on the bank tasks; a better score on 9 of 10 and 10 of 10 random starts; compute 1.31 and 1.25 times; 162 neurons against 60. That agrees.

Not measured: held-back accuracy, and the ratios against separate networks. The curvature method of [finding Q5](#q5) was not in the space searched. A first launch of the search ran for about a minute before its experiment was registered; the agent stopped it and deleted its state.

**So what.** Search works as the owner hoped: a simple evolutionary search over the learner's own rules more than halved the exposures and kept more of what was learned, on tasks and random starts it never saw. Two things should be taken from it now. First, the default for practice changes: regular showings again of everything learned, which [finding Q2](#q2) had pointed to, beat waiting for a slip. Second, what a search finds depends on what its score charges for: with neurons free it spent them, and with neurons charged most of the gain went. The owner's order of priorities (learning first, memory second) should be written into the score. The next search should include the curvature method, should score held-back accuracy so that it seeks deep learning and not fast fitting, and should run inside the one program that meets the rule of no outside hands ([finding Q3](#q3)).

**Records.** `sr001` (supported), `sr002`, `sr003`, `sr004` (each refuted on one part of its prediction); code in `growing_networks/work/searchrules/` (`sr.py` holds the rule space and the score; `found.json` the found rules); handoff `swarm/agents/searchrules/handoff.md`.

<a id="part-7"></a>
## Part 7. Senses: seeing and hearing

This part asks whether a network can take in pictures and sounds and use what it already knows about numbers and games, instead of learning everything again from nothing. The work has gone three ways: reading a Connect Four board from a picture, joining a seeing or hearing skill to a skill that already works on symbols with no new labelled examples, and testing whether learning easy seeing or hearing tasks first makes harder ones cheaper (a test of conviction 2). Today the first two work and the third has failed for seeing three times and succeeded once, for hearing ([finding M3](#m3)). Another result from this part is that the form of the answer decides what can be answered when something was never shown ([finding L3](#l3)). Read [finding J9](#j9) and [finding M3](#m3) first, then [finding M5](#m5).

<a id="i1"></a>
### Finding I1. The Connect Four policy plays as well from a picture of the board as from symbols.

| | |
|---|---|
| **When** | 12 December 2026, about 21:45 UTC; round four |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair. There were three runs, and the coordinator did not repeat it. |

**Where the research stood.** The project wants senses that join what the network already knows. The Connect Four champion (the strongest policy: a network that picks a move from the board with no search, scoring 0.705, the share of points won in 168 games against perfect-play programs) reads a board of symbols. The question was whether a picture can be turned into that board so the champion can play without change.

**Hypothesis.** A small reader network, trained to turn a picture of the board into the symbolic board, would let the unchanged champion play as well as from symbols. A reader that names symbols joins to a skill that already exists, which is the idea behind conviction 2 applied to a new input.

**Experiment.** Positions were drawn as pictures with 6 pixels per cell, the board shifted by up to 2 pixels in each direction, and noise of up to 0.1. A reader with 7,891 weights was trained to say what is in each of the 42 cells. Training used 3 to 1,000 pictures, three runs per size. The champion then played from what the reader saw, in the 168-game test. The reader was judged on 2,000 positions it never saw, using the share of whole boards (all 42 cells) read correctly.

**Result.**

| Training pictures | Whole boards right | Champion's score behind the reader |
|---|---|---|
| 30 | 98% | 0.665 |
| 300 | 100% | 0.705 |

From symbols, the champion scores 0.705. One misread cell can change the move, so the score falls faster than the accuracy of the reader falls.

**So what.** A seeing front end can be small and cheap, about 300 pictures, and the old skill stays unchanged. The next finding, [finding I2](#i2), shows where this reader breaks.

**Records.** `exp-070-picture-frontend` (first reader, refuted), `exp-071-picture-frontend-v2`; code `.worktrees/perception/experiments/exp_071_picture_frontend_v2.py`.

<a id="i2"></a>
### Finding I2. The reader breaks when the board moves by half a cell, and learning to play straight from pictures is far worse.

| | |
|---|---|
| **When** | 12 December 2026, about 22:45 UTC for the reading tests; 23:07 UTC for the direct route; round four |
| **Outcome** | Supports the hypothesis (the weaknesses that were expected were found) |
| **How sure** | Fair for the failures of the reader (three runs each, 500 positions per condition). Thin for the direct route (one run per size). |

**Where the research stood.** [Finding I1](#i1) had a reader that worked on the views it was trained on. The next questions were where it breaks, and whether a network could skip the reader and learn to play directly from pictures.

**Hypothesis.** The reader would fail on views outside what it was trained on, and learning to play straight from pictures would need far more pictures than the two-step route of [finding I1](#i1).

**Experiment.** For the first part, the reader was tested on views it was not trained on: a different cell size, a shift of the board, noise, brightness, contrast (three runs, 500 held-back positions per condition, the held-back positions being used only for testing). A second reader trained on a wider spread of views was also tested. For the second part, a new body of 84,000 weights was attached to the champion's two output layers, which were left unchanged. The body was trained to copy the champion's move scores and position value from pictures, with no board labels, using 300, 1,000, 3,000 and 10,000 pictures, one run each.

**Result.** The reader failed when the board was shifted by 3 pixels or more (half a cell), when cells were 4 pixels, and with strong changes of brightness, contrast or noise (`exp-072`). Some of the whole-board accuracies were:

| Test view | Whole boards right (reader trained on one view) |
|---|---|
| Trained view | 99.9% |
| Shift of 3 pixels | 48.5% |
| Cells of 4 pixels | 18.7% |
| Noise of 0.3 | 2.3% |
| Brightness changed by 0.3 | 0.2% or 0.0% |
| Contrast 0.5 | 0.1% |

The direct route, scored on the 168-game test with no search, was:

| Training pictures | Champion's column picked | Score |
|---|---|---|
| 300 | 28.7% | 0.018 |
| 1,000 | 33.0% | 0.036 |
| 3,000 | 38.7% | 0.042 |
| 10,000 | 56.3% | 0.202 |

At 300 pictures the two-step route scored 0.705 against 0.018.

**So what.** The two-step route (read the board, then let the champion play) is far cheaper than learning the whole thing from pictures. The reader's weakest point is the board's position, which led to the reader that first finds the board ([finding J9](#j9)). The reason the direct route is so much worse was not tested.

**Records.** `exp-072-picture-views`, `exp-073-picture-direct` (its prediction text said about 60,000 weights; the body has 84,000; the verdict was inconclusive for that reason); code `.worktrees/perception/experiments/exp_072_views.py`, `exp_073_direct.py`.

<a id="i3"></a>
### Finding I3. Teaching edges and discs first did not make the board cheaper to read, but the first test was weak.

| | |
|---|---|
| **When** | 12 December 2026, about 22:45 UTC; round four |
| **Outcome** | Not yet (conviction 2, for seeing) |
| **How sure** | Thin. The two small tasks were learned only to 93% and 96%, below the bar of 99% that was set, so the idea has not had a fair test. |

**Where the research stood.** Conviction 2 says easier related tasks first should make a harder task cheaper. For seeing, the project owner proposed a ladder of simple seeing tasks. This was the first rung test, after [finding I1](#i1).

**Hypothesis.** A reader whose convolution layers had first learned to find a light-dark boundary and to tell a disc from an empty hole would need fewer board pictures to read the board.

**Experiment.** Two small tasks were taught first on patches of 10 by 10 pixels: is there a light-dark boundary, and does the patch hold a light disc or only an empty hole. The same layers were then trained to read boards, and compared with the same layers started from random weights. The comparison used 3 and 10 board pictures, six runs each, and 1,000 held-back positions. Pre-training stopped at 500 steps.

**Result.**

| Board pictures | Whole boards right, rungs first | Whole boards right, from nothing |
|---|---|---|
| 10 | 77.2% | 83.6% |
| 3 | 32.6% | 44.9% |

**So what.** Teaching the two tasks first did not help, but they were themselves learned only to 93% (edge) and 96% (disc), so this is a negative result for a weak version of the idea. Round five repeated it with the tasks learned to the bar ([finding J9](#j9)).

**Records.** `exp-074-seeing-rungs`; code `.worktrees/perception/experiments/exp_074_seeing_rungs.py`.

<a id="j9"></a>
### Finding J9. A reader that first finds the board reads it anywhere; a seeing skill was joined to a symbol skill with no new labels; a curriculum of easy patch tasks again did not help.

| | |
|---|---|
| **When** | 13 December 2026, about 01:20 UTC; round five |
| **Outcome** | Mixed |
| **How sure** | Fair. The reader's result has three runs and the coordinator's repeat agreed; the champion's scores are one run each; the curriculum result has six runs per arm and agrees with round four. |

**Where the research stood.** [Finding I2](#i2) found that the reader broke when the board moved by half a cell, and [finding I3](#i3) left the seeing curriculum without a fair test. Round five fixed the reader and ran the curriculum properly.

**Hypothesis.** A reader whose first step finds the board in the picture will not be broken by shifts. Teaching four easy patch tasks to a high standard first will make board reading cheaper (conviction 2 for seeing). The second rests on [finding I3](#i3), which left the question open.

**Experiment.** The agent `perception` gave the reader a first step, a locator, that finds the corner of the grid and the size of a cell from the whole picture of 76 by 88 pixels. The board is then cut out and read cell by cell. A second look re-measures the corner and cell size. Two other tasks were run: a movement task (which column was just played, from two pictures) and a digit task (digits drawn by code, with a reader placed in front of a part that knows "less" and "equal" on symbols). In the curriculum test, four patch tasks (edge, edge direction, disc or hole, bright or dim) were each taught until 99% right on held-back patches. The body then learned to read boards from 10 pictures, six runs per arm, with weights left open, with and without lessons (practice on the old patch tasks), and with the taught layers locked.

**Result.**

| Test | Result |
|---|---|
| Whole boards right, 500 held-back positions, 100 training pictures | 98.7% (three runs) |
| The same with the board anywhere in the picture, 1,000 pictures | 96.5% |
| The unchanged champion playing through the reader | 0.685, against 0.705 from symbols (one run) |
| The champion with the board anywhere | 0.49: a 5% misread rate compounds over about 15 reads in a game |
| Where it breaks | smaller cells (42% of boards at 5 pixels), noise (14%), brightness changes (45 to 64%), low contrast (70%) |
| A second, closer look at the board | lifts 5-pixel cells from 42% to 96%; does not help noise or lighting |
| Digits drawn by code, 1,000 pictures | 98.5% named correctly |
| A digit reader placed in front of a part that knows "equal" and "less" on symbols, with no labelled pairs | 98.4% of pictured pairs right |
| The same task learned from labelled pairs alone | 69% to 80%, about what always answering "no" scores |
| Which column was just played, from two pictures | 100% after 10 training pairs |

Whole boards read from 10 board pictures, six runs per arm:

| Starting point | Whole boards right |
|---|---|
| From random weights | 52.1% |
| Four patch tasks first, weights open, lessons on | 35.2% |
| Four patch tasks first, weights open, no lessons | 45.7% |
| Four patch tasks first, those layers locked | 4.4% |

The four patch tasks each reached 99% in 50 to 100 steps. The coordinator's rerun from a random start the agent did not use, on 300 pictures, gave 98.6% of boards on the trained view and 95.8% with the board anywhere.

**So what.**
- **Joining works.** A seeing skill placed in front of a symbol skill gave the pair's answer with no labels for the pair. This is the cleanest case so far of an earlier skill making a new one nearly free, and it came from a shared channel (both sides speak the same symbols), not from shared hidden neurons.
- **The easy curriculum does not carry.** This is the second negative for seeing, after [finding I3](#i3). The patch tasks may simply be too easy to hold anything the board needs.
- **Noise and lighting are the open weakness.** They were never trained on, and [finding K6](#k6) returns to them.

**Records.** `exp-075-find-the-board`, `exp-076-seeing-curriculum`, `exp-077-movement`, `exp-078-digits`, `exp-079-refine-the-board`; code `.worktrees/perception/experiments/exp_075*.py` to `exp_079*.py`; tables `swarm/agents/perception/out/tables_round5.md`.

<a id="k6"></a>
### Finding K6. Counting from pictures joins the number tasks with no new labels, a meaning is partly shared across channels, and easier seeing tasks first did not help, for the third time.

| | |
|---|---|
| **When** | 13 December 2026, about 15:20 UTC (the work was done before and after the machine restart, 02:16 to 03:27 and 14:24 to 15:25 UTC); round six |
| **Outcome** | Mixed |
| **How sure** | Fair for the counting curve and the join (two to four runs and the coordinator's repeat). Thin for the shared meaning (two runs, one network shape). Thin for "rungs do not help": the shuffled control itself swung from 59.5% to 72.3%. |

**Where the research stood.** [Finding J9](#j9) joined a digit reader to a symbol skill. The project owner described a seeing ladder ending in counting, and asked whether a meaning (for example "three") is held in the same neurons when it arrives through different senses.

**Hypothesis.** A reader that counts lines can be placed in front of the part of the network that already knows "less", "equal" and "add" on numbers, and give their answers with no labelled pairs. Easier seeing tasks first should make counting cheaper. The first rests on [finding J9](#j9) and the second on conviction 2, after the two negatives of [finding I3](#i3) and [finding J9](#j9).

**Experiment.** The agent `perception` built pictures of 1 to 7 lines, with the count as the answer. The reader was then placed in front of the part that knows number tasks. One network named a number given as a number, as lines, as dots or as a pictured digit, and the agent measured whether the hidden activity for one number in one channel picks out the same number in another channel. The lower rungs (light or dark, contrast, edge direction, shape, colour) were taught first, then counting from 300 pictures, with a shuffled-answer control. A board reader was trained on varied noise and lighting.

**Result.**

| Test | Result |
|---|---|
| Exact count of lines on held-back pictures, from 100, 300, 1,000 and 3,000 training pictures | 44%, 63%, 82%, 92% (four runs). Guessing the commonest count scores 15%. |
| The same, coordinator's rerun on a random start the agents did not use | 49%, 66%, 84%, 93% |
| "Which picture has more lines", with no labelled pairs | 93.5% of 2,000 held-back pairs (always answering "no" scores about 70%) |
| The same learned from labelled pairs alone | 76.8% with 100 pairs, 90.4% with 1,000 |
| "Equal", and the exact sum, with no labelled pairs | 88.6%, 81.3% |
| A count never shown in training (6 held back) | 2.6% exact; 99.8% within one |
| A reader trained on lines, tested on dots | 66.5% (coordinator's rerun: 68%) |
| One network naming a number given as a number, lines, dots or a pictured digit: share of numbers whose hidden activity in one channel is closest to the same number in another | 49% (chance is 14%; four separate networks score 11%) |
| Lower rungs first, then counting from 300 pictures | 63.3%, against 63.6% from nothing and 65.9% after rungs with shuffled answers |
| Board reader at heavy noise, after training on varied noise and lighting | 47% of boards, up from 13.5%. Brightness changes 83 to 90%, up from 45 to 64%. |

**So what.**
- **Joining through a shared channel works again.** A new seeing skill gave "more or fewer" for free once it spoke the number code, as the digit reader did in [finding J9](#j9). Labelled pairs needed about 1,000 examples to catch up.
- **A meaning is shared in part.** The number 3 as a number, as three lines and as three dots set partly the same hidden neurons going: well above chance, well short of the same. This is the first measurement of the project owner's wish that the network experience the meaning as well as name it.
- **The answer code blocks counts never seen.** With one output per count, an unseen count cannot be given, though the reader lands within one of it. [Finding L3](#l3) tested a code that carries order.
- **Easier tasks first did not help.** This is the third negative for seeing (rounds four, five and six). Part of this test was flawed: later rungs overwrote earlier ones.

**Records.** `exp-090-broad-training-view`, `exp-091-count-pictures`, `exp-092-count-join`, `exp-093-one-meaning-channels`, `exp-094-rungs`, `exp-095-rungs-longer`; code `.worktrees/perception/experiments/exp_090*.py` to `exp_095*.py`; tables `swarm/agents/perception/out6/tables-final.md`.

<a id="l3"></a>
### Finding L3. A count never shown can be given once the answer is a single number, and a shape-and-colour pair never shown can be named once the shape reader cannot see colour.

| | |
|---|---|
| **When** | 13 December 2026, about 17:27 UTC; round seven |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid for the counting result and for the shape-and-colour failure and fix on these made-up pictures (four runs each, and the coordinator's repeat). Fair for the two-object ordering. |

**Where the research stood.** [Finding K6](#k6) found that with one output per count, a count that was never shown could not be given, and that a code which carries order might fix it. The project owner also wanted the system to recognise an object as a combination of known parts, such as a shape and a colour.

**Hypothesis.** An answer given as one number lets the network say a count it was never shown. A shape output and a colour output on one body will each name their part, so a shape-and-colour pair never shown together can be named. The first rests on [finding K6](#k6).

**Experiment.** The agent `perception` ran two tests, four runs each. For counting, the answer of seven yes-or-no outputs (one per count) was replaced by one number, and some counts were held back from training (6; 4; 6 and 7). For objects, pictures of one object, with one of four shapes and one of four colours, were made, and some pairs were held back (for example a red triangle is never shown). The network had a shape output and a colour output on one body. A further arm gave the shape output the picture with colour removed. A third test showed two objects and asked "what colour is the triangle?", comparing a plain network, product neurons (neurons that multiply two sums) and a softmax group (neurons whose outputs add to one, acting as shares of attention).

**Result.**

| Counting, with one count held back | Seven outputs | One number |
|---|---|---|
| Count 6 held back: exact | 2.2% | 75.7% |
| Count 4 held back | 3.5% | 86.3% |
| Counts 6 and 7 held back | 0.0% | 63.8% |

| Shape and colour, on pairs never shown together | Both right |
|---|---|
| One output per pair | 0.0% |
| A shape output and a colour output on one body | 8.1% (colour 98.9%, shape 9.0%) |
| The same, with the shape output given the picture with colour removed | 87.3% with 4 pairs held back; 88.1% with 8 |
| Coordinator's rerun of the last two rows from another random start | 2.5% and 88.9%; 0.3% and 84.9% |

| "What colour is the triangle?", two objects in the picture | 2,000 pictures | 6,000 pictures |
|---|---|---|
| Plain network | 68.0% | 95.3% |
| Product neurons | 78.5% | 98.1% |
| Softmax group | 97.8% | 99.9% |

- **Counting from 300 pictures** rose from 66.6% to 81.4% by also showing each picture flipped and turned. A body first taught "is there a line in this patch" reached 68.9%, against 61.8% for its shuffled control and 66.6% from nothing, so its gain is inside the spread between runs.
- **The ordered answer cost shared meaning.** The share of numbers whose hidden activity matches across channels fell from 47.9% to 36.3%.
- **The fix has a cost.** Accuracy on trained pairs fell from 99.8% to 91%.
- With two objects that are both never-shown pairs, every network answered below chance: it gives the colour that shape usually had.

**So what.**
- **The form of the answer decides what can be answered.** One output per count has no way to say an unseen count. One number does.
- **A network takes any shortcut the data offers.** The shape output used colour as a hint, because each colour came with only some shapes. Recognising an object as a combination of known parts worked only when each part's reader was kept from seeing the other part. That separation was designed, not found by the network. [Finding M5](#m5) tested whether the network can find it.
- **Selection again wants a softmax group**: it needed a third of the pictures, as on the pointer task ([finding K5](#k5)).

**Records.** `exp-096-ordered-answer`, `exp-097-shape-colour-compose`, `exp-098-two-objects`, `exp-099-fewer-pictures`, `exp-100-shared-meaning-ordered`, `exp-101-colour-blind-shape`; code `.worktrees/perception/experiments/exp_096_ordered_answer.py` to `exp_101_colour_blind_shape.py`; tables `swarm/agents/perception/out7/tables-final.md`.

<a id="m3"></a>
### Finding M3. A first ladder of hearing tasks is learned from sound made by code, counting beeps and judging speed join the number tasks with no labelled pairs, and for the first time easier tasks first made a harder task quicker to learn.

| | |
|---|---|
| **When** | 13 December 2026, about 19:27 UTC; round eight |
| **Outcome** | Supports the hypothesis (conviction 2, for hearing, in a small form) |
| **How sure** | Solid for the rungs and counting (four runs, large margins). Fair for the ladder result (six runs, a three-run recheck and the coordinator's four). The sounds are pure tones with gaps between classes by design. |

**Where the research stood.** Seeing had joined the number tasks ([finding K6](#k6)), but three rounds of tests found no gain from easier seeing tasks first ([finding I3](#i3), [finding J9](#j9), [finding K6](#k6)). The project owner wanted a second sense, to see whether the pattern is general.

**Hypothesis.** Hearing will behave like seeing: a new reader that speaks the number code will get the number skills for free. Easier hearing tasks first may or may not help counting. The first rests on [finding K6](#k6).

**Experiment.** The agent `hearing` made clips of one second of pure tones by code, with varied loudness, pitch, timing and a little noise. The network is given 48 time frames by 24 frequency bands of the clip's content, not the raw samples. Five first tasks were built (high or low, rising or falling, sound or silence, loud or soft, one tone or two), then counting 1 to 7 beeps, then speed, then joined to the number tasks and to the line pictures of [finding K6](#k6). The counting body adds up local sound events over time, which the agent chose, so counting is partly built in. In the ladder test, counting was taught from 150 clips after the five tasks, from nothing, and after the five tasks with shuffled answers. Four runs each, eight registered experiments.

**Result.**

| Task | Training clips needed for 99% on held-back clips |
|---|---|
| High or low | 50 |
| Rising or falling | 100 |
| Sound or silence; loud or soft; one tone or two | 400 each |

| Test | Result |
|---|---|
| Exact count of 1 to 7 beeps, from 100 and 300 clips | 90.9%, 99.4% |
| A count of 6 never shown in training, answer as one number | 99.9% exact (2.0% with one output per count) |
| "Which clip is faster", a speed reader in front of a part that knows "less" on numbers, no labelled pairs | 97.9% |
| The same learned from 200 labelled pairs; from 2,000 | 83.9%; 97.3% |
| A count as a number, as beeps and as lines: share of counts whose hidden activity in one channel is closest to the same count in another | 36% to 39%, against 30% to 31% for three separate networks; inside the spread between runs |
| The same tune moved up in pitch, never taught as "the same" | called the same 0.2% of the time |
| Steps for counting to reach 85%, from 150 clips: after the five tasks; from nothing; after the five tasks with shuffled answers | 200; 550; 500 |
| The same, coordinator's four other random starts | 200; 300 to 500; 500 to 700 |

**So what.**
- **A second sense joins the same number code.** Speed and count from sound fed the "less" task with no labelled pairs, as counting lines did for seeing ([finding K6](#k6)). A new reader that speaks an existing code gets that code's skills for free, in both senses.
- **Easier tasks first helped, for the first time.** After the five tasks, counting needed 200 steps against 300 to 550 from nothing, and the shuffled control shows it is not just a warm start. The honest total is still a loss here: teaching the five tasks took 800 steps to save about 350. It would pay only if the tasks are used by several later tasks.
- **A shared meaning across senses is weak.** It is above separate networks by six points, which is inside the run-to-run spread. The measure also flatters any ordered code.
- **Hearing a moved tune as the same tune did not arise.** It had to be taught, or designed in.

**Records.** `h001-hearing-rungs`, `h002-count-beeps`, `h003-fast-slow`, `h004-join-number-beeps-lines`, `h005-tunes`, `h006-ladder-helps-counting`, `h007-join-stricter`, `h008-count-few-clips`; code `growing_networks/work/hearing/h001_rungs.py` to `h008_count_few_clips.py`.

<a id="m5"></a>
### Finding M5. A hard gate lets a network discover for itself which inputs its shape output should ignore, and it then names shape-and-colour pairs never shown; binding two unseen pairs in one picture works once both the locator and the colour reader are kept apart.

| | |
|---|---|
| **When** | 13 December 2026, about 19:36 UTC; round eight |
| **Outcome** | Supports the hypothesis, partly found and partly designed |
| **How sure** | Fair. The hard gate's success varies with its cost setting (40% to 84% at the lower cost), and nobody knows whether a gate would find colour where colour does not arrive on its own input planes. |

**Where the research stood.** [Finding L3](#l3) found that a shape output named never-shown pairs only after a person removed colour from its picture. The question was whether the network can do that separation for itself.

**Hypothesis.** A pressure on the network, such as a cost on open gates, can make the shape output stop reading colour, with no person doing it. A gate is a switch on a neuron, and a hard gate is exactly 0 or 1. This rests on [finding L3](#l3) and on the hard gate's earlier successes ([finding D5](#d5), [finding L5](#l5)).

**Experiment.** The agent `binding` used pictures of one object, four shapes and four colours, with the four diagonal pairs never shown, 2,000 training pictures, and four runs per arm. The input was split into a brightness plane and two colour planes, which is a designed choice. The arms were: both outputs read the whole picture; colour removed from the shape output's picture (designed); a hard gate on each input plane of the shape output with a cost on open gates; the shape output's training pictures recoloured at random; a soft gate; a squeezed shape path; and a penalty for hidden activity that predicts colour. Further tests used two objects, a third property (size), and the number of pairs that must be shown.

**Result.** Never-shown pairs with shape and colour both right, 12 of 16 pairs shown:

| Method | Both right | Designed or found |
|---|---|---|
| Both outputs read the whole picture | 0.2% | |
| Colour removed from the shape output's picture | 88.5% | designed |
| A hard gate on each input plane of the shape output, with a cost on open gates | 82.8% (76 to 87) | which planes to close was found |
| The shape output's training pictures recoloured at random | 74.1% | designed |
| A soft gate; a squeezed shape path; a penalty for hidden activity that predicts colour | 1.0%; 2.5%; 9.2% | |

The coordinator's rerun of the hard gate from another random start: 83.3% and 86.7% at two gate costs, against 0.1% for the plain network.

- **Only gates that close fully work.** A soft gate that fell to 0.02 was scaled back up by the next layer. A hard gate closed both colour planes on 3 of 4 runs.
- **Squeezing did not find this separation.** This is a limit on [finding M2](#m2): a small network still took the colour shortcut.
- **The designed separation needs few pairs**: 80% with 6 of 36 pairs shown. Random recolouring needs most pairs shown.
- **Two objects, both never-shown pairs**, "what colour is the triangle?": 4.6% for the plain network; 62.3% when only the locator cannot see colour; 96.2% to 99.5% when in addition the colour is read from the pixels and not through the shared body.
- **A third property, size**: 85% to 92% of never-shown triples right, against 0.0% for one output per combination, with 10 answer neurons against 32.

**So what.** The hard gate is the one building block so far that found a useful structure by itself: given a cost on open gates, the shape output stopped reading colour, and combinations never shown could then be named. It is the same block that made silence free ([finding L5](#l5)) and that let one output serve opposite tasks ([finding D5](#d5)). What a person still chose was how the input is divided into planes; the gate chose among them. Recognising an object as a combination of known properties works, and its cost grows with the number of properties, not the number of combinations.

**Records.** `exp-110-find-separation` to `exp-118-two-objects-pixel-colour`; code `.worktrees/perception/perception/binding.py` and `experiments/exp_110*.py` to `exp_118*.py`; tables `swarm/agents/binding/tables.md`.

---

<a id="part-8"></a>
## Part 8. Toward language

This part asks whether the same small networks can learn something like a language: sequences of symbols, where the network gives the next symbol and symbols have meanings that can be reused. The language used here is arithmetic on the digits 0 to 7, with sentences such as `3 + 4 = 7`. The work has shown that symbols can reuse the neurons built from numbers ([finding K2](#k2)). It has also shown that one network can learn five kinds of sentence ([finding L1](#l1)), and that it can read one symbol at a time at little extra cost if it keeps the last few symbols in view ([finding M1](#m1)). Two things have not worked yet. One network learning five kinds of sentence cost five to ten times as much compute as five separate networks, and attention did not let the network answer longer sums it had never been shown ([finding N1](#n1)). Read [finding K2](#k2) first, then [finding M1](#m1).

<a id="k2"></a>
### Finding K2. Shown as symbols, the number tasks reuse the neurons built from numbers, and the symbols' vectors take on the order of the numbers, but only where the task needs order.

| | |
|---|---|
| **When** | 13 December 2026, about 02:55 UTC; round six |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid for the ordering of the vectors (two agents' sets of random starts and the coordinator's). Fair for the reuse of neurons. Thin for the held-back sums: the figure moved between 0.47 and 0.62 across sets of random starts, and it does not beat the simple rule "a + b is the same as b + a" (0.59 to 0.64). Every network here is tiny. |

**Where the research stood.** Conviction 2 asks whether skills learned in one form carry to another. [Finding J9](#j9) and [finding K6](#k6) had joined a seeing skill to a number skill through a shared code. This was the first test of the road to language: symbols instead of numbers.

**Hypothesis.** When a task the network knows from numbers is shown as symbols, the network will reuse the same hidden neurons, and each symbol's learned vector (a short list of numbers, called an embedding in language models) will take on the order of the numbers where the task needs order. This rests on [finding J9](#j9) and on the design hypothesis on the page From skills to language: keep one learned space and do not build a second one by hand.

**Experiment.** The agent `streams` took tasks on the digits 0 to 7 (add, less, equal, one more) and showed them not as numbers but as symbols: one input neuron per symbol at each position. Each digit symbol was given a short learned vector of three numbers, shared across positions. Ten runs from different random starts were made at each of six steps, from learning the tasks as symbols from nothing to a real stream of symbols. The order of the vectors was measured by the rank correlation (a number between -1 and 1 that is high when pairs of digits far apart in value are also far apart in the vectors).

**Result.**

| Question | Result |
|---|---|
| Do the digit vectors line up in order of value? | "less" 0.97; "add" 0.81; "one more" 0.12; "equal" -0.05 |
| The same on the coordinator's random starts | "less" 0.98; "add" 0.79; "one more" 0.06; "equal" 0.08 |
| New hidden neurons needed for the four tasks as symbols, after learning them as numbers | 0, against 5.5 from nothing |
| Training steps for the same | 755, against 1,085 from nothing and 1,290 after a warm start on shuffled answers |
| Does the number 3 set the same hidden neurons going as the symbol 3? | Yes: similarity 0.64, against -0.09 with other digits. A network taught both at once from nothing matches as well, so this comes from sharing one answer layer. |
| Sums never trained on, numbers as input | 0.91 right |
| Sums never trained on, symbols as input | 0.08 to 0.15, which is chance |
| Sums never trained on, symbols fitted onto a network already taught numbers | 0.47 (coordinator's random starts: 0.54), against 0.07 for the shuffled control |
| A real stream, one symbol at a time, with delayed connections | learned on 10 of 10 runs, at 2.4 to 3 times the compute of fixed positions |

![The learned vectors of the digit symbols](images/digit_vectors.png)

**So what.**
- **A symbol's vector takes its meaning from the task.** Where the task needs order (less, add), the vectors for 0 to 7 line up in order. Where it needs only sameness (equal), they do not. Nobody designed that space.
- **Symbols alone do not generalise; symbols grounded in numbers do.** Trained from symbols only, the network cannot answer a sum it has not seen. Fitted onto a network that already knows numbers, it answers about half. Meaning learned through one channel carried into another.
- **A stream costs more than fixed positions**, as expected, and needed memory, so delayed connections (connections that carry a value from an earlier step) were justified there.

**Records.** `st001-symbols-from-nothing`, `st002-embedding-meaning`, `st003-reuse-across-channels`, `st004-one-meaning-two-channels`, `st006-held-back-sums`, `st005-symbol-stream`; code `growing_networks/work/streams/st001.py` to `st006.py`.

<a id="l1"></a>
### Finding L1. One network can learn a small language of arithmetic, but it does so by memorising and costs 5 to 10 times as much compute as separate networks, and only "add" before "subtract" carried anything over.

| | |
|---|---|
| **When** | 13 December 2026, about 16:50 UTC; round seven |
| **Outcome** | Not yet (conviction 1), with one case that supports conviction 2 |
| **How sure** | Solid for the cost and for "add" before "subtract" in the squeezed network. Thin that it carries to other sizes or pairs. All networks are tiny. |

**Where the research stood.** [Finding K1](#k1) had reached the one-network milestone on the four bracket tasks, where one network learned them for less compute than four separate networks. The project owner wanted to know whether the same holds for a small language, with sentences of several kinds sharing symbols.

**Hypothesis.** Several kinds of sentence that use the same symbols will share neurons, so one network will cost less than separate networks (conviction 1), and one kind will help another (conviction 2). This rests on [finding K1](#k1) and [finding K2](#k2).

**Experiment.** The agent `language` gave one network five kinds of sentence on the digits 0 to 7: `a < b`, `a + b`, `a - b`, `next a` and `max a b`, 235 sentences in all. The task is to give the last symbol. Every symbol has one learned vector of four numbers, shared by all sentence kinds. A third of each kind was held back from training. One network was compared with five separate networks, both with the cheapest sizes that learned reliably, and the kinds were also taught one after another. Thirteen registered experiments, ten or more runs each. Weight decay (shrinking the weights a little at each step) was tried in the squeezed network.

**Result.**

| Question | Result |
|---|---|
| Compute of one network against five separate networks, both tuned | 5.3 to 9.9 times |
| The same, with the kinds taught one after another | 14.9 to 32.5 times |
| Held-back sums right, 20 hidden neurons | 0.04. The commonest answer scores 0.05 |
| Held-back sums right, 4 hidden neurons with weight decay | 0.42, the best of six settings |
| The rule "a + b equals b + a" | 0.64 |
| "Subtract" held-back sentences right, after "add" was taught first | 0.38, against 0.08 from nothing and 0.07 after "add" with shuffled answers |
| The same on 30 further random starts; and the coordinator's 20 | 0.375 against 0.061 and 0.064; 0.337 against 0.058 and 0.037 |
| "Add" after "less" | no gain on 20 random starts (0.29 against 0.29 and 0.31) |
| Digit vectors ordered by value | rank correlation 0.66, above the shuffled cutoff on 10 of 10 runs |
| A new symbol `8` shown only in "less" and "next" sentences, then asked in sums | 0.14 to 0.20, against 0 to 0.08 for controls; weak |

**So what.**
- **A network with room memorises.** With 20 hidden neurons it gets every training sentence right in about 70 steps and answers nothing new. Only when squeezed to 4 hidden neurons, with weight decay, does it find a rule that carries to sentences it has not seen. This agrees with the old finding that small networks generalise and large ones memorise, and it is a reason to keep minimising work.
- **Sharing did not pay here.** Five sentence kinds on tiny numbers are too cheap alone and share too little for one network to win. The same pattern appeared on the random tasks of round five. What was in the way is that each kind uses the digits in different positions, so one kind does not leave the next kind's weights ready. [Finding M6](#m6) found that giving each new task fresh protected neurons keeps the cost near that of separate networks, and [finding N2](#n2) tried to choose between sharing and fresh neurons without being told.
- **One real case of carry-over between kinds**: "add" then "subtract", which are the same table read two ways. It held on three sets of random starts and the coordinator's. It appeared only in the squeezed network.
- **The digit vectors again took on order** without being told to, as in [finding K2](#k2).

**Records.** `lg001` to `lg012` and `lg001b` (`growing_networks/work/arith_language/lg001.py` and the others); `swarm/agents/language/round7/handoff.md`. The step of reading one symbol at a time was not done here; it is [finding M1](#m1).

<a id="m1"></a>
### Finding M1. One network learns the small language of arithmetic by reading one symbol at a time; a short window of recent symbols costs almost nothing extra, and memory kept in hidden neurons costs five to seven times more.

| | |
|---|---|
| **When** | 13 December 2026, about 18:55 UTC; round eight |
| **Outcome** | Supports the hypothesis |
| **How sure** | Solid for the costs and for which memories fail. Thin for the hidden memory's held-back advantage. The code is private, because the shared network's stream code was too slow at these sizes. Everything is tiny. |

**Where the research stood.** In [finding L1](#l1) every symbol of a sentence sat at its own fixed input, which a language model does not do. The project owner wanted the network to read one symbol at a time and predict the next one, as a language model works.

**Hypothesis.** Reading one symbol at a time cannot be done without remembering earlier symbols, so the network needs some memory. The cheapest memory should be to keep the last few input symbols, which is what a language model's context is, and memory kept inside hidden neurons (as in older recurrent networks) should cost far more. This rests on [finding L1](#l1) and on the project owner's caution about recurrence.

**Experiment.** The agent `stream` gave the network one symbol at a time and asked for the next. Delayed connections were allowed: a delayed connection carries a value from an earlier step. Three kinds of memory were compared on the 235 sentences of [finding L1](#l1): every symbol at a fixed input; a window with the inputs of the last 3 or 4 symbols; and hidden neurons reading all hidden neurons' last values, or each reading only its own last value. Ten runs each, from different random starts.

**Result.** "Learned" means the last symbol of every training sentence is right.

| Kind of memory | Hidden neurons | Learned | Compute against fixed positions |
|---|---|---|---|
| Every symbol at a fixed input (round seven) | 24 | 10 of 10 | 1 |
| The inputs of the last 4 symbols, no hidden memory | 24 | 10 of 10 | 1.14 |
| Every hidden neuron reads all hidden neurons' last values | 16 | 10 of 10 | 5.4 |
| Each hidden neuron reads only its own last value | 64 | 10 of 10 | 6.5 |
| The inputs of the last 3 symbols | 64 | 0 of 10 | |
| No memory | 64 | 0 of 10 | |

The coordinator's rerun from five other random starts: the 4-symbol window learned on 5 of 5 at 1.00 times fixed positions; the two hidden memories at 5.0 and 7.2 times; no memory and the 3-symbol window on 0 of 5.

- **Predicting every next symbol works.** The window networks reach the best possible loss at positions that cannot be known in advance, and get 0.999 to 1.000 of the positions that can be known.
- **Reading as a stream does not change what is answered on held-back questions.** With room: 0.03 of held-back sums. Squeezed to 4 hidden neurons: 0.28 for the window, 0.49 for hidden memory (weak: six of ten runs learned).
- **Longer sentences are not answered.** After two-term sums, a stream can be shown `a + b + c = d` with no new inputs, but it answered none, and learned them no faster.
- **A growth rule adds memory where it is needed.** Starting with no delayed connections, 81% of what it added when learning stalled were delays, and the first addition was a delay on 10 of 10 runs. But it built the costly hidden memory, not the cheap window, and cost about 84 times fixed positions.

**So what.** Next-symbol prediction is now one of the tasks this system can do, on a toy language. The cheap form of memory here is to keep recent inputs. Memory inside neurons cost far more for the same result, which bears out the project owner's caution about recurrence. Remembering does not by itself produce rules: the network still memorises when it has room, as in [finding L1](#l1). Longer sums not being answered led to [finding N1](#n1).

**Records.** `sm001-smallest-memory`, `sm002-predict-every-symbol`, `sm003-heldback-stream`, `sm004-longer-sentences`, `sm005-growth-finds-memory`, `sm006-squeezed-recurrent-finished`; code `growing_networks/work/stream/sm001*.py` to `sm006*.py`.

<a id="n1"></a>
### Finding N1. Attention over the recent symbols does not let the network answer longer sums it was never shown, but given a few examples of longer sums it picks them up about three times better than a network without attention.

| | |
|---|---|
| **When** | 13 December 2026, about 20:31 UTC; round nine |
| **Outcome** | Mixed |
| **How sure** | Solid that no longer sums are answered on held-back questions. Fair for the gain with a few examples (two sets of random starts and the coordinator's). Thin for anything about reuse. Everything is tiny: symbols are lists of four numbers and windows hold four to six symbols. |

**Where the research stood.** The project owner asked whether this road can lead to the attention used in language models. In [finding M1](#m1) a network trained on two-number sums such as `3 + 4 = 7` answered no three-number sums such as `3 + 4 + 2 = 9`.

**Hypothesis.** Attention would fix this. Attention here means: for each earlier symbol in the window the network computes a score, turns the scores into shares that add up to one (a softmax group), and takes in the earlier symbols in those shares. The same small scoring circuit is used for every position. This rests on [finding M1](#m1) and on the softmax group's earlier successes ([finding K5](#k5)).

**Experiment.** The agent `attend` built the attention step by hand (so it was designed, not found), checked its gradient, and compared it with the plain window network on the same sentences. Ten runs each, where a run is one training from one random start.

**Result.**

| Test | Plain window | With attention |
|---|---|---|
| Three-number sums answered right when none were ever shown, after training on two-number sums | 0.09 | 0.07 (always giving the commonest answer scores 0.094) |
| Three-number sums answered right when one in eight was shown, after first learning two-number sums | 0.14 | 0.37 |
| The same, coordinator's rerun from four other random starts | 0.13 | 0.41 |
| The same with attention but a separate scoring circuit for each position (coordinator's rerun) | | 0.19 |
| Two-number sums held back from training | 0.03 to 0.12 | 0.19 |
| Compute to learn the five kinds of sentence, against round seven's network with every symbol at a fixed input | 1.07 times | 3.0 times |

- **Where the attention goes.** When predicting the answer to a sum, each attention head puts about two thirds of its share on one position, and the two number positions together get about 0.69 of a head's share. So it does look at the numbers.
- **A growth rule did not choose attention.** Offered an ordinary neuron or an attention head when learning stalled, the rule picked a head 61% of the time, the same as a coin did, and ordinary neurons alone were cheaper.
- **Reusing one scoring circuit at every position.** The agent could not show it mattered. The coordinator's rerun suggests it does for longer sums: 0.41 with one shared circuit against 0.19 with separate ones.

**So what.** Attention as built here is a better learner of longer sentences, not a way to answer them unseen. Nothing in training on two-number sums tells the network what a third number means, so it has to be shown some, and then attention needs far fewer. It costs three times the compute on sentences this short, where a window is enough. To the owner's question: the building blocks of attention can be written in this project's terms and they work, but on this toy language they have not yet earned their cost, and a rule scored on work does not pick them.

**Records.** `at001-attention-learns-the-language`, `at002-heldback-attention`, `at003-attention-longer-sentences`, `at004-what-the-shares-look-like`, `at005-growth-rule-picks-attention`; code `growing_networks/work/attend/at001.py` to `at005.py`.

---

<a id="r3"></a>
### Finding R3. In one network taught 37 tasks, the vectors it learned for the numbers 0 to 7 came out in order of value, and only when the tasks needed order; but learned vectors did not make learning faster, their closeness did not predict which task informs which, and the shared network cost more than separate networks.

| | |
|---|---|
| **When** | 16 December 2026, about 03:20 UTC; round thirteen |
| **Outcome** | Supports conviction 3 in one respect (structure that reflects the world does emerge); not yet in the rest (it does not yet help learning) |
| **How sure** | Good on the order of the number vectors: 10 random starts, 20 more, 5 more by the agent, and 5 by the coordinator, all agreeing. Fair on the rest: one design, a network that hit its size limit, and instructions made from only about 37 sentences. |

**Where the research stood.** The project owner's conviction 3 is that embedding spaces which emerge are a form of world model, and that we must encourage them to emerge. An **embedding** is a list of numbers that stands for a thing, such that things with similar meanings get similar lists. The only sign so far was that, when numbers were shown as symbols, the vectors a network gave the digits came out in order of value ([finding K2](#k2)). A test of one hand-picked hidden quantity had found no link with help to later tasks ([finding Q7](#q7)), and the literature warns that a claimed world model needs a test that can fail.

**Hypothesis.** We expected that in one network taught many tasks, vectors for symbols would take on structure that reflects the world (numbers in order; "true" near "on"), that closeness of two tasks' instruction vectors would predict which task informs which, and that learned vectors would cut the exposures needed for new tasks. This rested on [finding K2](#k2) and [finding J6](#j6).

**Experiment.** The agent `embeddings` built one network in which every input symbol (each whole number, "true", "on", each word of the instruction) and every answer value has a learned vector. The length of the vectors starts small and grows when learning stalls. It taught 37 tasks of the task bank in a simple-first order, on 10 random starts, then repeated on 20 more. The measures were tested first on made-up cases with known answers. The **order score** is the rank correlation between how far apart two numbers are and how far apart their vectors are, from -1 to 1; a score near 0 means no order. Arms compared: learned vectors; the same vectors used for a value as an input and as an answer ("tied"); vectors left at their random starting values ("frozen"); and others. Separate networks, one for each task, were the comparison for cost.

**Result.**

| Arm | Order score of the number vectors (higher is good; 0 means no order) | Held-back accuracy above always giving the commonest answer (higher is good) | Showings of questions needed |
|---|---|---|---|
| Learned vectors | 0.55 (good) | 0.07 | the baseline |
| Learned, and tied between input and answer | 0.64 (best) | 0.14 (best) | no fewer |
| Frozen random vectors | -0.02 (none) | lower | no more |

- **Order emerges, and only where the tasks need it.** A network taught only "are the two numbers the same?" got an order score of 0.04. One taught only "is the first smaller?" got 0.76. The structure reflects what the tasks ask of the world, not the symbols alone.
- **Tying helps a little with the rule.** Using one vector for a value whether it is read or given raised held-back accuracy on 16 of 20 new random starts. Absolute held-back accuracy was still only about 57%.
- **Learned vectors did not make learning faster.** Frozen random vectors needed no more showings. The vectors gave order, not speed.
- **Other structure did not appear.** The vectors of "true" and "on" did not end up alike.
- **Closeness of instructions did not predict "informs".** The correlation between how close two tasks' instruction vectors are and how much one helps the other was slightly negative (-0.13, and -0.16 on 20 more random starts). Tasks that share symbols but give different answers to the same inputs (for example "equal" then "less") cost 50 to 70 extra showings: sharing words made them collide.
- **Sharing cost more.** Against separate networks, the one network needed 2.1 times the showings, about 9 times the training seconds, and 1.6 times the stored numbers. Every run hit the limit of 256 neurons, so the network may simply have been too small; a larger limit was not tried.

The coordinator's check on five other random starts: order score 0.55 learned, 0.64 tied, -0.20 frozen; held-back accuracy above the commonest answer 0.08, 0.12 and 0.02. These agree.

Outside hands, declared by the agent: the program passes each task its set of answer symbols; tasks arrive in a fixed order; the list of symbols is given. The network was not saved and loaded. Every task taught was true.

**So what.** One half of conviction 3 now has solid support at small scale: when tasks require it, a network's own vectors arrange themselves to mirror a true property of the world, the order of numbers, and they do not when the tasks do not require it. The other half is not yet shown: that space did not make later learning cheaper, and a naive use of it (shared words) made related-looking tasks interfere. Three leads follow. Tie the vectors of a value across reading and answering, which helped the rule. Give the network room, since it was at its limit. And find what makes a space useful to a later task: the result of [finding R2](#r2) suggests it is being able to read an earlier answer, not merely being nearby in the space. The agent's notes on what the language-model and neuroscience literature suggest are in `swarm/agents/embeddings/reading.md`.

**Records.** `emb001` to `emb008` (`emb001`, `emb006`, `emb007`, `emb008` supported; `emb002` to `emb005` refuted, each on one part); code in `growing_networks/work/embeddings/` (`emb.py` is the network, `check.sh` a three-minute check); handoff `swarm/agents/embeddings/handoff.md`. The agent overran its time by about 20 minutes.

<a id="part-9"></a>
## Part 9. A model of the world

This part asks whether a network can learn how a small world works, so that learning a new task in that world is a matter of choosing actions whose results are already known, not of trying things at random. This is the project owner's idea of a model of the world, and it is another test of conviction 2: a network that has learned how the world behaves should learn the next task in that world with less work. So far there is one finding, in the smallest world with real motion. A learner that plans inside a learned prediction needed about twenty times fewer attempts in the real world, and new tasks in the same world needed almost none. The cost is arithmetic: planning inside a network took thousands of times more computation than a table of past results. Read [finding N5](#n5).

<a id="n5"></a>
### Finding N5. A small network learns to predict a tiny physical world, and a learner that plans inside that prediction needs about twenty times fewer attempts in the real world than one that learns by trial and error; new tasks in the same world then need almost no attempts at all.

| | |
|---|---|
| **When** | 13 December 2026, about 21:08 UTC; round nine |
| **Outcome** | Supports the hypothesis (conviction 2, counted in attempts in the world, not in arithmetic) |
| **How sure** | Solid for the gap in attempts and for the opposite gap in computation (the coordinator's rerun agreed). Fair for the stages helping each other. Thin for accuracy on situations never shown, which rests on few questions. The trial-and-error learner was a table, not a network; a network learning from reward was not tried. |

**Where the research stood.** The project owner wants the system to build a model of how the world works, so that learning a new skill is "more about choosing actions with known consequences" than about trying things at random. Nothing had been done on this. This is the first step. It uses the lesson of [finding L3](#l3), that the form of the answer decides what can be answered when something was never shown.

**Hypothesis.** A network that has learned to predict what happens next in a world will let a planner solve tasks in that world with far fewer real attempts than trial and error, and a new task in the same world, with only a new goal, will need almost none. This rests on conviction 2 and on [finding L3](#l3), which suggests giving the network's answers as numbers.

**Experiment.** The agent `world` built the smallest world with real motion: a ball on a line of 16 positions, with a whole-number speed from -3 to +3, that bounces off the ends. At each moment the ball can be pushed left, pushed right or left alone. Everything is whole numbers, so every answer is exact.

1. **Prediction.** A network was taught to say where the ball will be and how fast it will be going at the next moment, in three stages of difficulty: steady movement; with bounces; with pushes. The network was grown from one neuron. A third of the situations were held back from training.
2. **Control.** The task is to bring the ball to position 11 and stop it there, from any start. Three learners: (a) trial and error with a table of what worked, and no model; (b) a learner that first watches the world under random pushes, learns the predictor from that, and then plans by trying pushes inside the predictor; (c) a planner given the true rules, as the best possible.

Ten runs each, where a run is one training from one random start.

**Result.**

| Measure | Trial and error with a table | Plans inside its learned predictor |
|---|---|---|
| Moves made in the real world before the task is solved from every start | 2,660 | 150 |
| The same, coordinator's rerun from four other random starts | 3,120 | 100 |
| Moves in the real world to learn a new task afterwards (a new target; arriving at a given speed; avoiding a position) | 2,000 to 2,400 each | 0, 0 and 12.5 (coordinator's rerun: 37.5 across the three) |
| Arithmetic done (multiplications and additions) | 26,000 | 490,000,000 |

- **The predictor is small and exact on what it was taught**: 3, 7 and 10.5 hidden neurons for the three stages, every taught situation right on 10 of 10 runs.
- **Situations never shown**: about 70% right when the answer is given as one number for position and one for speed, and 8% when it is given as one output per possible value. This is the same lesson as counting ([finding L3](#l3)). Bounces never shown are almost never predicted (0 to 3%).
- **Earlier stages help later ones**: taught steady movement, then bounces, then pushes, the last stage needed 0.72 times the steps, and the network ended with 11 hidden neurons against 20.5 for three separate ones. A control with shuffled answers was slower than starting from nothing.
- **Looking several moves ahead** by feeding predictions back in is exact over taught situations, and falls to 48% exact at 8 moves ahead when a third of situations were never taught.
- **A plain record does nearly as well for the first task.** Simply remembering every move that was watched, with no network, solved the first task in 175 watched moves against 150. The network earned its place on the stricter test, finding the shortest plans: 10 of 10 runs against 1 of 10.

**So what.** The owner's idea holds in the smallest world we could build: a learner with a model of the world needs far fewer attempts, and a new task in the same world needs almost none, because the world has not changed, only the goal. The saving of the stages also shows conviction 2 at work inside one network. There are two honest limits. Most of the saving comes from having any model to plan in, not from the network. And the saving is in attempts, not in arithmetic: planning inside a network cost about nineteen thousand times more computation than the table. Which of the two matters depends on whether attempts in the real world are expensive. For a robot they are; for a game on a computer they are not. The next step is a network that learns from reward, for comparison, and a world with more than one moving thing.

**Records.** `w001-state-and-answer-codes`, `w002-prediction-ladder`, `w003-earlier-rung-helps`, `w004-several-steps-ahead`, `w005-predictor-needs-fewer-tries`, `w006-new-task-same-world`, `w007-memory-model-control`, `w008-gravity`; code `growing_networks/work/world/w001_codes.py` to `w008_gravity.py`; `swarm/agents/world/handoff.md`.

<a id="q7"></a>
### Finding Q7. In the first test of the owner's hypothesis, networks that held more of the true quantity behind a task did not help later tasks more or last longer, and the qualities of learning did not rise together: the way of teaching that learned the rule best was the least durable.

| | |
|---|---|
| **When** | 16 December 2026, about 01:50 UTC; round twelve |
| **Outcome** | Not yet (the owner's hypothesis that learning which builds a model of the world is the learning that helps later tasks; convictions 3 to 5 rest on it), with four named reasons why this first test may be too weak |
| **How sure** | Good that the link is absent in this set-up: 1,200 runs (four sets of tasks, 9 to 11 ways of teaching, 30 random starts each), repeated by the agent on 20 new random starts before the first result was read, and by the coordinator on five more. Fair to thin as a test of the hypothesis itself, because every network had one layer of hidden neurons, the reader was the simplest kind, and one true quantity was picked by hand for each set of tasks. |

**Where the research stood.** On 15 December 2026 the project owner asked for the qualities that make learning deep to be defined, and for ways to detect which kind of learning is occurring. Six were defined in section 2a of `wiki/Formal definitions.md`: held-back accuracy, durability, relearning saving, forward help, head start and breadth. The owner also gave a hypothesis: "learning that helps create a world model is the definition of learning that helps with future tasks." To test it, a **world-model score** was defined: how well a true quantity of the world that is not itself the answer (the inner sum a + b + c of a longer sum, the number of lit cells in a picture, the inner value of a bracket) can be read from the hidden neurons by a small reader. Nobody had measured any of these.

**Hypothesis.** Across ways of teaching, a higher world-model score goes with more forward help, more breadth and more durability. This is the owner's hypothesis. It rested on [finding P6](#p6), where a small grown network learned the rule of sums and a large one memorised.

**Experiment.** The agent `qualities` wrote a measuring kit with one function for each quality, and tested it on cases where the right value is known (169 of 170 checks passed). It then took four sets of tasks from the task bank (arithmetic, counting, grid pictures that feed number tasks, and brackets), each with a named true quantity, and 9 to 11 ways of teaching on each: a large fixed network of 32 hidden neurons; a small one; a network grown from one neuron with weight decay (a small pull of every weight toward zero); three ways of showing numbers; related tasks taught first; related tasks taught together with the target; and one way of the agent's own, in which the network is asked for the true quantity as a second output, so that it must hold it. Every network had one layer of hidden neurons, a written instruction that describes the task, and answer neurons shared by all tasks. After the target task was learned, four new tasks were taught, and the six qualities were measured. **Forward help** is one minus the exposures a new task needs after the target, divided by the exposures it needs from nothing; **breadth** is its mean over the four new tasks. A control taught shuffled, false answers first, in networks that were thrown away.

**Result.**

| Link between the world-model score and a quality, as a rank correlation (from -1 to 1; 0 means no link) | Arithmetic | Counting | Grid pictures | Brackets |
|---|---|---|---|---|
| Breadth (help to later tasks) | -0.07 | 0.02 | 0.14 | -0.07 |
| Durability | 0.50 | -0.06 | -0.20 | -0.03 |
| Relearning saving | 0.40 | 0.15 | 0.30 | 0.02 |

- **No link with help to later tasks.** Inside each set of tasks the link is near zero. The only modest links are with relearning saving, and with durability on arithmetic alone.
- **Forcing the network to hold the quantity raised the score and nothing else.** Asked for the inner quantity as a second output, the network's world-model score rose from 0.16 to 0.72 on arithmetic and from 0.18 to 0.54 on counting. Breadth and durability did not rise. The coordinator's repeat on five other random starts: score 0.75 against 0.20, breadth no higher (-0.73 against -0.63).
- **The forward help of grown networks was mostly room, not knowledge.** A grown network taught false, shuffled answers first helped later tasks as much as one taught true related tasks (breadth 0.59 against 0.43). A network that already has neurons need not wait to grow them. This is a warning about earlier results that read forward help in grown networks as transfer.
- **The two-arm test again.** Related true tasks first cut the exposures for the target by 14% on counting and 11% on brackets in a large fixed network, where the false-answer control cut nothing; they raised them by 13% on arithmetic and 9% on grids. In no case did the preparation pay for itself in total exposures. This agrees with [finding Q1](#q1).
- **The qualities did not rise together.**

| Way of teaching | Held-back accuracy (arithmetic / counting / grids / brackets; higher is good) | Durability (higher is good) | Exposures to learn the target |
|---|---|---|---|
| Large fixed network | 0.72 / 0.52 / 0.88 / 0.44 | 0.06 / 0.10 / 0.67 / 0.65 | 215 to 550 |
| Grown from one neuron with weight decay | 0.92 / 0.90 / 0.91 / 0.63 (best) | 0.01 to 0.08 on arithmetic and counting; 0.33 on brackets (worst) | 1,650 to 2,485 (worst) |
| Related tasks taught together with the target | about as the large network | 0.16 / 0.10 / 0.77 / 0.73 (best) | 234 to 565 for the whole batch |

- **A cheap early sign.** Small weights in the first layer, read when the target is learned, went with later breadth (correlation 0.59 and 0.56 on two sets, 0.24 and 0.00 on the others), and this held on new random starts. It tells ways of teaching apart; it does not pick out a good run within one way.
- **About the measure.** A reader with a hidden layer of its own read the quantity as well from an untaught network as from a taught one, so the score must use the simplest reader and be taken as the gain over an untaught network of the same size.

**So what.** This is a "not yet" for the owner's hypothesis, and the reasons it may be too weak a test are plain. First, every network here had one layer, and a new task could reach the held quantity only through neurons that later training overwrites; nothing let a later task call on what was learned ([finding Q1](#q1) found the same obstacle). Second, durability fell to the level of guessing on two of four sets, because all tasks share the answer neurons, which hides any benefit. Third, the "world model" measured was one hand-picked number read by the simplest reader; an embedding space that emerges (conviction 3) is a richer thing and was not built. Fourth, room in the network swamped content. What the finding does establish is useful for conviction 4: "deep learning" is not one thing. Learning the rule (held-back accuracy), lasting (durability) and helping later tasks came apart, so each must be measured and none may stand for the others. For now the ways to favour are: growing from one neuron with weight decay where learning the rule matters, and teaching related tasks together where lasting matters. The definitions in section 2a were tightened as the agent proposed.

**Records.** `q01` to `q07` (`q03`, `q05`, `q06` supported; `q01`, `q02`, `q04`, `q07` refuted, each on one part); kit `growing_networks/work/qualities/ql.py`; tables `tables_q02q04.md` there; handoff `swarm/agents/qualities/handoff.md`, whose section 10 is a 27-second check.

<a id="part-10"></a>
## Part 10. Connect Four and other games

Connect Four is a two-player game in which players take turns dropping a disc into one of seven columns of a board six rows high, and the first to get four discs in a line wins. We use it as the first real test of whether a network can be trained from nothing to play well, and as a place to measure how much a network learns from a related earlier game. A **policy** is a network that chooses moves. A **solver** is a program that plays perfectly as far ahead as it looks, and we use solvers only to score policies, never to teach them. This part does not test conviction 1 (shared neurons make skills learn faster and with fewer neurons) directly, because it concerns one network playing one game. It bears on conviction 2 (a network that has learned related tasks learns the next one with less work) through the carry-over from a small game to Connect Four, which is reported in [finding B8](#b8) and [finding B3](#b3), and it bears on conviction 1 through the finding that the strongest network is much bigger than it needs to be ([finding J3](#j3)). Today a network trained from random weights reaches the strength of the best policy we had in about ten hours ([finding G3](#g3)), and the later Connect Four findings ([finding K7](#k7), [finding L7](#l7)) say that one training run per design is too noisy to compare designs. Read [finding G1](#g1) first, because it explains why the headline score of the best policy is lower than it first looked, then [finding G3](#g3), then [finding K7](#k7).

<a id="g1"></a>
### Finding G1. The best Connect Four policy scores 0.705 on the openings it was chosen on and 0.600 on openings it never saw, and it loses the true result of the game in about one important position in four.

| | |
|---|---|
| **When** | 12 December 2026, 01:49 UTC (the 0.705 shown to be the best of 220 tries); the fresh-openings score of 0.600 at 04:46 UTC; the exact-play check at 11:11 UTC; rounds two and three |
| **Outcome** | Against the hypothesis |
| **How sure** | Solid, because the 0.705 reproduces to the last digit and the other numbers come from separate measurements of 120 openings and of 800 solved positions. |

**Where the research stood.** The champion policy, called `connect4-L5-pol-00190` in the records, had been trained by playing against itself and was reported to score 0.705. The goal was to know how strong it really was, so that later networks could be compared with it fairly. An earlier experiment had predicted that a longer run would pass 0.75 and had not; the question was whether the 0.705 itself could be trusted.

**Hypothesis.** We expected the 0.705 to describe the policy's strength on any set of openings. No earlier finding supported this; it was the way the number had been reported. [Finding H2](#h2) records the correction in general terms.

**Experiment.** The score is the share of points won in 168 games against solvers that look 1 to 6 moves ahead, from 14 fixed openings (the first moves of a game), with the policy playing both sides and reading the board once without searching ahead. First, the champion was scored again with the same code. Second, the scores of the 60 later challengers in the same training run (cycles 160 to 219) were compared with the champion's. Third, the champion was scored on 28 new two-move openings, and then on 120 fresh openings (42 of two moves and 78 of three moves) that were never used to choose it. Fourth, positions late enough in a game to be solved exactly (800 of them, from 18 to 24 stones on the board) were used to check whether the champion's move keeps the true result of the game: win, draw or loss. Finally a person played it three times, once with the policy examining up to 200 positions before each move, once with 2, and once with none.

**Result.** The 0.705 reproduces exactly. It is the highest of 220 scores, one from each training cycle, and the last 60 challengers averaged 0.620 with a spread (standard deviation) of 0.034. On the 28 new openings the champion scored 0.662, and on the 120 fresh openings 0.600. The solver looking 8 moves ahead scores 0.717 on the standard openings and 0.737 on the fresh ones. In the 354 positions where the choice of move changes the true result, the champion keeps the best result in 0.749 of them, and a random player in 0.32. Over all 800 solved positions it keeps the true result in 88.9%. The person lost all three games.

**So what.** The champion's strength is about 0.60 to 0.66 on openings it was not picked on, not 0.705, and the "best of many tries" effect was part of the reported number. We now score every policy on the 120 fresh openings as well. It also means a policy that merely matches the champion on fresh openings has matched it ([finding G3](#g3)).

**Records.** `exp-029-two-heads-extended` (verdict, 12 December 01:49 UTC), `exp-030` search-budget check; `swarm/agents/verdict/fresh_openings.py`, `swarm/agents/verdict/handoff.md`; the 120-opening yardstick is from the `connect-four` agent (board entry 04:46 UTC); the exact-play check is from the `c4-zero` agent (board entry 11:11 UTC). Details: [[Connect Four]].

<a id="g2"></a>
### Finding G2. Letting the policy think before each move raises the champion's score from 0.705 to 0.833, and the training loop was made 2.6 times faster with identical results.

| | |
|---|---|
| **When** | 12 December 2026, 02:21 UTC (search budgets) and 02:22 UTC (faster loop); the second speed-up at 12:40 UTC; rounds two and three |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because each speed measurement is one run on a busy machine, although the identical results are checked to the last digit. |

**Where the research stood.** [Finding G1](#g1) had just shown that the champion scored 0.705 reading the board once. An earlier measurement had made it look as though thinking before a move made the policy weaker (0.589), which would have been odd, and training took 12 to 17 minutes for each 200 games, too slow for runs from nothing.

**Hypothesis.** We expected that examining more positions before a move would raise the score, and that the training loop would run faster if it avoided repeated work. The first expectation rested on how the champion was trained, with a search guiding the move choice. Nothing earlier tested the second.

**Experiment.** For the search, the champion was scored on the same 168 games with the search examining 50, 200 and 800 positions before each move, choosing the most-visited move, without any training. For speed, one 30-game training cycle was timed with settings that skip repeated asking of the network about a position it had already seen, and that score games on three processor cores in parallel. All four speed settings together were timed separately, and so was playing three games at a time during training (the next experiment).

**Result.** The score is 0.705 with no search, 0.759 with 50 positions, 0.815 with 200 and 0.833 with 800. The earlier 0.589 came from a faulty path in the training code that picked moves in the wrong way. The two exact settings made a cycle 2.6 times faster with a result identical to the last digit, and all four settings together 6.6 times faster. Playing three games at a time made a 200-game cycle take 4.1 to 4.7 minutes instead of 7.1 to 8.3, which the record gives as a time ratio of 0.55 (1.8 times faster). The earlier text of this document said "about twice as fast again".

**So what.** Thinking before the move is worth about 0.11 in score at 200 positions, and more than 200 adds little. The speed-up is what made it possible to start networks from random weights in [finding G3](#g3).

**Records.** `exp-030-search-budget-on-champion`, `exp-031-faster-loop`, `exp-035-parallel-selfplay`; `swarm/agents/verdict/measure.py`, `swarm/agents/faster-loop/handoff.md`.

<a id="g5"></a>
### Finding G5. Three smaller ideas did not pay off: random opening moves, outputs that keep the board's shape, and plain training on a second game.

| | |
|---|---|
| **When** | 12 December 2026: random openings at 10:29 UTC, tic-tac-toe forgetting at 11:56 UTC, board-shaped outputs at 12:40 UTC; round three |
| **Outcome** | Against the hypothesis |
| **How sure** | Thin, because each idea was tried with one to three runs. |

**Where the research stood.** After [finding G2](#g2) made training faster, the aim was to find what else speeds up learning Connect Four, and to learn what happens to an old game when a network moves on to a new one.

**Hypothesis.** We expected (1) that making the first six moves of self-play games random would show the network more varied positions and raise its score by at least 0.06, (2) that outputs shaped like the board would learn better than flat outputs, and (3) that a network trained on tic-tac-toe and then on a new game would remember the first. Nothing earlier supported (1) or (2) except the usual practice in published game-playing programs. For (3), [finding A3](#a3) had found some forgetting in small networks.

**Experiment.** For (1), six runs (three random starts with random openings and three without, 18 cycles of 200 games each) were scored on the solver ladder. For (2), a network whose output layers keep the board's shape (a convolution with a window of one cell) was trained for the same games as the usual one (seed 301). For (3), a network trained on 60,000 tic-tac-toe games was trained on 30,000 games of a smaller game with falling pieces (a 4 by 4 board, three in a row), with three random starts, and tic-tac-toe was scored afterwards.

**Result.** Random openings scored 0.409 against 0.378: +0.031 against a bar of +0.06, inconclusive. Taking a winning move when one was available rose by 0.156 and blocking a forced loss by 0.093 (the bar was 0.10). Board-shaped outputs scored +0.006 at cycles 18 to 20 against a bar of +0.09, no gain in score, but each cycle was about 30% faster. Plain training on the second game dropped tic-tac-toe from 0.985, 0.966 and 0.971 to 0.852, 0.828 and 0.862 (the earlier text says "0.97 to 0.85").

**So what.** None of the first two ideas is worth building on yet. The third is the most useful: plain training forgets the first game, which is why later findings protect old tasks ([finding A4](#a4)). It also shows a gain for conviction 2: starting from the tic-tac-toe body needed about half as many games to reach 0.95 on the new game.

**Records.** `exp-030-random-openings`, `exp-036-conv-heads`, `exp-052-ttt-to-drop3-carry-over`.

<a id="g4"></a>
### Finding G4. Learning moves straight from wins and losses, with no search, was slow to start and was ahead of the search-trained recipe after four hours of processor time.

| | |
|---|---|
| **When** | 12 December 2026, 12:46 UTC for the one-hour marks; the four-hour marks were written between about 15:07 and 15:41 UTC; round three |
| **Outcome** | Mixed |
| **How sure** | Thin, because there were two runs of one setup and the two methods were timed differently (processor time against clock time on a busy machine). |

**Where the research stood.** The search-trained recipe from [finding G3](#g3) needs under 1,000 games per hour because of the search before each move. The question was whether a method without search, which plays far more games, would reach the same strength sooner.

**Hypothesis.** We expected PPO (a method that makes moves that led to wins more likely and those that led to losses less likely, with no search) to reach at least 0.20 after one core-hour (one hour of one processor core). This expectation rested on its speed of about 90,000 games an hour, with no earlier Connect Four finding behind it.

**Experiment.** PPO and A2C (a similar method) trained the champion's network design from random weights, playing against a pool of their own earlier versions, and were scored with no search on the standard yardstick at 0.25, 0.5, 1, 2, 3 and 4 core-hours. A second setup was tried because the first collapsed onto one opening: five times the bonus for varied play, a learning rate of 0.0001 and a gentle start. Reward shaping (a small penalty per move, or a bonus for making an open three) was tried on one run for half an hour. The search-trained recipe was started from PPO's half-hour weights for six cycles.

**Result.**

| Core-hours of training | Search-trained recipe, mean score of three runs | PPO second setup, score of each of two runs |
|---|---|---|
| 1 | 0.114 | 0.101 and 0.042 |
| 4 | 0.280 | 0.408 and 0.315 |

The first setup and A2C collapsed onto a single opening. The shaping arms scored 0.036 and 0.030 against 0.036 unshaped, so nothing moved by 0.05. Starting the search recipe from PPO's weights scored 0.048 to 0.217 over six cycles against a control of 0.041 to 0.147, with only the last cycle above it. PPO's games per hour are given as about 90,000 in the earlier text and 80,000 in the agent's handoff.

**So what.** The earlier filing as "did not help" came from the one-hour numbers alone and was wrong. PPO is ahead at four hours, and where it levels off is unknown. A fair comparison at 10 and 20 core-hours is still needed.

**Records.** `exp-040-policy-gradient-methods`, `exp-041-pg-shaping`, `exp-042-head-start`; `swarm/agents/c4-methods/analyze.py`, `swarm/agents/c4-methods/handoff.md`.

<a id="g3"></a>
### Finding G3. A network started from random weights reached about the champion's strength in roughly ten hours, with a network nine times smaller doing as well.

| | |
|---|---|
| **When** | 12 December 2026, about 20:30 UTC (the run named `par` was paused then); between rounds three and four |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because it is one run of each kind. |

**Where the research stood.** The champion took 220 cycles, 44,000 games, to train, and the first guess from the early slope was that matching it would take days. [Finding G2](#g2) had made each cycle several times faster, so the question was how long it now takes.

**Hypothesis.** We expected the faster loop of [finding G2](#g2) to bring a network from random weights to about the champion's level much sooner than the earlier guess of days. No target time was written down in advance; the slope at 12:45 UTC suggested 9 to 17 hours to reach 0.60.

**Experiment.** Two networks were started from random weights on 12 December at about 10:30 UTC, playing three games at a time, with the search examining up to 200 positions per move. The run `par` used the champion's own design (764,872 weights); the run `head` used outputs that keep the board's shape (81,885 weights in all). Each was scored with no search on the 168-game yardstick every cycle and on the 120 fresh openings of [finding G1](#g1).

**Result.**

| Run | Games played | Hours | Mean score of the last three cycles | Best score |
|---|---|---|---|---|
| `par`, champion's design | 21,600 | 9.8 | 0.618 | 0.673 |
| `head`, board-shaped outputs | 34,600 | 9.5 | 0.661 | 0.696 |

The champion's own run averaged 0.620 over its last 60 cycles. On the 120 fresh openings the two networks score 0.610 and 0.609, against the champion's 0.600, and keep the true result in 72.0% and 72.7% of the positions where the move matters, against 74.9%. By 23:00 UTC `head` had 44,200 games and a last-three-cycle mean of 0.672. After 32,000 games the score is flat.

**So what.** The earlier text said strength was "days away"; that was a guess from the first 5,000 games and was wrong. How long near-perfect play would take is unknown. The nine-fold smaller network matching the larger is evidence for [finding J3](#j3): the champion is bigger than it needs to be.

**Records.** `exp-034-c4-from-nothing-main`, `exp-035`, `exp-036`; `swarm/agents/c4-zero/analyze.py`, `swarm/agents/c4-zero/resume.sh`.

<a id="j3"></a>
### Finding J3. The Connect Four champion fires only 12.6% of its neurons on a given position, and a network with one ninth of its weights plays as well.

| | |
|---|---|
| **When** | 13 December 2026, about 00:19 UTC (the script was committed then); round five |
| **Outcome** | Supports the hypothesis |
| **How sure** | Fair, because the firing counts are exact for 7,459 positions but the weight-removal figures measure whether the move changes, not playing strength. |

**Where the research stood.** The small networks in Parts 1 and 3 use tanh as the activation function (the curve a neuron applies to the sum of its inputs), where no neuron is ever silent. The project owner's conviction 1 says shared neurons should make learning cheaper, and a network whose neurons are silent most of the time could make that visible in compute.

**Hypothesis.** We expected that a large trained network uses only part of itself on any one position. This rested on [finding G3](#g3), where a network with a ninth of the weights matched the champion.

**Experiment.** The champion played 300 games against itself, giving 7,459 positions. For each position we counted which neurons give an output other than zero ("fire"). ReLU neurons output zero for negative inputs. Then we measured how often the move changes if the smaller half of the weights in the two big layers is set to zero, without retraining.

**Result.** On a given position 12.6% of the champion's 8,320 neurons fire, and 879 never fire (17 of the 64 first-layer detectors are dead). Counting only multiplications with a non-zero input, the network does 536,000 of the 3.83 million written down, 14%. Zeroing the smaller half of the 688,384 big-layer weights changes the move in 2.3% of positions; zeroing 90% changes it in 17%. A network of 81,885 weights (the `head` run of [finding G3](#g3)) reaches the same strength as the champion's 764,872.

**So what.** Silent neurons are the property that lets a task use only part of a shared network, which is later achieved in [finding K4](#k4) and [finding L5](#l5). It also shows that the small tanh networks cannot let a task use part of a network, because no tanh neuron is silent, so the compute measure cannot reward it.

**Records.** `swarm/agents/coordinator/c4_firing.py`, `swarm/agents/coordinator/c4_firing.json`. Details: [[Connect Four]].

<a id="k7"></a>
### Finding K7. At 3,000 games no Connect Four design choice could be told apart from the spread between four runs of the same design.

| | |
|---|---|
| **When** | 13 December 2026, 15:20 UTC; round six |
| **Outcome** | A fact about method |
| **How sure** | Fair, because the spread is measured on four runs of the baseline but each changed design was run only once. |

**Where the research stood.** Earlier comparisons of Connect Four designs ([finding G5](#g5)) used one run per design. The project owner asked for standard training curves and a check of whether random draws of the move for the whole game would help.

**Hypothesis.** We expected random draws for the whole game to give more distinct positions and learn faster. It rested on [finding G5](#g5) (random openings) and the owner's suggestion.

**Experiment.** The agent `games` trained a network of 81,885 weights from random weights to 3,000 games, with a search of 50 positions per move, four times with the same design (seeds 1 to 4), and once for each of eight changes. "Level" is the mean score on the solver ladder, with no search, at 2,600, 2,800 and 3,000 games.

**Result.**

| Run | Level |
|---|---|
| Baseline, four runs from different random starts | 0.219, 0.097, 0.132, 0.077 |
| Random draw of the move for 4 moves (baseline: 12) | 0.250 |
| Random draw for the whole game (42 moves) | 0.109 |
| 2 and 5 convolution layers (baseline: 3) | 0.166 and 0.153 |
| 32 and 16 detectors per layer (baseline: 64) | 0.176 and 0.094 |
| Learning rate 0.0003 and 0.003 (baseline: 0.001) | 0.092 and 0.133 |

Every changed design lies inside the baseline range of 0.077 to 0.219. The whole-game draw saw fewer distinct positions (32,064 against 44,353 to 48,366). The 16-detector network of 11,325 weights used about two thirds of the processor time. About 0.2% of neurons were dead (1.0% at the highest learning rate).

**So what.** One run per design cannot be read when two runs of the same design differ by 0.14. Connect Four comparisons need at least four runs per design, or a quieter yardstick, and the small-network work keeps to medians over many random starts. The random draw for 4 moves was repeated in [finding L7](#l7).

**Records.** `exp-066` to `exp-069`; `experiments/c4_curves.py`, `experiments/compare_runs.py` in the games working copy; `swarm/agents/games/handoff-round6.md`.

<a id="l7"></a>
### Finding L7. With four runs per design, drawing the move at random for only 4 moves looks a little better at 3,000 games but not beyond chance, and the edge is gone at 6,000.

| | |
|---|---|
| **When** | 13 December 2026, 17:47 UTC; round seven |
| **Outcome** | A fact about method |
| **How sure** | Fair, because single runs clearly mislead but whether the 4-move draw helps is unsettled (p about 0.10). |

**Where the research stood.** [Finding K7](#k7) found the random draw for 4 moves highest but inside the spread. The question was whether four runs per design separate it.

**Hypothesis.** We expected the 4-move draw to beat the 12-move default, because it looked 0.12 ahead on one run.

**Experiment.** Four runs of each of three designs (draw for 4, 12 and 42 moves) were trained to 3,000 games, and two 4-move and four baseline runs were extended to 6,000. A new yardstick of 500 exactly solved positions was also tried.

**Result.**

| Random draw of the move for the first | Level of each of four runs | Median level |
|---|---|---|
| 4 moves | 0.250, 0.148, 0.162, 0.198 | 0.180 |
| 12 moves (the default) | 0.219, 0.097, 0.132, 0.077 | 0.115 |
| 42 moves (the whole game) | 0.109, 0.128, 0.109, 0.113 | 0.111 |

A gap this large between 4 and 12 moves arises by luck about 1 time in 10. At 6,000 games the four baseline runs scored 0.274 to 0.387 and the two 4-move runs 0.301 and 0.412. The new yardstick ranked the designs the other way round.

**So what.** Drawing for the whole game is not better. A design that looked 0.12 ahead on one run was 0.065 ahead on four. Connect Four sweeps are paused until a question needs four or more runs per design.

**Records.** `exp-080`, `exp-081`, `exp-082`; `swarm/agents/games/analyze7.py`, `swarm/agents/games/handoff-round7.md`.

---

<a id="q8"></a>
### Finding Q8. Connect Four is not yet mastered by the owner's definition: with no thinking ahead the champion ties a perfect player that looks 6 moves ahead and loses to one that looks 8; in small games, teaching true parts of four in a row first cut the games needed about fifteen times, but the parts cost more than they saved, and one network choosing among four games was slower than four separate networks.

| | |
|---|---|
| **When** | 16 December 2026, about 02:00 UTC; round twelve |
| **Outcome** | Not yet (Connect Four mastery); supports conviction 5 on games needed, not yet on total cost or durability; not yet for one network learning several games faster |
| **How sure** | Good on the mastery test (268 games for each pairing; the games are fixed, so there is one run of each). Good on the parts-first saving in games (six random starts, the agent's own check and the coordinator's on two other starts). Fair on several games at once (four runs, and the agent's first version of the chooser was thrown away). |

**Where the research stood.** On 15 December 2026 the project owner defined mastery of Connect Four: the network, choosing its move with no thinking ahead, beats a player that plays perfectly 6 or 8 moves ahead. The champion `connect4-L5-pol-00190` had been scored only against a ladder of such players, never head to head ([finding G1](#g1), [finding G2](#g2)). The owner also asked two things of games: whether teaching something simpler first makes a harder game cheaper (conviction 5), and whether one network that chooses among several games learns them faster, as the self-paced learner did on exact tasks ([finding P2](#p2)). Round eleven had found that three in a row does not carry over to four in a row ([finding P7](#p7)).

**Hypothesis.** We expected the champion to be close to mastery, true parts of a game taught first to cut the games needed for it, and a learner that chooses among several games to need fewer games in all than separate networks.

**Experiment.** The agent `games` did three things.

1. **The mastery test.** The champion played the perfect player looking 6 moves ahead, and then 8, from 14 standard openings and 120 fresh ones, each from both seats: 268 games for each pairing. The **share of points** counts a win as 1 and a draw as a half; "beats" means more than half.
2. **The two-arm test with parts of the game.** The game was four in a row on a 4 by 4 board where pieces fall to the lowest empty cell. The **parts** were exact, true tasks with solved answers: "is there a line of four on this board?" and "can the player to move make four?". Arm A learned the game from nothing. Arm B learned the parts first, then the game. Arm C, a control in a network that was thrown away, learned parts with coin-flip answers. The **exact score** is the share of positions in which the network's move keeps the best result that perfect play allows; the aim was 0.90. An exposure here is one position shown in training.
3. **Several games in one network.** Tic-tac-toe, three in a row on 3 by 4 and on 4 by 4, and four in a row on 4 by 4, on one network that plays any board size. Compared: four separate networks; one network taught the games in a fixed order from small to large; and one network that chooses which game to play next by where its score is rising fastest, and goes back to a game that has slipped.

**Result.**

The mastery test, no thinking ahead:

| The champion against | Wins, draws, losses (268 games) | Share of points (above 0.5 beats) | Verdict |
|---|---|---|---|
| Perfect player looking 6 moves ahead | 124, 33, 111 | 0.524 | A tie: within about 0.03 of chance |
| Perfect player looking 8 moves ahead | 109, 22, 137 | 0.448 | Loses |

On the 120 fresh openings alone the shares were 0.529 and 0.433. With thinking ahead (200 positions examined for each move) the champion beat both: 0.716 and 0.659. So the network alone sees roughly as far as a perfect player looking 6 moves ahead.

The two-arm test on four in a row:

| Arm | Positions shown in the game, to an exact score of 0.90 (fewer is good) | Positions shown in all, parts included | Exact score before the game was shown |
|---|---|---|---|
| A: the game from nothing | 105,600 | 105,600 | 0.769 |
| B: true parts first | 6,960 (good: about 15 times fewer) | 310,100 (bad: about 3 times more) | 0.838 |
| C: coin-flip parts, a control | 143,500 (2 of 6 never reached 0.90) | 446,600 | |

- **Durability did not improve.** After three in a row was then learned with no practice of four in a row, the exact score on four in a row was 0.857 in arm B, 0.851 in A and 0.857 in C.
- **Relearning was cheaper.** Arm B needed 4,732 positions to come back to 0.90, against 9,328 for A.
- **Cheaper parts did not pay.** Stopping the parts early, at about 16,000 or 33,000 positions, gave no help; about 106,000 halved the game's cost. The total never beat arm A. The agent did not tune how the parts are taught.

The coordinator's repeat of arms A and B on another random start: B needed 4,544 positions in the game against 168,646 for A, with 303,104 in the parts. That agrees: a very large saving in the game, and no saving in all.

Several games in one network (four runs; all four games at 0.90 at once):

| Way of teaching | Games played in all (fewer is good) | Verdict |
|---|---|---|
| Four separate networks, added up | 14,400 | Best |
| One network, fixed order from small to large | Never: learning four in a row last erased the earlier games (tic-tac-toe ended at 0.77) | Bad |
| One network that chooses its next game | 36,480; 2 of 4 runs never finished within 80,000 games | Bad |
| The same, with a network twice as wide | 22,720 to 35,840 on three runs; the fourth did not finish | Bad |

Where the chooser did finish, it used 2.4 times the learning compute of the separate networks and stored a quarter of the numbers (memory ratio 0.25, which is good). No way of teaching got all four games to 0.95 at once.

On the rule of no outside hands: the program lists the legal moves and the exact scorer decides when a game is learned; nothing was timed. On the rule that tasks must be true: every answer is exact, except the coin-flip control, which was labelled and thrown away. The agent once used `pkill -f` on its own test script, against the round's rules; it matched only that script.

**So what.** On mastery: the network alone is level with a perfect player looking 6 moves ahead, and behind one looking 8. Thinking ahead closes the gap, which the owner calls "kind of cheating"; the question for the next round is how far the network can see on its own, and what limits it. On conviction 5: a simple, true part of the game made the game itself fifteen times cheaper and quicker to relearn, which is the effect the owner predicted, but the parts were taught so expensively that the whole was dearer, and the game lasted no better. The obvious next step is to teach the parts far more cheaply, for example with the curvature method of [finding Q5](#q5). On several games: the same obstacle as on exact tasks; a shared network forgets earlier games unless it goes back to them, and the chooser tended to get stuck on a game that improves slowly. Going back to learned tasks at growing intervals ([finding Q2](#q2)) is the known remedy and has not been tried on games.

**Records.** `exp-140` to `exp-144` (`exp-140` recorded as inconclusive because the games are fixed and there is one run; `exp-142` refuted); code in `growing_networks/work/gamesmix/` (on the `research` branch; 348 tests pass); tables and run files in `swarm/agents/games/runs12/`; handoff `swarm/agents/games/handoff-round12.md`, which holds a three-minute check and half a page on what checkers would take.

<a id="r7"></a>
### Finding R7. Going back to learned games at growing intervals let one network hold four small games at once, but did not make learning them faster than four separate networks; among general rules for self-play, starting games from a few random moves helped, and two others hurt.

| | |
|---|---|
| **When** | 16 December 2026, about 03:45 UTC; round thirteen |
| **Outcome** | Mixed. Supports spaced revisits for keeping games; not yet for one network learning several games faster; one rule for adversarial learning supported |
| **How sure** | Fair. Three to six runs for each arm, on small games; the runs shared a processor core, so times are rough. The coordinator's four other random starts agreed on the opening-moves rule. |

**Where the research stood.** The project owner set two directions for games: to see whether rules found on small exact tasks hold in games, "like interleaving learning tasks makes overall learning faster", and to find general rules for learning adversarial games that learn fastest and give the strongest, most resilient players. [Finding Q8](#q8) had found that one network choosing among four small games was slower than four separate networks and forgot early games, and that true parts of four in a row taught first made the game itself 15 times cheaper but cost more than they saved. On exact tasks, showing learned tasks again at growing intervals had cut forgetting ([finding Q2](#q2)).

**Hypothesis.** We expected spaced revisits to let one network learn four games in fewer games than separate networks, cheaper teaching of the parts to make "parts first" pay, and at least one general rule of self-play to speed learning.

**Experiment.** The agent `adversarial` used tic-tac-toe, three in a row on boards of 3 by 4 and 4 by 4, and four in a row on 4 by 4. A game counts as learned at an **exact score** of 0.90: the share of all reachable positions in which the network's move keeps the best result that perfect play allows. It compared ways of ordering the four games on one network; cheaper ways of teaching the two true parts of four in a row; and four rules for self-play taken from this project and the literature: starting each training game from a few random moves; an exploration rate that falls over time; learning from the end of the game backward; and playing against a pool of older copies.

**Result.**

Four games on one network:

| Way of ordering | Runs in which all four games were at 0.90 at once | Games played in all (fewer is good) |
|---|---|---|
| Four separate networks | by construction | 16,960 (best) |
| Fixed order, small to large | 0 of 4 (bad: the three smaller games fell to 0.72 to 0.88) | never |
| Small to large, with learned games revisited at growing intervals | 3 of 4 (good) | 32,480 |
| One game in turn, round and round (interleaving) | 1 of 4 | |
| The chooser of finding Q8 | | 33,600 |

- **Spaced revisits keep the games.** They cut the largest fall of any game from 0.12 to 0.18 down to 0.04 to 0.07. They cost 1.7 to 2.2 times the learning compute of separate networks.
- **Interleaving did not speed learning** on these games. The owner's guess is not supported here.

Cheaper parts first: no variant taught both parts to 0.95 within 150,000 showings, and parts plus game cost 1.7 to 2.6 times the game from nothing. The curvature method of [finding Q5](#q5) was not tried, because its code was not in the games tree.

Rules for self-play:

| Rule | Result | Verdict |
|---|---|---|
| Start each training game from a few random moves | Three in a row on 3 by 4 reached 0.90 in 1,600 games against 2,400. Four in a row on 4 by 4 reached 0.90 on 6 of 6 runs against 3 of 6 | Helps |
| An exploration rate that falls over time | Tic-tac-toe reached 0.90 on 0 of 4 runs | Hurts |
| Learning from the end of the game backward | The same: 0 of 4 runs | Hurts |
| A pool of older copies as opponents | No change in speed or strength | No effect |

- **No rule changed how much a second game erases the first.**
- **Exact score and strength are different things.** A network at an exact score of 0.90 on four in a row still took only 0.26 to 0.38 of the points against a perfect player.
- **A lead, without a control.** After tic-tac-toe, three in a row on 3 by 4 reached 0.90 within the first 320 games, against 2,400 from nothing.

The coordinator's check on four other random starts, three in a row on 3 by 4: with random opening moves 0.90 was reached in 1,280, 1,280, 1,920 and 1,280 games; without, in 1,600, 1,920, 2,240 and 1,920. Faster on 4 of 4. That agrees.

Declared outside hands: the program supplies the legal moves and stops at 0.90 by the exact scorer. All answers were exact. The code is on the `research` branch.

**So what.** Two things carry over from exact tasks to games: a shared network forgets unless it goes back, and going back at growing intervals is enough to keep what was learned. One thing does not: sharing is not yet faster, in games as in exact tasks. For adversarial learning there is one cheap rule to adopt, random opening moves, which widens the positions a learner meets; and one caution, that the score we train to is not the same as strength against a perfect player, so both must be reported. "Parts first" remains promising and unpaid for.

**Records.** `exp-160` to `exp-163` (all recorded as refuted against the agent's predictions; the findings above are mixed); code in `growing_networks/work/adversarial/`; tables in `swarm/agents/adversarial/analysis_all.txt`; handoff `swarm/agents/adversarial/handoff.md`.

<a id="r9"></a>
### Finding R9. With one look and no search, the Connect Four champion plays like a perfect player that looks about 6 to 7 single moves ahead; teaching it only the wins and losses that a deeper search can prove brought it level with the player that looks 8 single moves ahead, and copying everything the deeper search prefers made it worse.

| | |
|---|---|
| **When** | 16 December 2026, about 04:20 UTC; round thirteen |
| **Outcome** | Not yet confirmed (Connect Four mastery by the owner's definition: level with a perfect player looking 8 single moves ahead). The first training that moved the network toward it without search at play time brought it level within noise; see the note of 16 December, 09:30 UTC, below |
| **How sure** | Good on where the champion stands (268 fixed games against each player). Fair on the training gain: two random starts, the same direction on both, and a smaller gain on the coordinator's check than on the agent's. Thin on what limits the network. |

**Where the research stood.** The project owner defined mastery of Connect Four as the network, choosing each move with no thinking ahead, beating a player that plays perfectly 6 or 8 moves ahead, and said that deep search at play time "is kind of cheating". [Finding Q8](#q8) found that the champion ties the player looking 6 ahead and loses to the one looking 8. The owner asked how far the network can see on its own, whether there is a limit, and how much a learned model of the world matters. A note on words: in this finding, as in [finding Q8](#q8), "looking 8 ahead" means 8 single moves, counting both players' moves in turn (game programmers call one such move a ply). If the owner means 8 of the network's own moves, that is 16 single moves, and it was not tested.

**Hypothesis.** We expected the champion's strength to fall steadily as the opposing player looks further ahead, a test on positions with a forced win in k moves to show the depth at which it fails, and training on the judgments of a deeper search, or with a learned world model, to carry it past the player looking 8 ahead.

**Experiment.** The agent `lookahead` played the champion `connect4-L5-pol-00190`, with one look and no search, against perfect players looking 2, 4, 6, 8 and 10 single moves ahead, 268 games each. The **share of points** counts a win as 1 and a draw as a half; 0.5 is level. It tested the champion on positions whose right move is known exactly. It trained networks of the champion's design from nothing on the moves a search of 12 single moves prefers. Then it tried three ways of training the champion further, all with one look at play time: copying every preference of the 12-move search; learning only where that search proves a forced win or loss, and keeping the champion's own preferences elsewhere; and adding a part that predicts the board after each move (a small world model).

**Result.**

| The champion, one look and no search, against a perfect player looking | Share of points (0.5 is level) |
|---|---|
| 2 single moves ahead | 0.636 |
| 4 | 0.618 |
| 6 | 0.524 |
| 8 | 0.448 |
| 10 | 0.427 |

- **The champion is level at about 6.6 single moves.** It is also weaker against shallow players than expected (0.64 where the agent had predicted above 0.85), and less weak against deep ones.
- **It misses simple tactics on positions it rarely meets.** It took a move that wins at once on only 47% of 194 such positions, and blocked a single immediate threat on 70% of 312.
- **The test of "forced win in k moves" did not measure depth.** The champion kept a forced win equally often for k from 2 to 9.

Training toward the player looking 8 ahead, with one look at play time (the champion alone scores 0.448 against that player):

| Training | Share of points against the player looking 8 ahead | Verdict |
|---|---|---|
| Copy every preference of the 12-move search | fell (from 0.47 to about 0.38 against the agent's own fast version of that player) | Worse |
| Learn only the proven wins and losses | 0.543 and 0.541 on one random start; 0.509 and 0.502 on the other | Level: better than the champion, not clearly above half |
| Add a part that predicts the next board | no gain (0.138 against 0.157, in small networks trained from nothing) | No help |

- **Why copying everything hurt** is the agent's guess, not shown: beyond its own horizon the search falls back on a crude estimate, which may be worse than the champion's own judgment.
- **Networks trained from nothing** on the search's moves played far below the champion (0.03 to 0.22 against the 8-move player), and more data and more width both helped.
- **How far it can get.** The agent's estimate, not a measurement: level with a player looking 8 to 10 single moves ahead by this method; a deeper teacher is the untested next step.

The coordinator's check, on the half of the openings the agent's check did not use, against the agent's fast 8-move player: champion 0.474; the four trained networks 0.511, 0.519, 0.493 and 0.522. That agrees in direction; the gain here (0.02 to 0.05) is smaller than on the agent's half (0.11) and close to the noise of about 0.04.

Declared outside hands: the 12-move search used as a teacher, the exact solver, the rules of the game, and the agent's choices of rounds and step size. All answers taught were exact results of the game. A first training run drew some game seeds outside the range the agent was given; they only chose which random games were played.

**So what.** On mastery: not yet. The network alone is level with a perfect player looking 6 to 7 single moves ahead, and one cheap change brought it level with 8. The useful lesson is what to teach: only what is true. Teaching the network the proven results of a deeper search helped; teaching it the search's guesses beyond its horizon hurt. That is the owner's rule that tasks must be true, seen from another side. The gap that stands out is breadth, not depth: the champion fails on easy positions it rarely meets, which matches [finding R7](#r7), where starting games from random moves helped. The world model tried here was a small add-on and gave nothing; practising inside a learned model, as in the Dreamer work, was not tried and remains the real test of the owner's hypothesis.

**Note added 16 December 2026, 09:30 UTC.** The project owner settled the meaning at 09:10 UTC: "I would like the agent to have parity with an agent that does perfect play looking 8 moves ahead." So the target is a share of points of 0.5, with no search, against the perfect player that looks 8 single moves ahead, as measured here. "8 of the network's own moves" was the coordinator's other reading and is dropped. Against that target: the champion alone is below it (0.448); the networks taught only proven results are level with it within noise (0.50 to 0.54 on the agent's games, 0.49 to 0.52 on the coordinator's check, noise about 0.04, two random starts). That is parity not yet confirmed. Round fourteen (agent `breadth`) is to confirm it on more random starts and more openings, then see how far past 8 the network can go.

**Records.** `exp-150` to `exp-155` (`exp-155` supported; `exp-150`, `exp-151`, `exp-153`, `exp-154` refuted; `exp-151b` inconclusive; `exp-152` partly supported); code in `growing_networks/work/lookahead/` (a fast exact solver in C, checked against the project's solver on 270 moves); registry of predictions `swarm/agents/lookahead/registry.md`; handoff `swarm/agents/lookahead/handoff.md`. Trained weights are on the machine's disk, not in git.

<a id="part-11"></a>
## Part 11. How we work

This part is about the project's own methods rather than about networks. The question is whether the way experiments are written down, checked and reported can be trusted. Three findings record what has gone wrong and what caught it: a mistake found by writing a rule as data, early numbers that were corrected, and the thinness of much of the evidence. None of them tests a conviction. Today the practice is that every headline number is rerun by the coordinator, the AI session that repeats one main result of each agent from random starts the agent did not use. Read [finding H2](#h2) first.

<a id="h1"></a>
### Finding H1. Writing a rule in the formal language catches mistakes: an ordering slip made up about 84% of the damage from plain training reported in round one.

| | |
|---|---|
| **When** | 12 December 2026, 03:06 UTC (the slip) and 11:56 UTC (the language fault); rounds two and three |
| **Outcome** | A fact about method |
| **How sure** | Fair, because two cases were caught, each by one agent's check. |

**Where the research stood.** Round one reported that training a new task on top of an old one made the network forget the old task. The formal language is a precise way to write a teaching rule as data so a program can run it.

**Hypothesis.** We expected that a rule written in exact terms would expose errors that loose prose or ad-hoc code hides.

**Experiment.** One agent's rules were rewritten as data and rerun on 20 fresh random starts. Separately, eight practice schedules were run both in the interpreter and in the separate harness of round two.

**Result.** With the slip fixed, plain training kept the old task at 1.000 in all 6 pairs (before: 0.83 to 0.86 in 3 pairs). Over five tasks in a row the mean kept was 0.989 (worst run 0.956) against 0.931 (worst 0.80). The schedules agreed on 7 of 8 at first; `slipped_first` agreed only 0.575 because the interpreter ran two practice rules in one step. After a fix, agreement was at least 39 of 40 sequences.

**So what.** Earlier comparisons of freezing (locking weights so learning cannot change them) with plain training overstated freezing's gain. See [finding A4](#a4).

**Records.** `gr011-slip-fix`, `l018-schedules-inside-the-interpreter`, `l019-schedules-inside-the-interpreter-with-else`.

<a id="h2"></a>
### Finding H2. Several early headline numbers were overstated and had to be corrected.

| | |
|---|---|
| **When** | 12 December 2026, 03:06 to 11:16 UTC; rounds two and three |
| **Outcome** | A fact about method |
| **How sure** | Solid, because each correction was reproduced by a later experiment. |

**Where the research stood.** By round three several numbers quoted in reports had been used in later reasoning.

**Hypothesis.** This was a check on whether earlier numbers survived rerunning.

**Experiment.** Each number was rerun or re-derived by another experiment.

**Result.** Plain training forgets less than first reported (0.989 kept against 0.931). The schedule's cost left out the cost of testing: with testing counted, the earlier numbers understated the work by 1.5 times when looking every 5 steps and 3.2 times when looking every step. The Connect Four champion's 0.705 was the best of 220 scores ([finding G1](#g1)).

**So what.** A reader of an early report would have been misled, and the later experiment caught each. Headline numbers are now rerun by the coordinator.

**Records.** `gr011`, `l016-schedules-with-work`, `exp-029`.

<a id="h3"></a>
### Finding H3. Much of the evidence is still thin.

| | |
|---|---|
| **When** | 12 December 2026, round three; time not recorded |
| **Outcome** | A fact about method |
| **How sure** | Fair. |

**Where the research stood.** After [finding H2](#h2) we asked how much evidence is solid.

**Hypothesis.** This was a measurement, not a test of a hypothesis: how many results rest on few runs.

**Experiment.** No experiment was run. The statement comes from reading the findings for their number of runs, ways of showing the tasks and agents who wrote the code.

**Result.** Many results rest on three to ten runs, one representation, and one agent's code.

**So what.** Each finding carries a rating (Solid, Fair or Thin), and later rounds added the coordinator's repeat.

**Records.** None.

<a id="p4"></a>
### Finding P4. An audit against the rule of no outside hands found that 20 of 85 findings break it when the network answers, that no compute figure in the project had ever been timed in running code, and that three of four main results did not carry over when rebuilt as one plain PyTorch program.

| | |
|---|---|
| **When** | 14 December 2026, about 00:28 UTC; round eleven |
| **Outcome** | A fact about method, and a "not yet" for conviction 1 in the strict form the owner's rule asks for |
| **How sure** | Fair on the rebuilt program (ten runs for each result, and the coordinator's repeat on three other random starts agreed). Fair to thin on the audit, which read each finding and the opening description of its code and searched the code for look-ups by task, and did not step through every line. |

**Where the research stood.** On 13 December the project owner set the rule of no outside hands. It has three parts. Part 1: when the network answers, it does everything itself, and nothing outside may look up which task is asked and then switch neurons, choose weights or pick an output. Part 2: every change while learning is made by a written rule that runs by itself, with its compute counted. Part 3: it runs as ordinary code in PyTorch or the like, and a saving counted on paper must also show when the code runs. Eighty-five findings had been written before anybody checked them against this rule. The coordinator's quick look had found [finding L5](#l5) in breach.

**Hypothesis.** We expected the main results to survive being rebuilt under the rule, since the ideas behind them (share neurons, choose what to practise, grow when stuck) do not need an outside hand. This rested on [finding M5](#m5), where a gate learned inside the network already met the rule.

**Experiment.** The agent `nohands` did two things. First, it read every finding and the code behind it and gave each a verdict on each part of the rule. Second, it wrote one PyTorch module and one training loop that meet the rule, and reran four main results in it. In that program the task arrives as an instruction on ordinary input neurons. A **gate** is a connection from an instruction neuron to a hidden neuron that multiplies the hidden neuron's output by 0 or 1, so a neuron is switched off only by another neuron. All tasks share the same answer neurons. Choosing the next task, practice, adding neurons, removing neurons and deciding that a task is learned are all rules inside the one loop. Neurons that are switched off are really skipped. The trained network was saved and loaded with the standard tools and gave identical answers. Cost was measured two ways: **by formula**, which adds up multiplications and additions as every earlier finding did, and **in seconds**, which is processor time measured while the code runs.

**Result.**

The audit:

| Verdict on Part 1 (the network answers by itself) | Findings, of 85 |
|---|---|
| Met | 37 |
| Broken | 20 |
| Met only if a bare task number counts as an instruction | 25 |
| Could not tell | 3 |

- **The common break** is one set of answer neurons for each task, picked by the program from the task's name or number. The task-ladder findings ([B4](#b4), [J7](#j7), [L4](#l4), [M4](#m4)), the reuse findings ([M6](#m6), [N2](#n2), [N4](#n4)) and the chooser of [finding K3](#k3) all do this. The rules of the three core ideas (choose the next task, go back only to what slipped, add a neuron when stuck) are not what breaks the rule; the answer neurons and the way of counting are.
- **The worst case is [finding L5](#l5)**: a table of on-or-off settings looked up by task number, closed by an outside program, with a saving that was counted and never run.
- **No compute figure before this round was timed.** Every one is a formula. "A silent neuron costs nothing" ([finding K4](#k4)) was true on paper while the code still did the arithmetic.

The four results rebuilt in the one program, ten runs each. A ratio is the shared network's cost divided by the cost of separate networks, one per task; below 1 is good.

| Result rebuilt | The original figure | In the one program | Did it carry over? |
|---|---|---|---|
| 32 unrelated true-or-false tasks kept on one network ([finding J4](#j4)) | All 32 tasks kept on 10 of 10 runs | All 32 kept on 7 of 10 runs (worse). Teaching cost 639 times separate networks by formula and 16 times in seconds (both bad) | No |
| The four bracket tasks on one network ([findings K1](#k1), [N4](#n4), [O1](#o1)) | 0.71 to 0.85 (K1); 2.0 to 2.64 (N4, O1) | All four tasks right on 10 of 10 runs (good). Teaching cost 8.8 times by formula and 2.1 times in seconds (bad). Answering cost 5.5 times (bad). Stored numbers 1.19 times | The tasks are kept. The cheaper teaching of K1 is not seen |
| A network grown from one neuron answers held-back sums ([finding M2](#m2)) | 35% to 46% of held-back sums right; a large network 3% to 5% | With each number given as one value: 93% right with 3 neurons, but a fixed 64-neuron network also got 90%. With each digit on its own input: 0% for both | In direction only. "A large network only memorises" was not seen here |
| Switched-off neurons as a real saving ([finding L5](#l5)) | 4% of neurons left on | With a cost on open gates, 0 of 10 runs learned every task (bad). With no cost, 39% of neurons stay on, and skipping them took 1.14 times the seconds of computing everything (no saving) | No, in this design |

The coordinator ran the bracket test on three other random starts: all four tasks right each time, with teaching 5.9, 8.6 and 6.2 times separate networks by formula, which agrees.

Three things must be read with this table.

1. **The formula and the stopwatch disagree, by up to forty times.** The separate networks here are so small that the time to call the code swamps the arithmetic, so the stopwatch understates the gap and the formula overstates it. Neither is the true ratio at this size.
2. **The program is one first design, tuned on two random starts.** It has no rule for deciding when to share, which is what made sharing level or cheaper in [finding O1](#o1) and [finding P1](#p1). A worse number here means the claim does not carry over by itself, not that the claim is false.
3. **Another design in the same round did better on the last row.** In [finding P3](#p3), gates computed by neurons from a written instruction, with a cost on open gates that starts only once a task is right, kept every task and left 6% of neurons on. So switching off neurons from inside the network can be done; this program's way of doing it failed.

**So what.** The project's numbers on sharing so far are counts by formula, mostly with answer neurons picked by the program. From now on a result on sharing should state which parts of the rule it meets, give seconds as well as the formula count, and say whether the comparison networks were given the same rules. The agent wrote a ten-question check for this, now in section 0 of `wiki/Formal definitions.md`. The next step for conviction 1 is to put the pieces that worked in this round into the one program: the test of when to share ([finding P1](#p1)), the learner that runs its own practice ([finding P2](#p2)) and the gates of [finding P3](#p3). Nine grey areas need a ruling from the project owner; the first three decide whether 25 findings count as meeting the rule. They are listed in `swarm/agents/nohands/handoff.md`, section 4.

**Records.** `nh001` to `nh004` (`nh001` and `nh004` are recorded as refuted, `nh002` and `nh003` as supported); the program is `growing_networks/work/nohands/onenet.py`; the audit, one row for each finding, is `swarm/agents/nohands/audit.md`; handoff `swarm/agents/nohands/handoff.md`.

<a id="r1"></a>
### Finding R1. On real hardware our way of switching neurons off costs about twice the time of not switching at all at our present sizes, and starts to pay only from a width of about 256 neurons; what is costly is how we coded it, not the idea.

| | |
|---|---|
| **When** | 16 December 2026, about 02:30 UTC; round thirteen |
| **Outcome** | A measurement, with a design. It bears on how every compute figure in this document should be read |
| **How sure** | Good on the timings on this machine: ten random starts for each layer timing, five trained networks, and the coordinator's check on another random start agreed. Thin on graphics processors: none was available, so those figures are estimates from these timings and from six papers read at the level of their summaries. |

**Where the research stood.** The project owner asked on 16 December 2026: "GPUs are optimized for matrix multiplies. Everything we're doing deviates from matrix multiplies. What do we give up? What do we gain? How much less efficient are we in what we are proposing?" What we do that is not one plain multiplication of matrices: networks that grow a neuron at a time; **gates**, which switch a neuron on or off for a task, so that each task runs its own small set of neurons; training steps that use curvature ([finding Q5](#q5)); and many small networks in place of one large one. [Finding P4](#p4) had already found that on tiny networks skipping switched-off neurons was no faster than computing them. Compute in this project has mostly been counted by formula.

**Hypothesis.** We expected skipping switched-off neurons to cost more than it saves at our sizes and to pay at large sizes, and wanted the size at which it turns.

**Experiment.** The agent `hardware` timed, on one processor core of this machine, each kind of operation against one plain multiplication of the same layer, at widths from 16 to 4,096 neurons and with 5% to 25% of neurons switched on. It then took the one program that meets the rule of no outside hands ([finding Q3](#q3)), trained it on the 16-task ladder five times, and timed three ways of answering: as the program is coded (pick out the switched-on neurons for each question set); computing every neuron and multiplying the switched-off ones by zero; and a compact copy for each task holding only that task's neurons. It also timed growing a network, calling many small networks, and one step of the curvature method.

**Result.**

Time for one layer, as a share of one plain multiplication of the whole layer (below 1 is faster than not skipping at all):

| Width of the layer, share of neurons on | Pick out the switched-on neurons, as we code it | Switched-on neurons stored side by side | Compute all, multiply the rest by zero |
|---|---|---|---|
| 64 neurons, 10% on | 1.52 (slower) | 1.08 | 1.40 |
| 128 neurons, 10% on | 0.99 (no gain) | 0.69 (faster) | 1.25 |
| 512 neurons, 10% on | 0.41 (faster) | 0.24 | 1.04 |
| 4,096 neurons, 5% on | 0.11 (much faster) | 0.06 | 1.03 |

On the trained network of about 90 hidden neurons, answering all 16 tasks:

| Way of answering | Time | Against computing every neuron |
|---|---|---|
| As the program is coded | 2.18 thousandths of a second | 1.9 times slower (bad) |
| Compute every neuron, multiply the switched-off ones by zero | 1.13 | 1 |
| A compact copy for each task | 0.52 | 0.46 (good) |

- **At our size the arithmetic is not the cost.** About three quarters of a compact answer is the time to call the code, not the multiplications.
- **The gate itself is cheap; storing and re-reading it is not.** 43% of the numbers the trained network stores only say which neurons are on for which instruction, and working that out again for each set of questions adds 41% to the time. Kept as one bit for each neuron, it would cost almost nothing.
- **The curvature step is very costly in seconds.** In the form used in [finding Q5](#q5) one step took about 2,700 times an ordinary step; written another way, about 96 times. It saves exposures, not time.
- **One shared network beats many small ones when the questions are batched.** Sixteen small networks called one by one took 6.6 times as long as one batched multiplication.
- **Growing is cheap if spare room is kept.** Copying the arrays at each new neuron cost 1.1 times as much at 400 neurons and 2.8 times at 4,000.
- **Graphics processors (an estimate, not a measurement).** At our sizes nothing would be gained: the chip would sit idle between calls. For a wide network whose switched-on neurons sit in blocks, the agent expects a gain of 3 to 8 times over computing every neuron. Published work on routing inputs to "experts" reports that such block layouts run near the speed of plain multiplication.

The coordinator's check on another random start: 0.99 at width 128 and 0.11 at width 4,096 for picking out switched-on neurons; a compact copy 0.49 times, and the program as coded 1.75 times, computing every neuron. These agree.

**So what.** The answer to the owner's question has three parts. What we give up today: about a factor of two in answering time, and it comes from how the program is written, not from gating. What we gain, once networks are a few hundred neurons wide and a task's neurons are kept together: answering in a tenth to a quarter of the time. What to change: give neurons to tasks in blocks; keep spare room when growing; keep the gate as one bit for each neuron; batch tasks together; and make a compact copy of a task once it is learned. Until then, "a switched-off neuron costs nothing" is true on paper only, and every compute figure counted by formula should say which layout it assumes. Three of the changes would be outside hands as the agent sketched them (the compact copy, the kept gate, the grouping in blocks); each needs to become a written rule inside the learner.

**Records.** `hw01` to `hw03` (`hw02` supported; `hw01` and `hw03` refuted in part, where the agent's guesses of the turning sizes were off); code and tables in `growing_networks/work/hardware/` (`check.py` is a two-minute check); handoff `swarm/agents/hardware/handoff.md`, whose section 5 is the design.

<a id="r4"></a>
### Finding R4. Six older headline findings were rebuilt in the one program that meets the rule of no outside hands: none held in full, the two that said one network is cheaper to teach than separate networks did not hold at all, and the other four held in part.

| | |
|---|---|
| **When** | 16 December 2026, about 03:25 UTC; round thirteen |
| **Outcome** | A correction to the milestone, the third; a fact about method. Not yet for conviction 1 in compute and in memory, under the rule |
| **How sure** | Good that one network costs more to teach than separate networks in this program: more on 90 of 90 runs across three comparisons, and on the coordinator's five other random starts. Fair on the four partial verdicts, because the rebuilt learner and some tasks differ from the originals. |

**Where the research stood.** The project owner asked on 16 December 2026 to "continue to be paranoid and revisit what we think was true." The audit of [finding P4](#p4) had found that many early results rested on answer neurons picked by the program and on compute counted by formula. Round twelve produced one PyTorch program that meets the rule of no outside hands on nine of its ten questions ([finding Q3](#q3)): the task reaches the network only as a sentence on input neurons, all tasks answer on the same answer neurons, and every decision is a rule in the loop. The convictions table still read "shown" for one network being cheaper to teach than separate networks of a fixed, tuned size (0.62 to 0.85 times; [finding K1](#k1), [finding L4](#l4), [finding M4](#m4)), and "shown" for one network storing about a third of the numbers.

**Hypothesis.** We expected the headline findings to hold in direction when rebuilt under the rule, with smaller sizes of effect.

**Experiment.** The agent `recheck` chose six findings that other results lean on, wrote down for each what it claimed and what would count as holding, and rebuilt each in the one program with ten or more random starts, timing in seconds as well as counting by formula. For the two findings on cost it added the fairest comparison it could: separate networks of a fixed size tuned for each task, and the one network also given a tuned fixed size. The **learning compute ratio** is the compute to teach one shared network divided by the compute to teach separate networks, one for each task; below 1 means the shared network was cheaper. The **memory ratio** is the same for stored numbers.

**Result.**

| Finding rebuilt | What it claimed | In the one program | Verdict |
|---|---|---|---|
| [K1](#k1): four bracket tasks on one network | Learning compute ratio 0.71 to 0.85; memory ratio 0.25 | Every task learned. Learning compute ratio 1.3 to 1.5 in seconds and 6.7 to 8.2 by formula; below 1 on 0 of 40 runs. Memory ratio 1.6 to 2.1. With both sides tuned to a fixed size: 9 to 15 by formula, below 1 on 0 of 20 runs | Does not hold |
| [L4](#l4): the 16-task ladder on one network | Learning compute ratio about 0.85 | 1.65 in seconds, 22.8 by formula; below 1 on 0 of 10 runs. Both sides tuned: 47 to 66 by formula | Does not hold |
| [K3](#k3): a learner that chooses its next task | Less compute than a fixed order, mostly from skipping tasks already learned | By formula 0.83 times the fixed order (cheaper on 9 of 10 runs) and 0.69 times a random order. In seconds 1.16 times. No task was ever already right when its turn came, so skipping was not the source | Holds in part |
| [E1](#e1): go back only to a task that slipped | As many tasks learned as practising everything, for about a fifth of the compute | As many tasks learned (0.850 of tasks right against 0.844). Compute 0.49 times, not a fifth. Never going back left 0.20 of tasks right | Holds in part |
| [C2](#c2): add a neuron when stuck, then remove what is idle | Learns what a fixed small network cannot; ends at the smallest network | Growth holds: 20 of 20 runs against 0 of 20 for a fixed single neuron. Removal reached the smallest size on only 40% of runs, and cost 7 to 36 times the compute of growing | Holds in part |
| [M2](#m2): small grown networks answer held-back sums | Held-back accuracy about 0.3 higher than a large network | Direction holds: 0.43 against 0.21 to 0.24. The gain is 0.155, with 5 to 8 neurons and not 2 to 3. A person's rule of symmetry scores 0.90 on the same test, so the rule of addition was not found | Holds in part |

- **Why the cost findings fail here.** The original count charged the shared network only for the inputs and the answer neurons of the task in hand. The running program computes every input and every answer neuron, as the rule of no outside hands requires. The label for all six, in the owner's two kinds: **the agent made an assumption that does not hold, and more investigation is needed.** No check showed an original number false under its original conditions, so none is labelled "the agent was wrong".
- **What did survive.** Every task is learned. Teaching in a bad order costs more (the hardest bracket task first cost 1.31 times the easy-to-hard order). Going back only to what slipped loses nothing. Growing when stuck learns what a fixed small network cannot.
- **Seconds and formula disagree again.** The same runs give 1.3 to 1.65 in seconds and 6.7 to 61 by formula. On tiny networks the time to call the code hides much of the arithmetic ([finding R1](#r1)).

The coordinator ran the first rebuild on five other random starts: every task learned; learning compute ratio 6.8 to 10.7 by formula and 1.23 to 1.63 in seconds; memory ratio 1.5 to 1.85. That agrees.

Declared outside hands: the program names the tasks on offer and says when one starts, which the owner allows for now. Every task taught was true.

**So what.** Under the owner's rule, with an honest count, one network is not yet cheaper to teach than separate networks on any comparison we have, and it does not yet store fewer numbers. The convictions table now says so. This is the third correction to the milestone, and like the first two it came from making the comparison fairer. It is "not yet", with the obstacle named: a shared network pays for every input and every answer neuron on every question, and nearly half of what it stores only records which neurons are on ([finding R1](#r1)). The results of this round that point forward are narrower and firmer: a later task that reads an earlier answer is learned in a fifth to a third of the exposures where that answer is a step of its own ([finding R2](#r2)), and sharing by a quick test was the one design that came out ahead before ([finding P1](#p1)); neither has yet been rebuilt in this program.

**Records.** `rc01` to `rc09` (six supported the agent's predictions of the rebuilds; `rc05`, `rc06`, `rc09` refuted); code and every table in `growing_networks/work/recheck/` (`tables.md`); handoff `swarm/agents/recheck/handoff.md`, whose section 8 is a two-minute check.
