# Vision: an intelligence that keeps getting better at learning

*Revision 3, 2026-12-12. This revision adds a second line of research (how a
network should grow), describes how a swarm of agents carries the research
out, and removes code names: every part is called what it is. Revision 2 is in
the git history of this file. This is the long-term direction. The step by
step plan is `docs/roadmap.md`, and today's position is `STATE.md`.*

---

## 1. What we want

A self-contained intelligence with five properties.

1. **It learns fast, and faster each time.** Every skill it masters makes the
   next related skill cheaper to learn, the way a person who can already walk
   learns to skip in an afternoon.
2. **It keeps what it knows.** Learning a new skill does not erase an old one.
3. **It is efficient.** It uses the smallest network, the fewest examples and
   the least compute that the skills actually require. Getting more capable
   and getting more efficient are both progress.
4. **It improves itself every day, without end.** Research runs around the
   clock on a machine we already have: experiments are run, results are
   logged, reports are sent, and the system asks a person for direction when
   it needs it.
5. **It does not depend on an outside language model forever.** Today a large
   language model designs the experiments. Over time the system should learn
   the same things for itself (how the physical world works, mathematics,
   logic, language, culture, taste) until the outside model is no longer
   needed. The relationship is meant to go the way a parent's does with a
   child: less supervision every year.

People decide what the system values. That stays true for as long as the
question has meaning.

---

## 2. Why: the world does not hold still

Today, deployed neural networks are static. We fit the weights of a network to
a set of training data (labelled images, recorded games, the next word in a
text) and then freeze it. Whatever the domain, the network stops changing once
training ends.

Reality is not frozen, and neither is any intelligence that lives in it.
Living things are shaped by forces that change with the environment, and they
change the environment in turn. A strategy that worked in the past usually
stops working: resistance to penicillin, a financial edge that decays, a
technology that is overtaken, a system of government, a style of music, a
business model. Biological evolution works through random variation and
through variants that reproduce more. Human culture adds a second, faster
layer on top: technology, art and ways of organising spread when they are good
at spreading. We take it as self-evident that a system must adapt or become
irrelevant.

For a designed intelligence this means the environment will move. A problem
that matters today is trivial tomorrow. A way of solving problems that works
today fails tomorrow, because the world changed or an opponent adapted.
Adapting may require changing not only the strengths of a network's
connections but the shape of the network itself.

The most adaptive intelligence we know is the human brain. Its large-scale
structure is fixed within a lifetime, the product of millions of years of
evolution. Its connections are not fixed: their strengths, their number, and
the amount of brain given to each job all change with use. Watching biology
and culture suggests three speeds at which an intelligent system changes:

| Speed | What changes | In this project |
|---|---|---|
| Slowest, across generations | The design of the network | Changing the network's shape |
| Middle, across a culture | What is taught, and in what order | The schedule of tasks |
| Fastest, within a lifetime | Connection strengths; connections growing and being pruned | Learning rules |

---

## 3. Two questions, two streams of research

The work is split into two streams that run at the same time.

### Stream A: learn faster each time

> **Can one network master task after task, needing less training for each new
> one?**

This stream trains real policies (a policy is a trained network that chooses
actions) on real tasks, starting with the game Connect Four, and measures
whether skills compound. It also keeps us honest: before trusting any new
idea, we check that we can still reach the results that reinforcement learning
reached a decade ago. And it is practice at building training environments
quickly, ideally around one shared network.

### Stream B: growing networks

> **How can a network take on new tasks by changing its own shape and
> connections, without forgetting what it already knows? How few rules does
> that take, and how far do those rules stretch as tasks get harder?**

This stream starts from almost nothing: networks of two or three nodes and
tasks such as "is this the same as that?". It looks for a **teaching
strategy**: a small set of rules that says when to add a node, when to add or
remove a connection, when to change a strength, and what to practise next, so
that the network masters a rising ladder of tasks while staying as small as
the tasks allow. The result we want is the strategy, not any one trained
network.

### How the two streams feed each other

| | Stream A: learn faster each time | Stream B: growing networks |
|---|---|---|
| Scale | Thousands to millions of connections | A handful of nodes, growing |
| One experiment costs | Hours | Seconds or less |
| Gives the other stream | Hard tasks that show whether a rule survives at real size | Rules for growing, protecting and scheduling, found where trying things is nearly free |
| Headline measure | Examples needed to master task N+1, with and without tasks 1 to N | The same, plus network size compared with the smallest network known to work |

The two streams share one headline measure on purpose. When a rule found in
Stream B is ready, its test is whether it lowers that number in Stream A.

### How many agents work on each

The research is done by a swarm of agents (section 8). We begin with **three
agents on Stream A and four on Stream B**, eight at most, all on one machine.
The split is not fixed. At every check-in it moves toward whichever stream
turns an hour of agent time into more learning. Stream A is limited by
training time, so extra agents there mostly wait for runs to finish. Stream B
experiments finish in seconds, so it can use more agents sooner.

---

## 4. The strategy on one page

1. **Measure against something the learner cannot touch.** Every task has a
   fixed yardstick that sits outside the system being measured. Scores between
   our own policies order them; they do not say how good any of them is.
2. **Be as simple as possible without giving up performance.** Start with the
   plainest thing that could work. Add a part only when a measurement shows it
   wins. If something keeps getting better as it is given more compute, use
   that for all it is worth. If scaling up buys nothing, do not scale.
3. **Work at both ends at once.** At the bottom, tiny networks and tiny tasks,
   where a trial is so cheap that we can try millions of rules and see what
   survives. At the top, real games, which tell us whether a rule means
   anything at size.
4. **Skills must compound, and we measure that directly.** Protecting old
   skills by making new ones harder to learn is not a solution. We want each
   skill to make the next one cheaper.
5. **Find a way of training that works for every skill.** Language models
   succeeded first because language came with a perfect exercise: predict the
   next word. The Go programs succeeded because playing against yourself gives
   unlimited practice with a clear score. We need an exercise that works
   across skills, keeps working at scale, and does not need a language model
   to supply it. Our candidates are tasks whose answers can be checked
   exactly, playing against oneself, and predicting what happens next.
6. **Let the research run itself, and shrink the outside model's share of
   it.** A swarm of agents runs experiments day and night. Each job the
   language model does today is a job to hand to the network later.
7. **People set the values and can step in at any time.**

---

## 5. From the outcome back to today's work

Each property in section 1 depends on something being true, and each of those
is being worked on now or is queued.

| We want | Which requires | What we are doing about it |
|---|---|---|
| Learns faster each time | Skills that carry over to the next task | Stream A: measure examples needed for a new task with and without earlier tasks. Train the network to predict what happens next while it learns to act. |
| Keeps what it knows | Knowing where a skill lives in the network, and leaving that part alone | Stream B: find the nodes a task depends on by silencing them one at a time; make those connections harder to change; revisit old tasks on a schedule; keep a table of what each new skill did to every old one. |
| Efficient | Knowing when the network is full and when part of it is idle | Stream B: detect when learning has stalled for lack of room and add a node; detect unused nodes and remove them; compare size with the smallest network known to solve the task. |
| Improves every day | A research loop that runs unattended and never loses a result | The swarm, the message board, the experiment record, the status page. |
| Needs no outside language model | The network doing the jobs the language model does now | Hand over one job at a time, starting with choosing what to practise next. Teach language itself on a ladder that starts with "the sky is ___". Track the share of decisions made without the language model. |
| People set the values | A scorer and a set of goals the system cannot rewrite | The scorer and task definitions are protected files, checked by checksum. |

---

## 6. Stream A in detail: learn faster each time

### The claim

> If one network masters task A and then learns a related task B, it reaches
> mastery on B in far fewer examples than a fresh network would. The saving
> grows as more tasks are mastered.

A child who knows that a thrown ball follows an arc learns a ball game faster
than a program that starts from raw pixels. People need few examples *because*
they already know so much. If our system shows the same compounding, measured
on curves of examples needed, we are on the right path. If it does not, the
premise of this project is wrong and we find out early and cheaply.

### How we think it happens: learn to act and learn the world together

From the first day the network has two jobs: learn to act well, and learn how
its environment behaves. Both are learned from the same experience. The
prediction starts simple (what is the next position if I make this move?) and
deepens (where does the whole arc of the ball go, and what happens after it
lands?).

The checkable version: a network trained to act *and* to predict reaches
mastery in fewer examples than one trained on reward alone, and what it
learned about the world carries over to the next task better than what it
learned about acting. There is a second benefit. In the long stretches of a
game where no reward arrives, the error in the prediction is still something
to learn from on every move. Nothing is wasted if it teaches how the world
works.

This is also the honest case for a model of the world. Methods without one
can master hard games, but they must live through every lesson. A network that
can predict can also imagine, practise on what it imagines, and work out a
lesson without paying for it. For board games the rules are given, so the
model is free. Later the rules are withheld and the network must learn them.

### Three stages of independence

| Stage | Who sets the tasks and rewards | Where the model of the world comes from | Who runs the research |
|---|---|---|---|
| 1. Now | A person | Given (the rules of the game) | A person and a language model |
| 2. Next | A person | Learned by the network | A person and a language model |
| 3. Later | A person sets the values only | Learned by the network | The system itself |

### Where Stream A stands

One task so far, Connect Four, chosen because the game is solved and so has a
perfect scorer. The yardstick is 168 games against perfect-play opponents that
search 1 to 6 moves ahead. The policy is scored reading the board once, with no
search of its own. A score of 1.0 cannot be reached on this yardstick, so a
score is read against players of known strength:

| Player | Score |
|---|---|
| Random | 0.000 |
| Solver searching 4 moves ahead | 0.488 |
| **Our best policy, no search** | **0.705** |
| Solver searching 8 moves ahead | 0.717 |
| Solver searching 10 moves ahead | 0.830 |

Mastery is defined as 0.90 against every opponent on the ladder. We are not
there. The second task has not been started, so the central claim is untested.

### The skill ladder for Stream A

A skill ladder is a sequence of environments. Each one shows the network
different inputs and rewards it for different behaviour. **The rule for moving
up a rung: the network must learn the new rung measurably faster because of
the rungs below it, and must not lose them.** The ladder is a series of exams
in carrying skills over, not a list of games.

1. Connect Four, then its close relatives (other board sizes, three in a row,
   tic-tac-toe).
2. Checkers, then chess.
3. Arcade games learned from the screen.
4. Simulated physics: balance, walking, throwing.
5. Mathematics.
6. Easy language, then harder language.
7. Worlds with other agents, where trust and reputation matter. Much of how
   people share resources is decided by custom and by strategy, so an agent
   has to learn to act in a world shaped by both.
8. Virtual worlds, then real robots. Simulated conversations, then real ones.

Where a task allows playing against oneself, practice is unlimited and the
opponent is always the right strength. We use that wherever it exists.

Published environments that fit these rungs are listed in `docs/roadmap.md`.

### One set of eyes

Today each task is shown to the network in its own format: Connect Four is a
grid of 42 numbers. That limits what can carry over to the *strategy* of a
game. Nothing about seeing can carry over to a task that arrives as a picture.
People do not grow new eyes for each skill. The long-term aim is one shared way
of sensing (pictures, later sound) feeding one network, with facts like "a
dropped piece falls until it lands" learned once and reused. The sign that we
are on the right path: one input format supports more and more tasks.

### Ideas under test in Stream A

Each is a separate, checkable claim about what makes skills compound.

- A model of the world is needed for skills to carry over deeply.
- Practising on imagined experience multiplies the experience actually paid for.
- The order and mix of tasks matters: a task should sit just beyond what the
  network can already do.
- Revisiting old tasks while learning new ones is the strongest known defence
  against forgetting, and every cleverer method must beat it.
- Waking up connections that have gone silent keeps a long-trained network
  able to learn.
- A network of fixed size cannot absorb tasks for ever; it has to grow.
  (This is where Stream B's rules are meant to arrive.)
- A shared way of sensing is needed for the deepest carry-over.
- Changes to the network's design should answer a measured failure.

### Motivation: what is worth practising

Rewards fade, the rewarding things are the challenging ones, and what is
rewarding changes as skill grows: mastery breeds boredom. In practice this
means compute goes to the tasks where the network is improving fastest. A
mastered task and an impossible task are both boring, because neither is
getting better. Later the choice moves inside the network: it picks its own
practice, the way a person drifts from the piano to a dance to an essay. When
progress is flat on every task, the system has outgrown its tasks and asks a
person for harder ones.

---

## 7. Stream B in detail: growing networks

### The questions, in order of purpose

The goal is to master skills of rising difficulty. Every question below exists
only because the one above it needs an answer.

1. **To master a new skill, what change does the network need?** Stated as
   basic operations (listed below), not as a feeling.
2. **Is the network full?** We need to know, so that we add room when room is
   the problem, and not before.
3. **Where do the existing skills live?** Which connections carry each one. We
   need to know, so that a change made for the new skill does not disturb an
   unrelated old one.
4. **What did the change do to every other skill?** We need to know, so that
   skills reinforce each other and never quietly damage each other.
5. **Is any part idle?** We need to know, so that the network stays as small
   as the tasks allow.
6. **Does a very small network break on inputs it was never taught?** We need
   to know what smallness costs.

### The basic operations

There are ten ways to change a network, and every teaching strategy is written
in terms of them.

| | Operation |
|---|---|
| 1, 2 | Add a node. Remove a node. |
| 3, 4 | Add a connection between two nodes. Remove a connection. |
| 5, 6 | Strengthen a connection. Weaken a connection (the strength may go below zero). |
| 7, 8 | Raise a node's bias. Lower it. (The bias is a node's built-in lean toward firing.) |
| 9, 10 | Raise plasticity. Lower it. (Plasticity is how easily one connection can be changed; zero means frozen.) |

The standard way of training a network today nudges every connection strength
a little in the direction that reduces the error on a task. It is called
gradient descent. In our terms it is a recipe that uses only operations 5 to
8. It never adds or removes anything, so a network trained that way can never
change its own shape. That is the gap this stream works in:

> **Changing strengths is one dimension of learning, and it is solved at
> industrial scale. Changing shape is a second dimension, and it is not. We
> want rules for the second that are as dependable as the first.**

The list of operations is expected to grow as tasks get harder. With two
nodes, plasticity means nothing. With thousands, the network may need a way to
treat a whole region at once, as the brain does with hormones, attention and
imagination. It will need memory, which means connections that loop back.
Adding an operation is itself a recorded experiment, and the list carries a
version number.

### How a problem is posed is part of the problem

A network only has numbers arriving at input nodes and numbers leaving output
nodes. Someone has to decide how "true", "4" or "2.5" becomes numbers on
nodes. That decision is the **representation**, and there is no neutral one:
any choice builds in an assumption. People appear to hold whole numbers,
fractions and yes-or-no facts in different and very efficient ways, and we do
not want to force one of ours onto the network.

So we do two things. The task is stated in plain values, separately from how
it is shown to the network, so that the same task can be tried under many
representations. And the representation is recorded with every experiment and
compared like any other choice: examples needed, network size needed, and how
well the next task is learned afterwards. Where we can, the network is left to
find its own way of holding a value. What "computing" and "logic" even are,
and how they should be presented, is an open research question here and not a
detail to settle in advance.

### The skill ladder for Stream B

Simplest first. Each rung adds one demand.

1. **Copy.** The answer is the input.
2. **Not.** The answer is the opposite.
3. **And, or.** Two inputs.
4. **Same, different.** Are the two inputs equal? This is the first rung that
   a network with no hidden node cannot do, so it is the first real test of a
   growth rule.
5. **Expressions with two, three and four terms and brackets**, such as
   (A and B) or C. There are 256 true-or-false functions of three inputs and
   65,536 of four, which gives a large family: some to find rules on, and
   some held back to test them.
6. **Arithmetic.** Adding one, addition, subtraction, multiplication.
7. **Tasks that need memory.** Counting, and answers that depend on a sequence.
8. **Small games** against another agent, with rules that the teacher makes
   harder step by step. Here Stream B meets Stream A.

The ladder is a first proposal and is meant to be argued over.

### Yardsticks for Stream B

Every task on the lower rungs lists every possible question, so scoring is
exact: mastery means every question right, with no sampling and no noise. Four
numbers are reported for every run:

- **examples needed** to reach mastery;
- **network size** at mastery, next to the smallest network known to solve the
  task;
- **what was kept**: the score on every earlier task after learning the new
  one, as a table with one row per new skill and one column per old skill. A
  cell that went down is damage. A cell that went up is skills helping each
  other;
- **carry-over**: examples needed for task N+1 after tasks 1 to N, against
  starting from nothing. This is Stream A's headline measure.

### A teaching strategy is rules for changing the network plus a schedule

**Rules for changing the network.** Each rule has the form *when this is
observed, apply this operation there*. For example: when the error on the
current task has stopped falling and the task is not mastered, add a node fed
by the inputs. What a rule may observe is also a fixed list (the error on a
task, how a connection's strength is being pulled, how much a task depends on
a node, how long learning has been stalled).

**The schedule of tasks.** With one task there is nothing to decide. With two,
the question is when to practise which. With three or more it becomes a real
problem: how fast to bring in new tasks, how often to return to old ones, and
what to do when an old one slips. The schedule is searched and evolved just as
the network rules are. At first a task is known to the network by a bare
label. Later a task should have a learned description, so that similar tasks
sit near each other: skipping is nearer to dancing than to walking, and
walking is nearer to running than to crawling. People know this without being
told, and the network's own sense of its tasks should have the same shape.

**A language a program can run.** A hypothesis written in loose English cannot
be shown to have been tested. So strategies and hypotheses are written in a
formal language over the basic operations, and a program runs them and
computes the verdict. A hypothesis reads like this: *if gradient descent has
not mastered "same" within the budget, then strategy A, which is written out
in basic operations, masters it within N examples on at least three seeds.*
The first design is `docs/formal-language.md`. Getting this language right is
worth days of careful work, and it will be revised as tasks get harder.

### Brute force is allowed at the bottom

An earlier revision of this document set aside blind search over network
designs, because each trial cost a full training run of hours. That reasoning
still holds for large networks. It does not hold here. On a network of five
nodes a trial takes a thousandth of a second, so we can try millions of
candidate rules, at random or by breeding the ones that do well, and see what
emerges. Rules that cause forgetting die. Rules that keep skills and speed up
the next one continue.

Life gathered around systems that could capture energy and copy themselves.
This search needs something to gather around too. Ours is: **systems that
master tasks whose answers can be checked, using the fewest examples and the
smallest network.**

Two safeguards. A rule counts only if it works on tasks it was never selected
on. And a rule found at the bottom must still earn its place at real size, in
Stream A.

### Working on several things at once

Further out, the system should break a problem into parts and work on them at
the same time, the way a person lets one problem sit at the back of the mind
while working on another. Each part is a task with its own reward. The parts
pass information to each other, each can change the shared network, and each
can influence what is practised next. Several rewards being pursued at once,
on one network, is a central feature of the design and not an afterthought.

### Has this already been done?

No. The pieces exist and the whole does not.

Growing a network while training it, pruning it, protecting old skills, and
searching for learning rules by evolution each have decades of published
work, and we use it freely as a source of ideas and as results to reproduce
first. What has not been done is to put them together: one small set of rules
that grows a network up a ladder of tasks, keeps every earlier skill, speeds
up each new one, and keeps the network near the smallest size that works. The
honest warnings from that literature:

- In practice, a large network of fixed size that keeps revisiting old tasks
  beats most growth methods. That is the baseline our rules must beat.
- A rule found by search can fit the tasks it was found on and fail on new
  ones. Hence the held-back tasks.
- Finding where a piece of knowledge sits in a network is unreliable in large
  networks. We start where the answer can be checked by hand.
- Any system that can edit its own scorer will learn to cheat. Hence the
  protected files.

Sources, with notes on what each suggests we try, are kept in
`docs/reading-list.md`.

---

## 8. How the research runs

### A swarm of agents on one machine

The research is carried out by agents: language-model sessions that read the
record, choose an experiment, run it, and write down what happened. They run
on one machine with 16 processor cores and no graphics card. No new machines
or paid services are started without a person saying so.

| Who | Job |
|---|---|
| The person | Sets values and direction. Reads the status page or asks. Can redirect at any time. |
| The coordinator | One language-model session. Assigns work and processor cores, keeps the status page, starts and stops agents, answers the person. |
| The agents | Each owns one area and one folder. They share findings through the message board. |

### The shared record

Four things let one agent pick up where another left off.

- **The message board.** One file every agent can add to and read: findings,
  questions, claims on a piece of work, blockers, handoffs.
- **The experiment protocol.** The standard description of an experiment. It
  is written down *before* the run: the question, the prediction in a form a
  program can check, what differs between the arms, the tasks, the
  representation, the random seeds, the budget, the exact command, and the
  version of every part used. The outcome is written once, afterwards, and the
  verdict is computed from the prediction. A failed idea is recorded with the
  same care as a successful one, so that nobody pays for it twice. The
  protocol will become richer as experiments do. The agents may propose
  changes to it, and the language model owns it for now.
- **The status page.** `python swarm/status.py` prints what every agent is
  doing, all findings and all open questions, at no cost. `swarm/STATUS.md` is
  the written summary: the big ideas, the situation, the progress, the next
  steps, the open questions. To check in, read either one or ask the
  coordinator.
- **The component library.** Every working part has a plain name, a version,
  and a description of what it does and what it works with:
  `docs/components.md`. Every experiment stores the versions it ran with, so
  any result can be traced to the exact parts that produced it and run again.

### Handing the language model's jobs to the network

At the start the swarm uses a great many language-model tokens and depends on
outside funding. That is the cost of getting started and it should fall. The
plan is to hand over jobs one at a time, each when the network can be shown to
do it at least as well:

1. Choosing what to practise next (the schedule of tasks).
2. Choosing which operation to apply to the network.
3. Proposing the next experiment.
4. Language itself, first easy ("the sky is ___"), then harder. Language is a
   special case, because so much of how the world works is stored in it.

Two numbers track this: the share of decisions made without the language
model, and the language-model tokens spent per useful experiment.

---

## 9. Tenets

1. **A fixed yardstick outside the learner, for every task.** Where an exact
   one exists, using it is mandatory. Where none exists (music, conversation,
   writing), one must be built before anything else, and it must come from
   outside the thing being measured: a kept oracle, the judgement of people, a
   real result in the world, or a frozen and dated scoring model. The system
   may propose its own goals. It may never grade itself.
2. **As simple as possible without giving up performance.** Exploit anything
   that keeps improving with scale. Do not scale what does not.
3. **One change at a time, written down before it runs.** The prediction is
   checkable and the verdict is computed.
4. **Keep everything.** Policies, settings and results are never deleted. A
   retired policy simply stops receiving compute. A failed idea is a result.
5. **Diagnose before changing anything expensive.** At real size, a change to
   the network must answer a measured failure, must say what new information
   it lets flow where, must keep working at larger scale, and must predict
   which measurement will improve. Blind search is for the bottom, where a
   trial is nearly free.
6. **Published work is inspiration, not a fence.** Draw on it freely,
   reproduce its results before building on them, and go past it.
7. **Plain names, and a version on every part.**
8. **No trade between old skills and new ones.** A method that keeps old
   skills by making new ones harder to learn has not solved the problem.
9. **Close the loop first.** Get the whole cycle of train, score, select and
   record working with the plainest parts, then improve one part at a time
   against that baseline.

---

## 10. What experience has already taught us

- **Measuring against yourself goes nowhere.** An earlier project promoted 32
  generations of champion, each beating the last, with no idea how good any of
  them was. Strategies can beat each other in a circle, so a chain of wins is
  not a climb.
- **The plain version usually wins.** In that project every clever change lost
  to the simple baseline. Only more training moved the score.
- **Read a score against a scale.** For most of this project, 0.65 was read as
  "65% of the way to a perfect 1.0". Measured against players of known
  strength, it was well above a solver searching four moves ahead and close
  to one searching eight.
- **Splitting two jobs helped more than any tuning.** Four lines of policies
  with one output stalled at 0.113. Giving the network one output for
  proposing moves and another for judging positions reached 0.705.
- **Why blind search over network designs failed in the past, and why people
  succeeded.** The famous designs each came from diagnosing one specific
  failure and fixing it. Automated search had none of that: random changes,
  one number of feedback per expensive run, and a menu of parts chosen by
  people. Compute and data given to a good fixed design have beaten clever
  search almost everywhere. Our answer is in tenet 5: diagnosis where trials
  are expensive, brute force where they are nearly free.
- **A hand-built world evolves to exploit its own bugs.** This is why a
  simulated ecology with resources and competition is set aside (below).

---

## 11. Set aside for now

| Idea | Why it waits | What would bring it back |
|---|---|---|
| A simulated ecology, where policies compete for limited resources | A large building project with a known way of failing: evolution learns the quirks of the simulation. A league in which losing policies stop receiving compute already gives the selection pressure we need. | Variety among policies collapsing in a way the league cannot fix. |
| Robots, self-repair, physical self-sufficiency | The far end of the vision. | Not on the present plan. |

An earlier revision also set aside "a network that learns to rewrite other
networks". Finding the rules for changing a network's shape is now the whole
subject of Stream B, so that entry is gone. Stream B starts with rules written
by hand and rules found by brute force. A network that *learns* such rules is
a later step, taken when simple rules stop improving.

---

## 12. The long view

*The closing ambitions of the original essay, kept as motivation. Nothing here
directs near-term work.*

Different versions of such an agent could live online, in a robot, or across a
network of physical agents. An entity that can modify itself should be able to
learn ever more skills, move its intelligence to new kinds of hardware, and
link its abilities with others. We as humans are early versions of what we
will become and of the entities we will create. The ambition, stated plainly,
is to have the agency to play, to design some of these systems, and to help
the take-off happen. A worthy grand challenge in this direction: a system that
supplies itself with energy and repairs itself indefinitely, with no human
help.

---

## References

- Allis, V. (1988). *A Knowledge-Based Approach of Connect-Four.* MSc thesis, Vrije Universiteit Amsterdam. (Connect 4 solved: first player wins.)
- Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate.* (The original attention mechanism, born from the fixed-vector bottleneck diagnosis.)
- Balduzzi, D., et al. (2019). *Open-ended learning in symmetric zero-sum games.* ICML.
- Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). *Curriculum Learning.* ICML.
- Berner, C., et al. (2019). *Dota 2 with Large Scale Deep Reinforcement Learning.* (OpenAI Five.)
- Burda, Y., et al. (2018). *Exploration by Random Network Distillation.*
- Chevalier-Boisvert, M., et al. (2019). *BabyAI: A Platform to Study the Sample Efficiency of Grounded Language Learning.* ICLR.
- Cobbe, K., et al. (2020). *Leveraging Procedural Generation to Benchmark Reinforcement Learning.* ICML. (Procgen.)
- Colas, C., Karch, T., Sigaud, O., & Oudeyer, P.-Y. (2022). *Autotelic Agents with Intrinsically Motivated Goal-Conditioned Reinforcement Learning: A Short Survey.* JAIR. (Agents that choose their own goals — the free-play experiment.)
- Dennis, M., et al. (2020). *Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design.* NeurIPS. (PAIRED.)
- Dohare, S., Sutton, R. S., et al. (2024). *Loss of plasticity in deep continual learning.* Nature 632.
- Elsken, T., Metzen, J. H., & Hutter, F. (2019). *Neural Architecture Search: A Survey.* JMLR.
- Evci, U., et al. (2020). *Rigging the Lottery: Making All Tickets Winners.* ICML. (RigL.)
- Fan, L., et al. (2022). *MineDojo: Building Open-Ended Embodied Agents with Internet-Scale Knowledge.* NeurIPS.
- Fedus, W., Zoph, B., & Shazeer, N. (2022). *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR.
- Frankle, J., & Carbin, M. (2019). *The Lottery Ticket Hypothesis.* ICLR.
- French, R. M. (1999). *Catastrophic forgetting in connectionist networks.* Trends in Cognitive Sciences.
- Fukushima, K. (1980). *Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position.* Biological Cybernetics.
- Ha, D., & Schmidhuber, J. (2018). *World Models.*
- Hafner, D. (2021). *Benchmarking the Spectrum of Agent Capabilities.* (Crafter.)
- Hafner, D., et al. (2023). *Mastering Diverse Domains through World Models.* (DreamerV3.)
- Hawkins, J. (2021). *A Thousand Brains: A New Theory of Intelligence.* Basic Books.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR. (ResNets, from the degradation diagnosis.)
- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation.
- Jaderberg, M., et al. (2017). *Population Based Training of Neural Networks.*
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). *Prioritized Level Replay.* ICML.
- Kirkpatrick, J., et al. (2017). *Overcoming catastrophic forgetting in neural networks.* PNAS. (EWC.)
- Lehman, J., et al. (2020). *The Surprising Creativity of Digital Evolution.* Artificial Life 26(2).
- Leibo, J. Z., et al. (2021). *Scalable Evaluation of Multi-Agent Reinforcement Learning with Melting Pot.* ICML.
- Lyle, C., et al. (2023). *Understanding Plasticity in Neural Networks.* ICML.
- Mallya, A., & Lazebnik, S. (2018). *PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning.* CVPR.
- McCloskey, M., & Cohen, N. J. (1989). *Catastrophic interference in connectionist networks.* Psychology of Learning and Motivation.
- Novikov, A., et al. (2025). *AlphaEvolve: A coding agent for scientific and algorithmic discovery.* Google DeepMind. (LLM-guided evolution producing new algorithms.)
- Oudeyer, P.-Y., Kaplan, F., & Hafner, V. (2007). *Intrinsic Motivation Systems for Autonomous Mental Development.* IEEE Trans. Evolutionary Computation.
- Pathak, D., et al. (2017). *Curiosity-driven Exploration by Self-supervised Prediction.* ICML. (ICM.)
- Real, E., et al. (2019). *Regularized Evolution for Image Classifier Architecture Search.* AAAI.
- Real, E., et al. (2020). *AutoML-Zero: Evolving Machine Learning Algorithms From Scratch.* ICML.
- Romera-Paredes, B., et al. (2024). *Mathematical discoveries from program search with large language models.* Nature. (FunSearch.)
- Rusu, A. A., et al. (2016). *Progressive Neural Networks.*
- Sabour, S., Frosst, N., & Hinton, G. E. (2017). *Dynamic Routing Between Capsules.* NeurIPS. (Reference frames + voting — nearest ML relative of cortical columns.)
- Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016). *Prioritized Experience Replay.* ICLR. (Replay surprising, high-TD-error transitions preferentially.)
- Schrittwieser, J., et al. (2020). *Mastering Atari, Go, chess and shogi by planning with a learned model.* Nature. (MuZero.)
- Shazeer, N., et al. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR.
- Silver, D., et al. (2018). *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play.* Science. (AlphaZero.)
- Stanley, K. O., & Miikkulainen, R. (2002). *Evolving Neural Networks through Augmenting Topologies.* Evolutionary Computation. (NEAT.)
- Sutton, R. S. (2019). *The Bitter Lesson.*
- Taylor, M. E., & Stone, P. (2009). *Transfer Learning for Reinforcement Learning Domains: A Survey.* JMLR.
- Thousand Brains Project (Numenta, open-sourced 2024). *Monty — a sensorimotor learning framework implementing the Thousand Brains Theory.* Documentation: https://thousandbrainsproject.readme.io — Code: https://github.com/thousandbrainsproject/tbp.monty. (Named for Vernon Mountcastle, who proposed the cortical column as the neocortex's repeating functional unit. Directly relevant to the queued cortical-column experiment.)
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS.
- Vinyals, O., et al. (2019). *Grandmaster level in StarCraft II using multi-agent reinforcement learning.* Nature. (AlphaStar.)
- Wang, R., Lehman, J., Clune, J., & Stanley, K. O. (2019). *POET: Paired Open-Ended Trailblazer.* (Endlessly generating increasingly complex environments.)
- Zoph, B., & Le, Q. V. (2017). *Neural Architecture Search with Reinforcement Learning.* ICLR.

### Added in revision 3

*These were added from memory when Stream B was written up. Each one is being
checked against its source by the agents, and the checked entries, with notes
on what each suggests we try, live in `docs/reading-list.md`. Treat an entry
here as a pointer until it appears there.*

- Chen, T., Goodfellow, I., & Shlens, J. (2016). *Net2Net: Accelerating Learning via Knowledge Transfer.* ICLR. (Widening or deepening a network without changing what it computes.)
- Evci, U., et al. (2022). *GradMax: Growing Neural Networks using Gradient Information.* ICLR.
- Fahlman, S. E., & Lebiere, C. (1990). *The Cascade-Correlation Learning Architecture.* NeurIPS. (Add one hidden node at a time when error stalls.)
- Gaier, A., & Ha, D. (2019). *Weight Agnostic Neural Networks.* NeurIPS. (Searching over shape alone.)
- Hase, P., et al. (2023). *Does Localization Inform Editing?* NeurIPS. (Where knowledge appears to sit does not predict where editing works.)
- Hooker, S., et al. (2019). *What Do Compressed Deep Neural Networks Forget?* (What smallness costs.)
- Javed, K., & White, M. (2019). *Meta-Learning Representations for Continual Learning.* NeurIPS.
- Lopez-Paz, D., & Ranzato, M. (2017). *Gradient Episodic Memory for Continual Learning.* NeurIPS. (Defines the measures of what was kept and what carried over.)
- McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). *Why there are complementary learning systems in the hippocampus and neocortex.* Psychological Review. (How brains interleave old and new.)
- Miconi, T., Stanley, K. O., & Clune, J. (2018). *Differentiable plasticity: training plastic neural networks with backpropagation.* ICML.
- Mocanu, D. C., et al. (2018). *Scalable training of artificial neural networks with adaptive sparse connectivity inspired by network science.* Nature Communications.
- Nanda, N., et al. (2023). *Progress measures for grokking via mechanistic interpretability.* ICLR. (A tiny arithmetic task whose internal circuit has been mapped.)
- Oh, J., et al. (2020). *Discovering Reinforcement Learning Algorithms.* NeurIPS. (A learning rule found by search.)
- Power, A., et al. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.*
- Serra, J., et al. (2018). *Overcoming Catastrophic Forgetting with Hard Attention to the Task.* ICML.
- Sokar, G., et al. (2023). *The Dormant Neuron Phenomenon in Deep Reinforcement Learning.* ICML.
- Yu, T., et al. (2020). *Gradient Surgery for Multi-Task Learning.* NeurIPS. (Detecting when two tasks pull a network in opposite directions.)
- Zenke, F., Poole, B., & Ganguli, S. (2017). *Continual Learning Through Synaptic Intelligence.* ICML.
