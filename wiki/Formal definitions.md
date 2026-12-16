# Formal definitions

This page fixes the mathematics of the project in one place. Every other
page, every rule and every experiment record must use these symbols and
these names. Where an idea already has a standard name in machine learning,
the standard name is used. Plain-word meanings are in [[Glossary]].

Status of each part is marked: **in use** (code exists and experiments use
it), **new** (decided on 2026-12-12, being built in round four), or
**filed** (agreed direction, not yet being built).

---

## 0. The rule of no outside hands (the project owner, 13 December 2026)

The owner's words: "We have no acts of god. The whole system needs to work
in PyTorch, or a framework like that. Once we have an artifact with rules
and inference rules, there should be no additional interventions. We can
have a neuron that inhibits another neuron, but we can't reach into the
network and turn parts of it off when we give the network tasks."

This is a rule every experiment must meet. It has three parts.

1. **When the network answers, it does everything itself.** The only
   things that come from outside are the question and, if the task needs
   one, an instruction, and both arrive through the network's ordinary
   inputs. Nothing outside the network may look up which task is being
   asked and then switch neurons, choose weights, or pick an output. If a
   neuron is switched off for a task, it is because another neuron in the
   network switched it off.
2. **When the network learns, every change is made by a rule that is part
   of the system.** Adding a neuron, removing one, locking weights,
   closing a gate, choosing what to practise: each must be a rule that
   is written down, runs by itself, and has its compute counted. A person
   or an outside program deciding these things case by case is not
   allowed.
3. **It runs in an ordinary framework.** The network and its rules must
   run as normal code in PyTorch or the like. A saving that we only
   counted on paper (for example "a switched-off neuron costs nothing")
   must also be shown as a real saving when the code runs.

**What a gate must be, under this rule.** A gate is a connection from one
neuron to another that multiplies the second neuron's output. The first
neuron can be an input neuron carrying the instruction, or any hidden
neuron. A gate that is exactly 0 or 1 is a neuron fully silencing another
neuron, or leaving it alone. That is allowed. A table of on-or-off
settings per task, held outside the network and looked up by the task's
number, is not.

**How to check an experiment against this rule (added 14 December 2026,
from the audit in finding P4 of [[Findings]]).** Answer each question yes
or no from the experiment's code and write-up. A "no" to any of 1 to 6
breaks part 1 or part 2. A "no" to any of 7 to 10 breaks part 3.

1. Is the task named to the network only by values on its input neurons?
2. Are the answer neurons used for a question chosen by the network's own
   connections, and not by the code looking up the task's name or number?
3. Is every neuron that is switched off for a task switched off by a
   connection from another neuron, and not by a table the code builds?
4. Is every change while learning (add, remove, lock, open a gate, choose
   what to practise) a written rule that runs by itself, with its compute
   counted?
5. Is every setting the same for all tasks and fixed before the run, or
   chosen by a rule inside the system?
6. Does the learner decide for itself when a task is learned?
7. Is it ordinary framework code with automatic gradients, and is the
   trained network saved and loaded with the standard tools?
8. After loading, does the network answer every task with nothing
   attached except the question and the instruction?
9. Is every claimed saving shown in seconds by running code, and not only
   counted by a formula?
10. If separate networks are the comparison, were they given the same
    rules, and is it said whether a person picked their inputs or sizes?

**Rulings on the grey areas (the project owner, 15 December 2026).**

| Grey area | Ruling | Who ruled |
|---|---|---|
| The program says when a task begins and when it ends | Allowed, for now. It is the teacher, and not a hand inside the network | The owner |
| Which output gives the answer | The network must choose how it gives its answer. The program may not pick answer neurons from the task's name. The evaluator holds, for each task, the set of forms an acceptable answer may take (section 2) | The owner, as a new goal |
| A bare task number as the instruction | Not accepted as meeting the rule. An instruction must describe the task | Decided by the coordinator on 16 December 2026, at the owner's request, from the owner's tenet: "Tasks need to be able to be used to build the semantic picture of the world." A number describes nothing |
| How many answer neurons, and which are in use | Answer neurons are allowed, but as few as possible. They are the network's output channels: "I don't have a million hands or legs or voice boxes." Outputs of the same type that mean different things (the answer to a sum, and the column to play in Connect Four) are **allowed** separate channels, and do not need them: "If we are able to make do with a single output that answers all questions that are integers, then that's great." The evaluator expects an output type or a set of types, and never a specific neuron. The network says which channel carries its answer. Section 2b | The owner, 16 December 2026 (01:00 UTC), amended by the owner at 09:10 UTC |
| Adding a new type of output neuron | An allowed outside hand: "One area where a hand of god is acceptable is when a new output neuron type is necessary, add that type of neuron." The aim is that the network adds it itself when a skill needs a form it does not have | The owner, 16 December 2026 (09:10 UTC) |
| Locking neurons to protect an earlier task | May be tried, and is not the aim. "It essentially removes those neurons from the pool that can learn new things... You can try it, but my hunch is it will fail the 'make the smallest possible network' goal." Any experiment that locks must report the size of the network against the smallest network known for the same tasks | The owner, 16 December 2026 (09:10 UTC) |
| Outside hands while a method is young | "We can start with external hands to facilitate learning, but over time, our goal is to remove the hands of god." A new experiment may use an outside hand if it says so plainly and names what would remove it | The owner, 16 December 2026 |

The other six grey areas are in `swarm/agents/nohands/handoff.md`,
section 4, and still wait for a ruling.

## 0a. The rule that tasks must be true (the project owner, 15 December 2026)

The owner's words: "Skills and tasks must reflect reality. Please do not
teach learners wrong math, wrong physics or anything that is factually
wrong."

1. **Every right answer in a task must be true.** Arithmetic is correct
   arithmetic. Logic is correct logic. A task about motion follows real
   physics as far as the task models it, and says what it leaves out.
2. **A learner that we keep, or build on, is never taught a false
   answer.**
3. **A control with made-up answers** (for example, the winner of each
   game decided by a coin flip, used to show what mere training gives) is
   allowed only in a network that is thrown away after the comparison,
   and it must be labelled as a control. The same holds for a task whose
   answers are an arbitrary table drawn by chance (the random truth
   tables of findings J4 and L6): such a table is not false, but it
   describes nothing real, so it is used only as a stress test in a
   network that is thrown away. This third point is the coordinator's
   working default; the owner has not ruled on controls or on arbitrary
   tables.
4. Questions of taste or culture, where true and false are not clear, are
   out of scope for now.

The reason given by the owner is a hypothesis this project now tests:
learning that builds a model of the world is the learning that helps with
later tasks (section 2a). A false task builds a false model.

## 1. The network (in use, except where marked)

A network is a directed graph $G = (V, E)$.

- $V = V_{in} \cup V_{hid} \cup V_{out}$: input, hidden and output neurons.
  Every neuron has a permanent identifier.
- Each connection $(u \to v) \in E$ carries
  - a **weight** $w_{uv} \in \mathbb{R}$,
  - a **plasticity** $p_{uv} \in [0, 1]$ (0 means frozen),
  - a **delay** $d_{uv} \in \{0, 1, 2, \dots\}$ (**new**; 0 means "arrives
    in the same step").
- Each non-input neuron $v$ carries
  - a **bias** $b_v$ with its own plasticity,
  - an **activation function** $\varphi_v \in \{\tanh, \mathrm{ReLU},
    \mathrm{sigmoid}, \mathrm{identity}\}$ (**new** as a per-neuron choice;
    until now one choice per network),
  - a **neuron vector** $e_v \in \mathbb{R}^k$ (**new**; see
    [[Node vectors and steering]]).

**Forward pass.** For an input $x$, input neurons take the encoded values of
$x$, and every other neuron computes

$$z_v = b_v + \sum_{(u \to v) \in E} w_{uv}\, a_u, \qquad a_v = \varphi_v(z_v).$$

$z_v$ is the neuron's **pre-activation** and $a_v$ its **activation**.

**Which connections are allowed.** Any neuron may connect to any neuron, with one
condition: the connections with delay 0 must contain no loop. A loop is
allowed only if at least one connection in it has delay 1 or more. So a
hidden neuron may read another hidden neuron (this is *not* recurrence; it is an
ordinary deeper network), and a recurrent connection is simply a connection
with a delay. The network code has always allowed a hidden neuron to read
another; until round three the strategies simply never did it.

A pair of neurons carries at most one connection, with one weight and one
delay. To use a value both now and from a step ago, go through an extra
neuron. A delay only means something for a task whose question is a
**stream**: a sequence of inputs shown one step after another. Such a task
is learned when every answered step of every stream is right.

## 2. Questions, tasks, skills (in use)

- A **question** is a pair $(x, y)$: an input and its correct answer.
- A **task** is a finite, complete set of questions
  $T = \{(x_i, y_i)\}_{i=1}^{n_T}$.
- A **skill** is a family of related tasks $S = \{T_1, T_2, \dots\}$.
- A **representation** is a pair of maps $\rho = (\mathrm{enc},
  \mathrm{dec})$: $\mathrm{enc}$ turns plain values into numbers on input
  neurons and target numbers for output neurons; $\mathrm{dec}$ turns output
  numbers back into a plain answer.
- A **channel** (**new**) is a named, typed group of input or output neurons.
  See [[Channels and shared outputs]].

The network's answer to $x$ is $\hat{y}(x) = \mathrm{dec}(a_{V_{out}}(x))$.

### When one task builds on another (added 13 December 2026)

Write a task as a function from its questions to answers: $A(q)$ is the
right answer of task $A$ to question $q$.

**Builds on.** Task $B$ **builds on** task $A$ when there is a way of
picking, from every question $q$ of $B$, a question $s(q)$ of $A$, and a
function $g$, such that

$$B(q) = g\big(A(s(q)),\ r(q)\big)$$

where $r(q)$ is the part of $q$ that $A$ does not use, and $g$ is simpler
than $B$ (it could be learned by a smaller network than $B$ needs from
nothing). In words: to answer $B$ you can first answer $A$ on part of the
question, and then finish the job with the rest.

*Example.* Bracket task 1 is $A(a, o_1, b) = a\ o_1\ b$. Bracket task 2
is $B(a, o_1, b, o_2, c) = (a\ o_1\ b)\ o_2\ c$. Take
$s(q) = (a, o_1, b)$, $r(q) = (o_2, c)$ and $g(x, o_2, c) = x\ o_2\ c$.
So bracket task 2 builds on bracket task 1.

**Nested.** A list of tasks is **nested** when each task builds on the
one before it in the list.

**Weaker kinds of relatedness**, in falling order:

| Kind | Meaning | Example |
|---|---|---|
| Builds on | As defined above | Bracket task 2 and bracket task 1 |
| Shares a part | Neither builds on the other, but both can be written using the same intermediate function | "equal" and "less" both need the difference of the two numbers |
| Shares inputs only | The same inputs, different things done with them | Add and multiply on the same two numbers |
| Unrelated | Different inputs and different things done | A logic task and a number task |

**A test that can be measured.** The definition above is about how the
tasks are written. The matching test on a network: teach $A$, then $B$,
and count the steps $B$ needs. Repeat with $A$ taught on shuffled answers,
so that the network trained equally long and learned nothing true. $B$
has been helped by $A$ when it needs clearly fewer steps after the true
$A$ than after the shuffled one. Findings K1 and N4 use this test.

**Informs (the owner's definition, 16 December 2026).** The owner's
words: A informs B "if once A is mastered, skill B takes fewer exposures
to learn. It's a verifiable A/B test." Made exact: task $A$ **informs**
task $B$, for a given learner, when the exposures to learn $B$ after $A$
are clearly fewer than the exposures to learn $B$ from nothing, and also
fewer than after an unrelated task of about the same length. In the
symbols of section 2a: $\mathrm{Help}(B \mid A) > 0$, and larger than
the same figure for the unrelated task. It is measured by the two-arm
test of section 2a.

"Builds on" and "informs" are two different things and must not be used
for each other. **Builds on** is a fact about how two tasks are written,
checked on paper: the answer of $B$ can be made from the answer of $A$.
**Informs** is a fact about a learner, checked by experiment. Finding Q1
of [[Findings]] shows that the first does not give the second: of 51
pairs where $B$ builds on $A$, $A$ informed $B$ on about ten. Since a
shuffled task teaches false answers, the control from now on is the
unrelated true task, not the shuffled one (section 0a).

**Three ratios.** For a set of tasks put on one shared network and
compared with one separate network per task:

- **learning compute ratio** $= C_{\text{train}}(\text{shared}) / \sum_T C_{\text{train}}(\text{separate}_T)$;
- **answering compute ratio**, for a task $T$, $= C_{\text{answer}}(\text{shared}, T) / C_{\text{answer}}(\text{separate}_T)$, per question;
- **memory ratio** $= M(\text{shared}) / \sum_T M(\text{separate}_T)$.

If a network is trained once and then asked $n$ questions, its whole cost
is the training compute plus $n$ times the answering compute. A learning
compute ratio above 1 is repaid when the answering compute ratio is below
1 and $n$ is large enough.

**Expected cost to answer (added 15 December 2026).** The owner ruled
that "cheaper to answer than separate networks" is not a requirement: a
network made for one task will always be smaller, but it can do only that
task. What we minimise is the cost to answer, averaged over how often
each task is asked.

- Let $f_T$ be the share of all questions that belong to task $T$
  (the **task frequency**; $\sum_T f_T = 1$).
- Let $c_T$ be the compute (multiplications and additions) the network
  spends to answer one question of task $T$.
- The **expected cost to answer** is $\bar{c} = \sum_T f_T\, c_T$.

Two things are measured. First, $\bar{c}$ itself: a learner should make
its most frequent tasks its cheapest, so $\bar{c}$ should fall as
experience grows. Second, the **growth law**: how $\bar{c}$ grows as the
number of skills $K$ grows. The owner's hypothesis is that for one shared
network $\bar{c}$ grows like $\log K$ and not like $K$. Separate networks
have a constant cost per question, but something must choose which network
answers; that chooser is part of their cost and is itself an outside hand
(section 0).

**Exposures (added 15 December 2026).** An **exposure** is one showing of
one question to the learner, with its right answer, during learning. The
**exposures to learn** a task, $N_{\text{exp}}(T)$, is the number of exposures before
every question of $T$ is answered right. It is counted beside compute in
every experiment. The owner first set an aim of tens of exposures, and
withdrew it on 16 December 2026 for tasks such as adding: "with adding, a
human needs to practice a lot to get it. Tens of tasks is not a realistic
goal." The aim now is the fewest exposures we can reach, compared from
learner to learner. Tens stays a fair aim only for the easiest tasks.

**How exposures are counted (added 16 December 2026, from finding Q5 of
[[Findings]]).** Every pass that computes a loss, a gradient or any other
quantity from a question's answer counts one exposure for each question
in it. That includes the trial steps of a method that tries a step before
taking it, and any pass used to choose which questions to show. The
evaluator's own check that every question is right is not counted. A
network that is right before any showing counts as one showing. Always
report two numbers: **showings of each question** (exposures divided by
the number of questions; a median over at least five random starts) and
**total exposures**. For a learner that is shown only part of a task,
report also **different questions shown** (how many of the task's
questions were shown at all) and the held-back accuracy on the rest.
Showings of each question says how fast a learner fits what it is shown.
Different questions shown, with held-back accuracy, says whether it
learned the rule or memorised.

**What to optimise, in order (the owner, 16 December 2026).** "One of the
whole points of the network is to learn, so we need to learn
efficiently." First: the efficiency of learning, measured by the learning
compute ratio and by exposures to learn. Second: the memory ratio. Third,
and later if there is not time for everything: the expected cost to
answer. The owner has no view yet on how to trade learning against
answering.

## 2a. Qualities of learning (added 15 December 2026)

A task is **learned** when every one of its questions is answered right.
Two networks that have both learned a task can differ in how useful that
learning is. The owner asked for formal definitions of the qualities
that make learning deep and general, and not superficial. Six are defined
here. Each is a number that an experiment can measure. In each, $P$ is
the way the network was taught (the order of tasks, the rules, the
settings), and "from nothing" means a network of the same design that was
taught nothing first.

1. **Held-back accuracy** (the task's rule was learned, and not only its
   training questions). Keep a share of the questions of $T$ out of
   training. $\mathrm{Acc}_{\text{held}}(T)$ is the share of those held-back questions answered
   right, from 0 to 1. Higher is better. It is compared with the share
   one would get by always giving the commonest answer.
   A task is **memorised** when every training question is right and
   $\mathrm{Acc}_{\text{held}}(T)$ is no more than 0.1 above the commonest-answer share.
2. **Durability** (resistance to forgetting). Teach $T$. Then teach a
   fixed set of later tasks $\mathcal{L}$ with no practice of $T$.
   $\mathrm{Dur}(T \mid \mathcal{L})$ is the share of the questions of $T$ still
   answered right, from 0 to 1. Higher is better.
3. **Relearning saving.** After the later tasks, teach $T$ again until
   every question is right. $\mathrm{Relearn}(T) = 1 - N_{\text{exp}}^{\text{again}}(T) / N_{\text{exp}}(T)$,
   where $N_{\text{exp}}$ counts exposures. A value near 1 means the task came back almost
   free; a value near 0 means it had to be learned again from nothing.
4. **Forward help** (learning that makes a later task cheaper). For a new
   task $B$ taught after the tasks $\mathcal{A}$:
   $\mathrm{Help}(B \mid \mathcal{A}) = 1 - N_{\text{exp}}(B \text{ after } \mathcal{A}) / N_{\text{exp}}(B \text{ from nothing})$.
   Above 0 means $\mathcal{A}$ helped; 0.9 means $B$ needed a tenth of
   the exposures. **Forward help pays for itself** when
   $N_{\text{exp}}(\mathcal{A}) + N_{\text{exp}}(B \text{ after } \mathcal{A}) < N_{\text{exp}}(B \text{ from nothing})$.
   The same two numbers are also reported in compute.
5. **Head start.** $\mathrm{Head}(B \mid \mathcal{A})$ is the share of the questions
   of $B$ answered right before $B$ has been shown at all, minus the same
   share for a network taught nothing. Higher is better.
6. **Breadth.** The mean of forward help $\mathrm{Help}(B \mid \mathcal{A})$ over a
   stated set of new tasks $\mathcal{B}$: tasks of the same skill, and
   tasks of other skills, reported apart.

**Generalized learning** of a set of tasks $\mathcal{A}$ under a way of
teaching $P$ is the list of these six numbers. Learning is called
**superficial** when the tasks are learned but the six numbers are no
better than those of a network taught nothing or taught a control.
A way of teaching is preferred when it raises these numbers for the same
exposures.

**Amendments after the first measurements (16 December 2026, from finding Q7 of [[Findings]]).**

- **World-model score.** It is the accuracy of a reader of one layer
  (trained on four fifths of the questions and scored on the other
  fifth), minus the accuracy of the same reader on a network of the same
  design and the same number of neurons that was taught nothing. A reader
  with a hidden layer of its own must not be used: it reads the quantity
  as well from an untaught network.
- **Forward help** is reported with each value floored at -1, together
  with the share of new tasks whose forward help is above 0. It is not
  reported for a new task that needs fewer than 20 exposures from
  nothing.
- **Forward help needs a control.** Report it beside the same figure
  after an unrelated true task of about the same length. For a network
  that grows, "from nothing" must start with the same number of neurons,
  because a network that already has neurons need not wait to grow them.
  A control taught shuffled answers is allowed only in a network that is
  thrown away (section 0a).
- **Durability** is reported as the amount above the commonest-answer
  share, with the later tasks and their length named.
- **Held-back accuracy** needs at least 20 held-back questions.
- **The qualities are reported separately.** They did not rise together
  in finding Q7, so none may stand for another.

**The two-arm test (the owner's design).** Arm A teaches the complex task
$B$ from nothing. Arm B first teaches a simpler, related task $A$, then
$B$. Report, for both arms: exposures to learn $B$; exposures in all;
durability $\mathrm{Dur}(B \mid \mathcal{L})$ after the same later tasks; relearning
saving; and held-back accuracy on $B$. A third arm, taught an unrelated
task of equal exposures first, shows what mere training gives.

**World-model content, and the owner's hypothesis.** Behind the questions
of a task there are true quantities of the world that are not themselves
the answer: the number of lit cells, the sum $a + b$ inside a larger
expression, where the ball will be at the next step. Let $w(q)$ be such a
quantity for question $q$. The **world-model score** $\mathrm{WM}$ is how well
$w(q)$ can be read from the network's hidden neurons by a small reader
(one layer, trained on some questions and scored on others), from 0 to 1.
The owner's hypothesis is: *learning that builds a model of the world is
the learning that helps with later tasks*. In these terms: across ways of
teaching, a higher $\mathrm{WM}$ goes with higher forward help, breadth and
durability. This is a working hypothesis and can be tested.

## 2b. Output channels and the evaluator (added 16 December 2026 from finding Q4 of [[Findings]]; rewritten 16 December 2026, 09:30 UTC, to follow the owner's rulings of 09:10 UTC)

The project owner's goal of 15 December 2026: the network, and not the
task, decides how it gives its answer. The owner's rulings of
16 December 2026 are quoted where they apply. Parts marked **proposal**
are the coordinator's and have not been tested.

**Output type.** An **output type** is the kind of data an answer is
written in. It says nothing about what the answer means.

| Output type | Neurons | How it is read (the **reading rule**) | In use today |
|---|---|---|---|
| Whole number (integer) | One | The activation times 5, rounded to the nearest whole number | Yes |
| Yes or no (boolean) | One | Read as yes or as no | Yes |
| One of $n$ ($n$ booleans) | $n$ | The highest neuron names the choice. The owner: "seven booleans, where the single true denotes the move" | Yes, with $n = 9$ |
| Decimal number (float) | One | **Proposal:** the activation as it stands; right when it is within a tolerance that the task states | No. To be added when a true task needs it, such as estimating $\pi$ |

The list is open. The owner: "as of right now there are only 3 answer
neurons. But in the future based on tasks there could be more."

**Channel.** A **channel** is a named group of output neurons of one
output type. Each channel has one **answering neuron**, an ordinary
output of the network. A network may hold more than one channel of the
same output type, for outputs that mean different things (the answer to a
sum; the column to play). This is **allowed, not required**. The owner:
"I would say they are ALLOWED. If we are able to make do with a single
output that answers all questions that are integers, then that's great."
Separate channels of one type are "ok for now". One shared whole-number
output for every whole-number answer is the preferred end, if it works.

Today (finding R5): three channels, one of each type in use, which is
11 output neurons and 3 answering neurons, 14 in all.

**The output protocol.** The **output protocol** is the rule by which
the network says where its answer is and the evaluator reads it.

1. The network names the channel that carries its answer. Today that is
   the channel whose answering neuron is highest.
2. The evaluator reads the value on that channel by the reading rule of
   the channel's output type.
3. The evaluator reads no other channel.

Whether the protocol itself can be learned by the network is open. The
owner asked for it to be explored (agent `protocol`, round fourteen).

**Acceptable forms.** For a task $T$, the **acceptable forms**
$\mathcal{F}(T)$ are a **set of output types**, and never a neuron or a
named channel. The owner: "the evaluator shouldn't assume a specific
output neuron. The network can choose, but the evaluator should expect an
output neuron type, or set of types." Example, the owner's: a move in
Connect Four may be given as one whole number, or as seven booleans of
which one is true. If the network holds two channels of an acceptable
type, an answer on either is acceptable. The acceptable forms belong to
the skill: "Maybe skills include the expected form, or set of acceptable
forms that an answer can take."

**Evaluator.** The **evaluator** holds $\mathcal{F}(T)$ and the true
answer $y$ of each question. It marks an answer **right** if and only if
the output type of the channel the network named is in $\mathcal{F}(T)$
and the value read equals $y$ (for a decimal number: is within the task's
tolerance). It never says which neuron or channel to use. Accuracy,
exposures to learn and the qualities of section 2a are all computed with
this marking.

**What the learner is told while learning.**

- The true value, written in the form of the channel the network itself
  named, when that form can carry it.
- A reward that ranks three cases. Best: an acceptable form and the right
  value. Next: an acceptable form and a wrong value. Worst: a form that
  is not acceptable. The owner: "Selecting the right channel, but wrong
  answer, is better than wrong channel." In finding R5 this reward left
  no task on a wrong channel in 44 runs, against 8 of 44 runs when only
  right answers were rewarded (fewer is better).

**Is "acceptable form" an outside hand?** The owner asked this on
16 December 2026 and holds the answer with low confidence. The position
for now:

| Act | Status under the rule of no outside hands (section 0) |
|---|---|
| The task or the program tells the network which output neuron or channel to use | Not allowed. "The task should not tell the system what output neuron to use" |
| The evaluator marks an answer wrong because its output type is not acceptable | Allowed. It is part of knowing the right answer, like the true value |
| The reward ranks an acceptable form with a wrong value above a form that is not acceptable | Allowed, and declared in each experiment until the owner is sure |
| A new output type is added to the network because a skill needs one it does not have | Allowed. "One area where a hand of god is acceptable is when a new output neuron type is necessary, add that type of neuron." The aim: the network adds it itself, by a written rule, when none of a skill's acceptable forms exists in it |

**Why the form of an answer matters.** The owner: "I think the way we
answer questions informs a world model... we think of 'the middle'
column". The form an answer is given in is part of what the network
knows about the task (conviction 3 in [[Findings]]).

**What has been measured, and what has not** (finding R5).

- A move in the game three in a row, written on the one whole-number
  neuron that also carries sums: 24% of held-back positions were given a
  perfect-play move. Written on one of nine booleans: 84%. These are
  accuracies; higher is better.
- Not measured: a move written on a whole-number neuron of its own. So
  the 24% does not say whether the harm came from sharing the neuron
  with sums or from writing a move as a number.
- Not measured: a task with two acceptable output types where the
  network picks between them; a decimal answer; a network adding an
  output type.

**History of this section.** The first text (finding Q4) made
$\mathcal{F}(T)$ a set of channels. A proposal from finding R5
(`swarm/agents/channels/proposed_2b.md`) gave every answer one **kind**
by its meaning (a quantity, a verdict, a choice), one channel for each
kind, and exactly one acceptable channel for each task. The owner's
rulings above replace both: forms are output types, more than one may be
acceptable, and separate channels by meaning are allowed and not
required. Two rules of the R5 proposal stand: a choice that is not an
option of the task is wrong, and no program masks it.

## 3. What can be measured (the observations)

These are the only quantities a rule may read. All are standard.

| Symbol | Standard name | Definition | Cost |
|---|---|---|---|
| $\ell(x, y)$ | per-example loss | squared error $\tfrac12 \lVert a_{out}(x) - \mathrm{enc}(y) \rVert^2$, or **cross-entropy** (the default from round four) | 1 forward pass |
| $L_T$ | task loss (was "error") | $\frac{1}{n_T} \sum_{i} \ell(x_i, y_i)$ | $n_T$ forward passes |
| $\mathrm{acc}_T$ | accuracy (was "score") | $\frac{1}{n_T} \sum_i \mathbb{1}[\hat{y}(x_i) = y_i]$ | $n_T$ forward passes |
| $\mathrm{learned}(T)$ | | $\mathrm{acc}_T = 1$ (was "mastered") | as above |
| $g^T_{uv}$ | gradient (was "pull" or "slope") | $\partial L_T / \partial w_{uv}$, computed by backpropagation | 1 backward pass |
| $\lVert g^T \rVert$ | gradient norm | $\sqrt{\sum_{uv} (g^T_{uv})^2}$ | free once $g$ is known |
| $\mathrm{stalled}(T; W, \delta)$ | plateau test | $L_T(t) > (1 - \delta)\, L_T(t - W)$ and not learned | free |
| $D(v, T)$ | ablation effect (was "dependence") | $\mathrm{acc}_T - \mathrm{acc}_T\rvert_{a_v := 0}$ | $n_T$ forward passes per neuron |
| $A(v, T)$ | attribution (**new**) | $\frac{1}{n_T} \sum_i \left\lvert a_v(x_i)\, \frac{\partial \ell_i}{\partial a_v} \right\rvert$, where $\ell_i$ is the loss of question $i$ alone | free during a backward pass |
| $\bar{a}_v$ | mean activation, and the share of questions on which $v$ is saturated | | free during a forward pass |
| $\mathrm{age}(v)$, $t$ | steps since the neuron was added; step count | | free |

**Mastery of a skill** $S$ is the mean accuracy over tasks of the skill that
were held back from training:

$$\mathrm{mastery}(S) = \frac{1}{\lvert H \rvert} \sum_{T \in H} \mathrm{acc}_T, \qquad H \subset S \text{ held back}.$$

It is a number that approaches 1. Until round three we measured only whether
individual tasks were learned.

**On "dependence".** It is the ablation effect, the oldest tool in
neuroscience (remove a part, see what breaks). It is exact and expensive.
Attribution $A(v, T)$ is the cheap stand-in: it comes for free from the
backward pass. In round two the cheap version picked the same neurons as the
expensive one in 97 of 97 cases.

## 4. Work: what we want to minimise (new definition)

Work is the cost of running and storing a network. It has two parts.

- **Compute** $C$: the number of multiplications and additions the computer
  actually performs, for training and for testing. It has three parts: the
  forward pass, the backward pass, and the **update** of the weights. The
  update matters: Adam does about ten operations per weight per step where
  plain gradient descent does three. A connection whose source neuron is
  inactive ($a_u = 0$, or gated off) performs no multiplication in the
  forward pass and is not counted; in the backward pass a multiplication is
  counted only where the error signal and the source activation are both
  non-zero. So a large network of which only a part fires is charged only
  for the part that fires.
- **Memory** $M$: the number of stored numbers needed to keep the network:
  weights, biases, neuron vectors, and any rule state. Plasticities and delays
  are stored numbers too; they are reported beside $M$, not yet inside it.

They are different kinds of quantity (one accumulates, one is a size), so
they are combined relative to a reference arm of the same experiment:

$$\mathrm{Work} = 0.6 \cdot \frac{C}{C_{ref}} + 0.4 \cdot \frac{M}{M_{ref}}.$$

The weights 0.6 and 0.4 are the person's starting choice (compute is the
dearer resource in a data centre) and can be changed. $C$ and $M$ are always
reported separately as well. Rankings put accuracy first and work second.

*Before 2026-12-12* "work" meant questions asked times connections in the
network. That counted every connection whether or not it did anything, and it
ignored memory. Older results keep the old measure and are labelled so.

## 5. What can be changed (the basic operations)

| # | Operation | Effect |
|---|---|---|
| 1 | add a neuron | $V \leftarrow V \cup \{v\}$ |
| 2 | remove a neuron | removes $v$ and its connections |
| 3 | add a connection | $E \leftarrow E \cup \{(u \to v)\}$ with a weight and a delay |
| 4 | remove a connection | |
| 5, 6 | change a weight | $w_{uv} \leftarrow w_{uv} + p_{uv}\, \Delta$ |
| 7, 8 | change a bias | $b_v \leftarrow b_v + p_v\, \Delta$ |
| 9, 10 | change a plasticity | $p_{uv} \leftarrow \mathrm{clip}(p_{uv} + \Delta, 0, 1)$ |
| 11 | set a neuron's activation function (**new**) | $\varphi_v \leftarrow$ one of the menu |
| 12 | change a neuron vector (**new**) | $e_v \leftarrow e_v + \Delta$ |

Nothing else may alter a network.

## 6. Rules, rule state, strategies

A **rule** is a triple (condition, action, where):

- a **condition** is a formula over the observations of section 3;
- an **action** is one basic operation with an amount, which may be an
  expression over observations;
- **where** is a set of neurons or connections, given by an address or a
  region (section 8).

**Rule state** (**renamed**; the round-three documents called this
"memory"). A rule may keep numbers of its own between steps: per connection
$s_{uv}$, per neuron $s_v$, or global. This is bookkeeping for the learning
rule, such as a running average of past gradients. It is *not* memory of
experience, and it is not the neuron vector. Rule state counts toward $M$.

A **strategy** is $\Sigma = (G_0, R, \pi, \mathrm{stop})$: a starting network,
an ordered list of rules, a schedule $\pi$ that chooses which task is trained
at each step, and a stopping condition. A schedule is itself a list of rules
whose actions are "train on task $T$" and "introduce task $T$". Running a
strategy produces a **trace**: the list of operations applied. Replaying the
trace on $G_0$ must rebuild the final network exactly.

## 7. Gradient descent and its relatives, as rules

Backpropagation is not a basic operation. It is the procedure that computes
the observation $g_{uv}$. Each optimiser below is then one rule built from
operations 5 to 8. $\eta$ is the learning rate.

| Optimiser | Rule state | Update of each weight |
|---|---|---|
| Gradient descent | none | $\Delta = -\eta\, g$ |
| Momentum | $m$ | $m \leftarrow \beta m + g$; $\Delta = -\eta\, m$ |
| RMSProp | $v$ | $v \leftarrow \beta v + (1-\beta) g^2$; $\Delta = -\eta\, g / (\sqrt{v} + \epsilon)$ |
| Adam | $m$, $v$, step $t$ | $m \leftarrow \beta_1 m + (1-\beta_1) g$; $v \leftarrow \beta_2 v + (1-\beta_2) g^2$; $\hat m = m/(1-\beta_1^t)$; $\hat v = v/(1-\beta_2^t)$; $\Delta = -\eta\, \hat m / (\sqrt{\hat v} + \epsilon)$ |
| AdamW | as Adam | Adam's $\Delta$, plus $-\eta \lambda w$ (weight decay) |
| Sign descent | none | $\Delta = -\eta\, \mathrm{sign}(g)$ |

**Checked in round four** (experiment `l020`, and again by the coordinator
from other random starts). Each of these is written as data in the formal language.
After 100 steps from the same starting weights, the interpreter and
PyTorch's own optimisers differ by less than $10^{-14}$, which is rounding.
Momentum is PyTorch's form ($m \leftarrow \beta m + g$, not an average), and
AdamW applies its decay to biases as PyTorch does. Sign descent has no
PyTorch version and was checked against a hand-written step.

## 8. Saying where: addresses and regions (new)

A network is a graph, so a place in it is described in graph terms.

**Address of one neuron.** Its permanent identifier, plus quantities that can
be computed from the graph:

| Quantity | Definition | Use |
|---|---|---|
| $\mathrm{depth}(v)$ | length of the longest delay-0 path to $v$ from a neuron that has no delay-0 connection arriving (the inputs, and any neuron fed only through delays) | "which layer" in a network without fixed layers |
| $\mathrm{anc}(v)$ | all neurons with a path to $v$ (its input cone), not counting $v$ itself | everything $v$ can be influenced by |
| $\mathrm{desc}(v)$ | all neurons $v$ has a path to (its output cone), not counting $v$ itself | everything a change to $v$ can affect |
| $N_k(v)$ | neurons within $k$ connections of $v$, in either direction, including $v$ | "the neighbourhood" for a local rule |
| $\mathrm{dist}(u, v)$ | number of connections on the shortest path | how far apart two neurons are |
| $e_v$ | the neuron vector | where the neuron sits in meaning, as opposed to wiring |

**Regions** are sets of neurons or connections, written as a set expression:

- a predicate: $\{v : A(v, T) > \theta\}$ ("the neurons task $T$ leans on");
- a cone: $\mathrm{anc}(v_{out})$ ("everything that feeds this output");
- a ball: $N_k(v)$;
- a channel: the neurons of one input or output channel;
- a cluster (**filed**): a group found by a standard graph-clustering method
  (for example maximising modularity), or by grouping neuron vectors;
- a module (**filed**): a named sub-network with declared ports, which can be
  copied as a unit;
- unions, intersections and differences of the above.

**What "feeds" means, exactly.** A neuron `u` **feeds** a neuron `v` when
there is a path from `u` to `v` that follows connections in the direction
the signal travels. The path may be one connection (`u` connects straight to
`v`) or several (`u` connects to `a`, `a` to `b`, `b` to `v`). Connections
of every kind count: ordinary ones, gates, and ones with a delay. Inputs
count as well as hidden neurons.

"Everything that feeds the output of a task" is therefore the set
$\mathrm{anc}(v_{out})$: every input and hidden neuron from which a change
could reach that task's output neuron. A neuron with no path to the output
does not feed it, however close it sits.

The rule "freeze everything that feeds the output of the task just learned"
takes that set, adds the output neuron itself, and sets the plasticity to 0
for every connection arriving at a neuron in the set and for those neurons'
biases. Nothing the output depends on can then change, so its answers on the
old task cannot change. New neurons and new connections elsewhere are still
free to learn. (Rule file:
`region-freeze-the-input-cone-of-the-learned-output`; `docs/formal-language.md`
section 5.1.)

The simple forms (predicate, cone, ball, channel) are for round four.
Clusters and modules are filed until networks are large enough to need them.

## 9. What is not here yet

Three things that were on this list are now in the shared network (version
0.3, 2026-12-13): cross-entropy loss, an activation function chosen per
neuron, and connections with a delay.

**The gate (in use since network 0.3).** A gate is a second kind of
connection. An ordinary connection adds to the weighted sum that its target
neuron computes. A gate instead multiplies the target neuron's output.

- For a neuron `v` with gates arriving from neurons `u`, the gate signal is
  `s_v = sum over gates of h_uv * a_u`, where `h_uv` is the gate's weight and
  `a_u` is the output of the neuron the gate comes from.
- The multiplier is `m_v = psi(s_v)`. `psi` is tanh for a signed gate (from
  -1 to +1), sigmoid for a gate from 0 to 1, or a hard form that is exactly
  -1, 0 or +1.
- The neuron's output is `a_v = m_v * phi_v(z_v)`, where `z_v` is its
  weighted sum and `phi_v` its activation function.
- The gate weight `h_uv` is one stored number and counts in memory.
- The gradient has two parts: `dl/dz_v = d_a * m_v * phi'(z_v)` and
  `dl/dh_uv = a_u * d_a * phi_v(z_v) * psi'(s_v)`, where `d_a` is the
  gradient of the loss with respect to the neuron's output.
- A neuron whose multiplier is exactly 0 is not computed and costs nothing.

The full definition is in `docs/formal-language.md` section 5.9. See
[[Node vectors and steering]] for why it is needed.

Still missing:

- Attention, where one neuron scales the signal on a connection between two
  other neurons. The gate scales a whole neuron; attention needs the finer
  form. See the section on attention in [[From skills to language]].
- A formal definition of an episode, a state, an action and a reward, for
  tasks that are games. The stones game and the board games use their own
  code for now.
