# 20261213 The ladder climb

*The story of the first time one network was taught all 16 tasks of the task
ladder, one after another, what it showed, and what later rounds did to the
numbers. Read it to see the central experiment of the project, in a picture
and in tables. Sections 1 to 8 describe round three (12 December 2026) as it
was; section 9 says what is out of date and gives the numbers as they stand
after round ten.*

**The task ladder** is the list of 16 tasks, easiest first: copy, not, and,
or, same, different, a three-term expression, equal, less, one more, add, the
calculator task (calc), and four bracket tasks (tasks of working out
expressions with brackets). What each one asks is in [[Tasks and skills]].
This list is not the Connect Four "solver ladder", which is a yardstick for
game strength. Terms: [[Glossary]].

## 1. What was done, and why

One network was taught the 16 tasks in order, from "copy" up to bracket task
4, and at the end it could still answer every question of all 16. This is
experiment `t014`, run by the agent named `tasks` in round three. (An agent
is one AI session given one written question to investigate.)

Until then every task had been learned by a separate network of its own.
Nobody had checked whether one network could hold the whole task ladder. The
project's two convictions both bear on this: that skills sharing neurons are
learned faster and with fewer neurons (conviction 1), and that a network
that has learned related tasks learns the next one with less work (conviction
2). Both are stated in [[Findings]].

## 2. The result in one table (round three)

Each cell is the median of three runs, for three ways of showing numbers to
the network ([[Representations]]). A **hidden neuron** sits between the
inputs and the answer; the size of a network is counted in hidden neurons.
"Work" here is the round-three count, which charged for every connection
asked about on every question; section 9 explains why that count was too
high. The last row is a ratio of two costs, the work of the one network
divided by the work of 16 separate networks, one per task. Below 1 would be
good. These figures are above 1, which is bad.

| | One neuron per value | One neuron holding the size | Binary digits |
|---|---|---|---|
| Tasks of the 16 still learned at the end | 16 of 16 | 16 of 16 | 16 of 16 |
| Hidden neurons in the one network | 216 | 497 | 220 |
| Hidden neurons in 16 separate networks, added up | 301 | 433 | 285 |
| Work of the one network divided by work of 16 separate ones | 5.7 | 6.5 | 5.6 |

## 3. What the teaching recipe was

1. **Start** with no hidden neurons.
2. **Train** the current task by gradient descent (the standard way of
   changing weights to lower the loss), using a separate step size for each
   connection.
3. **Grow** when learning stalls: add a hidden neuron, lined up with the
   error that remains.
4. **When a task is learned, freeze** every hidden neuron that exists. To
   freeze is to set to zero how easily the weights into a neuron can change,
   so that later tasks cannot change what the neuron computes. Later tasks
   can still read it.
5. **Give the next task its own answer neurons**, connected to the inputs
   and to every hidden neuron so far, so that it can read all earlier work.
6. After each task, **test every earlier task again**.

Each step of this recipe is a written rule that the program runs by itself,
so the climb meets the rule of no outside hands ([[Formal definitions]],
section 0).

## 4. The network, drawn

```mermaid
flowchart LR
  subgraph IN[Inputs, shared by every task]
    x[true/false values x1 x2 x3]
    n[numbers n1 to n4]
    p[operators p1 to p3]
    shape[where the brackets are]
  end
  subgraph HID[One layer of hidden neurons, added over time, then frozen]
    h1[1 neuron, added for 'same']
    h2[6 neurons, added for equal, one more, add]
    h3[9 neurons, added for calc]
    h4[199 neurons, added for bracket tasks 2, 3, 4]
  end
  subgraph OUT[Answer neurons: a separate set for each task]
    o1[copy ... different]
    o2[equal, less, one more, add]
    o3[calc]
    o4[bracket task 1]
    o5[bracket tasks 2, 3, 4]
  end
  IN --> HID
  IN --> OUT
  h1 --> o1
  h1 --> o2
  h2 --> o2
  h1 --> o3
  h2 --> o3
  h3 --> o3
  h2 --> o4
  h3 --> o4
  h2 --> o5
  h3 --> o5
  h4 --> o5
```

Read it left to right. Every task sees the same input neurons. Hidden
neurons are added in blocks as tasks need them (the counts are medians for
"one neuron per value", so they add up to 215, not exactly 216). Each task
has its own answer neurons, which read the inputs and **every hidden neuron
that existed when that task was taught**.

**A limit of this design in round three.** There was a single layer of hidden
neurons. A hidden neuron read only the inputs. It could not read another
hidden neuron. So a later task could reuse an earlier neuron only by having
its answer neurons read it directly, and could not build a new hidden neuron
*on top of* an old one. Expressions with brackets are exactly the kind of
task that wants that: work out the inner part, then use it. Round four lifted
this limit (section 9).

## 5. Hidden neurons added, task by task (round three)

One neuron per value. "Alone" is what a separate network needed for that task
by itself. A step is one pass over a task's questions followed by one
adjustment of the weights; fewer is better.

| Task | New neurons in the climb | Neurons alone | Steps in the climb | Steps alone |
|---|---|---|---|---|
| copy, not, and, or | 0 | 0 | 1 to 13 | 0 to 14 |
| same | 1 | 1 | 207 | 207 |
| different | **0** | 1 | **11** | 207 |
| three-term expression | 0 | 0 | 50 | 39 |
| equal | 3 | 3 | 1,439 | 1,510 |
| less | 0 | 0 | 102 | 114 |
| one more | 2 | 3 | 1,064 | 1,445 |
| add | 1 | 3 | 1,066 | 1,379 |
| calc | 9 | 13 | 2,879 | 3,284 |
| bracket task 1 | **0** | 6 | **153** | 2,816 |
| bracket task 2 | 42 | 63 | 6,235 | 6,517 |
| bracket task 3 | 94 | 141 | 8,737 | 7,916 |
| bracket task 4 | 63 | 63 | 10,214 | 9,025 |
| **Total** | **216** | **301** | | |

## 6. Were neurons reused?

**Yes, in two clear cases.**

- "Different" needed no new neuron and 11 steps, against one neuron and 207
  steps alone. It is the opposite of "same", so it reads the neuron "same"
  built.
- Bracket task 1 (a operator b) needed no new neuron and 153 steps, against
  six neurons and 2,816 steps alone. Its questions are a smaller case of
  "calc", taught just before.

**And partly elsewhere.** "Add" needed one new neuron where three are needed
alone, and "calc" nine where thirteen are. Over the whole task ladder the one
network used 216 hidden neurons where 16 separate networks used 301, so
reuse saved about 28% of the neurons.

**A check made on 12 December 2026.** The coordinator (the AI session that
repeats one main result of each agent) re-ran the climb up to the first
bracket task and cut each task's answer neurons off from the hidden neurons
added for earlier tasks. "Add" then answered 0% of its questions right, the
calculator task 2%, and bracket task 1 7%. So those tasks do run on earlier
neurons. "Add" needs only 1 new neuron in the climb because 6 useful ones
are already there; alone it must build 3 from nothing.

## 7. What was not yet measured in round three

Every answer neuron was *connected* to every earlier hidden neuron. How many
of those connections it actually *depended on* was not measured, so we could
not yet say "X percent of neurons are reused by later tasks". Round four
measured it (section 9).

## 8. The catches seen in round three

1. **It cost more than starting fresh each time.** About 5.7 times the work
   of 16 separate networks, which is bad. Every training pass paid for every
   connection the network had, including hundreds of frozen ones the current
   task might not need.
2. **Carry-over showed up on only two tasks.** For bracket tasks 2, 3 and 4,
   the climb took as many steps as learning each alone. Being able to read
   earlier neurons did not make them faster.
3. **The brackets took most of the neurons**: 199 of the 216.
4. **Without freezing the climb fails.** With nothing frozen, 8 to 11 tasks
   were kept, and the network swelled to 642 to 953 hidden neurons.
5. **It was not checked by the protected scorer** (the fixed program that
   scores tasks the same way every time). The agent used its own exact
   check. There were three runs per column, so the figures are not firm.

**What this meant then.** The task ladder can be climbed and held by one network.
That is real. But the project's central claim is that each task should make
the next *cheaper*, and on the task ladder that was not shown. The network acted
more like a bookshelf than a brain: it stored each task safely and mostly
beside the others. This is "not yet" for conviction 1, not a refutation of
it ([[Findings]]: finding B4).

## 9. What later rounds changed

Each line says what was measured, and whether the number is good or bad.
The ratio in every line is the learning compute ratio: the compute of the
one network divided by the compute of 16 separate networks, below 1 good.

| When | What was changed | Learning compute ratio | Good or bad | Where |
|---|---|---|---|---|
| Round three | The climb above, round-three counting | 5.6 to 6.5 | Bad | [[Findings]]: finding B4 |
| Round four | Count only the operations needed for the task being asked | 2.7 | Bad, and about half of the earlier 5.7 came from how work was counted | finding B7 |
| Round four | Let a hidden neuron read hidden neurons (99 hidden neurons instead of 219, all 16 tasks right on 7 of 7 runs) | 2.4 | Bad, though the network is half the size | finding B6 |
| Round five | Train on cross-entropy, which cut the network from 99 to 30 hidden neurons; each task keeps only the 8 earlier neurons it relies on most | 1.6 (range 1.16 to 2.06) | Bad | finding J7 |
| Round six | A larger network, and a learner that chooses its own next task | about 1.03 | About equal, not yet below 1 | finding K3 |
| Round seven | Weights left open, easy-to-hard order, lessons only on tasks that slipped, fixed size tuned | about 0.85 (33 of 40 runs below 1) | Good, narrowly | finding L4 |
| Round eight | Tuned further; against separate networks made of the same kind of neuron | 0.62 to 0.68 | Good | finding M4 |
| Round eight | Separate networks may use product neurons | 0.95 to 1.01 | Level | finding M4 |
| Round nine | Separate networks grown from small with a warm-up (bracket tasks only) | 2.0 to 2.55 | Bad | finding N4 |
| Round ten | One shared network grown from small, on the whole task ladder | 4.40 | Bad | finding O1 |
| Round ten | Groups of neurons joined only where a quick test of 32 questions says so, on the whole task ladder | 1.10 | Slightly bad | finding O1 |

In round five, the cause of the remaining cost was found: the three large
bracket tasks are 99% of the compute, and each takes about 8,000 training
steps whether or not earlier neurons exist (finding J7). Reuse is real, as
the round-four re-run of this climb on ten new random starts showed:
"add" depends on 5 earlier neurons, the calculator task on 7, and bracket
task 1 on 16 of the 19 that existed; for the three large bracket tasks about
three quarters of the work is in their own new neurons (finding B5). The
step saving later became large when weights are left open: bracket task 3
took 362 training steps after bracket tasks 1 and 2, against 1,300 alone
(finding J5).

**Where this leaves the climb.** Against separate networks of a fixed, tuned
size, one network holds the whole task ladder for about two thirds to 0.85 of the
compute and about a third of the stored numbers (finding L4). Against the
cheapest separate networks we know how to build, which start small and grow,
it is not yet cheaper (findings N4 and O1). The sources of the remaining cost
are known, and the next step is to let a joining task start on only the part
of a group of neurons that it needs (finding O1). In round eleven the
agent `joinsmall` has this question.
