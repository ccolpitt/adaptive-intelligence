# The ladder climb

**What was done.** One network was taught 16 tasks in order, from "copy" up
to four-term expressions with brackets, and at the end it could still do all
16. This is experiment `t014`, run by the agent named `tasks` in round three.
Terms: [[Glossary]]. The tasks: [[Tasks and skills]].

**Why it was done.** Until then every task had been mastered by a fresh
network of its own. Nobody had checked whether one network could hold the
whole ladder.

## The result in one table

Medians of three runs, for three ways of showing numbers
([[Representations]]).

| | One node per value | One node holding the size | Binary digits |
|---|---|---|---|
| Tasks kept at the end | 16 of 16 | 16 of 16 | 16 of 16 |
| Hidden nodes, one network | 216 | 497 | 220 |
| Hidden nodes, 16 separate networks added up | 301 | 433 | 285 |
| Work, one network compared with 16 separate ones | 5.7 times more | 6.5 times more | 5.6 times more |

## What the strategy was

1. **Start** with no hidden nodes.
2. **Train** the current task by gradient descent, using a per-connection
   step size.
3. **Grow** when learning stalls: add a hidden node, lined up with the error
   that remains.
4. **When a task is mastered, freeze** every hidden node that exists.
5. **Give the next task its own answer nodes**, connected to the inputs and
   to every hidden node so far, so it can read all earlier work.
6. After each task, **re-test every earlier task**.

## The network, drawn

```mermaid
flowchart LR
  subgraph IN[Inputs, shared by every task]
    x[true/false values x1 x2 x3]
    n[numbers n1 to n4]
    p[operators p1 to p3]
    shape[where the brackets are]
  end
  subgraph HID[One layer of hidden nodes, added over time, then frozen]
    h1[1 node, added for 'same']
    h2[6 nodes, added for equal, one more, add]
    h3[9 nodes, added for calc]
    h4[199 nodes, added for brackets B2, B3, B4]
  end
  subgraph OUT[Answer nodes: a separate set for each task]
    o1[copy ... different]
    o2[equal, less, one more, add]
    o3[calc]
    o4[B1]
    o5[B2, B3, B4]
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

Read it left to right. Every task sees the same input nodes. Hidden nodes
are added in blocks as tasks need them (the counts are medians for "one node
per value", so they add up to 215, not exactly 216). Each task has its own
answer nodes, which read the inputs and **every hidden node that existed when
that task was taught**.

**One important limit of this design: there is a single layer of hidden
nodes. A hidden node reads only the inputs. It cannot read another hidden
node.** So a later task can reuse an earlier node only by having its answer
nodes read it directly. It cannot build a new hidden node *on top of* an old
one. Expressions with brackets are exactly the kind of task that wants that
(work out the inner part, then use it). This is a likely reason the bracket
rungs took 199 nodes and showed no carry-over, and it is the first thing to
change (idea `i102`).

## Hidden nodes added, task by task

One node per value. "Alone" is what a fresh network needed for that task by
itself.

| Task | New nodes in the climb | Nodes alone | Steps in the climb | Steps alone |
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
| B1 | **0** | 6 | **153** | 2,816 |
| B2 | 42 | 63 | 6,235 | 6,517 |
| B3 | 94 | 141 | 8,737 | 7,916 |
| B4 | 63 | 63 | 10,214 | 9,025 |
| **Total** | **216** | **301** | | |

## Were nodes reused?

**Yes, in two clear cases.**

- "Different" needed no new node and 11 steps, against one node and 207 steps
  alone. It is the opposite of "same", so it reads the node "same" built.
- B1 (a operator b) needed no new node and 153 steps, against six nodes and
  2,816 steps alone. Its questions are a smaller case of "calc", taught just
  before.

**And partly elsewhere.** "Add" needed one new node where three are needed
alone, and "calc" nine where thirteen are. Over the whole ladder the one
network used 216 hidden nodes where sixteen separate networks used 301, so
reuse saved about 28% of the nodes.

**A check made on 2026-12-12.** The coordinator re-ran the climb up to the
first bracket task and cut each task's answer nodes off from the hidden nodes
added for earlier tasks. "Add" then got 0% of its questions right, the
calculator task 2%, and the first bracket task 7%. So those tasks do run on
earlier neurons. "Add" needs only 1 new node in the climb because 6 useful
ones are already there; alone it must build 3 from nothing.

**What is still not measured.** Every answer node is *connected* to every earlier
hidden node. How many of those connections it actually *depends on* was not
measured. So we cannot yet say "X percent of nodes are reused by later
tasks". That measurement is filed as idea `i100`, at high priority.

## The catches

1. **It cost more than starting fresh each time.** About 5.7 times the work
   of sixteen separate networks. Every training pass pays for every
   connection the network has, including hundreds of frozen ones the current
   task may not need.
2. **Carry-over showed up on only two tasks.** For B2, B3 and B4, the climb
   took as many steps as learning each alone. Being able to read earlier
   nodes did not make them faster.
3. **The brackets took most of the nodes.** 199 of the 216.
4. **Without freezing the climb fails.** With nothing frozen, 8 to 11 tasks
   were kept, and the network swelled to 642 to 953 hidden nodes.
5. **It was not checked by the protected scorer.** The agent used its own
   exact check. Three runs per column.

## What this means

The ladder can be climbed and held by one network. That is real. But the
project's central claim is that each task should make the next *cheaper*,
and on this ladder that is not yet shown. The network is acting more like a
bookshelf than a brain: it stores each task safely and mostly beside the
others.

## Round four: the climb taken apart

The agent `ladder` re-ran the climb on ten new seeds.

- **Reuse is real.** "Add" depends on 5 earlier neurons, the calculator task
  on 7, the first bracket task on 16 of the 19 that existed. For the three
  big bracket tasks, about three quarters of the work is in their own new
  neurons.
- **About half of the 5.7 times was the old way of counting work.** Counting
  only the operations actually needed for the task being asked, the climb
  costs 2.7 times the compute of 16 separate networks.
- **Letting hidden neurons read hidden neurons halved the network**: 99
  hidden neurons against 219, all 16 tasks still right. The prediction made
  on this page before the experiment held for neurons and steps. It did not
  hold for compute, which stayed at about 2.4 times.
- **Why compute stays high:** each new task's answer neurons are connected
  to every old neuron and trained against all of them at every step.

## What to do next

1. Let new hidden nodes read old hidden nodes, so that a task can be built
   on top of earlier ones and not only beside them (`i102`).
1. Measure how much each rung really depends on earlier nodes (`i100`).
2. Let a new rung read only the few old nodes that matter, and drop nodes
   nothing reads, so the work stops growing with the size of the network
   (`i071`).
3. Try an error whose pull does not fade on the bracket rungs (`i069`).
4. Re-score the networks with the protected scorer.
