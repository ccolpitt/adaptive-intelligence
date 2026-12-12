# How a network is taught here

This page explains the moving parts of the "growing networks" experiments, in
the order you need them. Terms: [[Glossary]]. Tasks: [[Tasks and skills]].

## 1. The network

The networks are small. A typical one has 2 to 5 input nodes, between 0 and
about 20 hidden nodes, and one output node per task. The ladder network is
the large exception, with a few hundred hidden nodes.

Signals flow one way: from the inputs, through the hidden nodes, to the
outputs. An input may also connect straight to an output, skipping the hidden
nodes. In almost every experiment so far a hidden node reads only the inputs,
so there is a single layer of hidden nodes. The design allows a hidden node
to read hidden nodes added before it, but the rules have not used that yet.

A network usually **starts with no hidden nodes at all**: only connections
from inputs to outputs. Hidden nodes are added when a rule says so.

## 2. How the network knows which task it is doing

This is a design decision, and we tested it.

**What we do: one output node per task.** The network is not told which task
is being asked. It answers *every* task at once, each on its own output node,
and we read the node for the task we care about. During training, only the
output node of the task being taught receives corrections.

For tasks where the operation is part of the question, such as "a (operator)
b", the operator is simply one of the inputs: the network sees "2, times, 1"
and must act on the middle input. So adding and multiplying are told apart by
an input, inside one task.

**What we compared it with.**

- *A task signal.* One shared output, plus extra inputs that say which task
  is meant. This did worse: 45 of 60 runs mastered both tasks, against 60 of
  60 for one output per task, and it needed a bigger network.
- *A learned description of each task.* Each task gets a few learned numbers,
  fed in as extra inputs. Similar tasks did end up with similar numbers. But
  the network could not use the description to pick up a new task.

**What this means for the long term.** One output per task cannot be the
final answer. A system that talks, plays the piano and fills in a spreadsheet
cannot have a separate set of outputs for every job, and it has to work out
*from its inputs* what is being asked. That needs the task to be described in
the input, in a form where similar tasks look similar. Our first attempt at
that (the learned description) gave closeness but no usable access. It is an
open problem, and it is where the idea of embeddings for tasks belongs
([[The formal language]]).

## 3. How strengths are changed: gradient descent

Almost every experiment trains the network by gradient descent with
backpropagation, the standard method. Each step:

1. Show the network every question of the current task.
2. Measure the error.
3. For every connection, work out its **pull**: which way its strength should
   move to reduce the error.
4. Move every strength a little that way.

Gradient descent changes strengths and biases. It never adds or removes
anything. Everything below is what we add around it.

## 4. How the network grows

**The growth rule.** Train by gradient descent. If learning **stalls** (the
error stops falling and the task is not mastered), add one hidden node, wire
it in, and carry on.

Refinements that were measured:

| Refinement | What it does | Result |
|---|---|---|
| Lined-up new node | Draw several candidate nodes and keep the one whose output best matches the error that remains | Exactly one node on 100 of 100 runs, where a random node often needed two or three |
| Better stall test | Also require that the size of the correction is not growing; later, count wrong questions | False alarms cut from 55% to 5 to 15% |
| Remove what is idle | After mastery, delete nodes and connections no task needs | Ends at the smallest known network on 180 of 180 runs |
| An error whose pull does not fade | Fixes "wall one" (see below) | 120 of 120 runs |

## 5. How old tasks are protected

When a second task is taught, training can damage the first. Four ways of
handling that were compared:

| Way | What it does | What happened |
|---|---|---|
| Plain | Just train the new task | Tiny tasks: loses a little (0.990 kept, worst run 0.75). Games: loses a lot. |
| Revisit | Mix old questions back in | Keeps tasks, costs several times the work |
| Freeze-and-read | Freeze the nodes old tasks depend on; let the new task read every node | Keeps every task. Nodes are reused by reading. |
| Kept apart | Give each task its own nodes | Keeps every task. Nothing is shared: 66 nodes for 32 tasks. |

**What "freeze" really means.** Freezing fixes what a hidden node *computes*
(the connections coming into it). It does not stop other tasks *using* that
node. A new task's output node can connect to a frozen node and read it.
That is how 32 tasks ended up on 19 nodes: later tasks mostly read nodes
that already existed.

**What freezing costs.** A frozen node cannot be reshaped to serve a new
task better. So the network grows a new node where reshaping an old one
would have done. With infinite tasks and finite neurons, freeze-only cannot
be the final rule. See the rethink below, and the open tension in
[[Findings]].

## 6. How nodes are shared more tightly: the rethink

Four particular tasks fit in three hidden nodes. Freeze-and-read uses four.
To get to three, old nodes must change.

**The rethink.** Before adding a node for a stalled new task, redraw the
hidden strengths and teach *all* tasks so far together for a short while. If
that masters everything, no new node is needed.

It reaches three nodes on 19 of 20 runs, at 5.8 times the work of the
kept-apart rule. Two attempts in three are wasted, because the network is not
yet big enough for any reshaping to work. A cheap way to predict that is the
next step.

## 7. What to practise next: the schedule

With several tasks, something must decide which to practise. The best simple
schedule found: practise the newest task; every five steps or so, test the
old ones; go back only to one that has slipped. Testing costs work, so
testing every step is wasteful.

## 8. Wall one, and how it fell

**The symptom.** On about half of a random set of small tasks, the growth
rule got stuck with exactly one question answered wrongly, and stayed stuck.

**The cause.** The output node was saturated: confidently giving the wrong
answer for that one question. With the usual error, the pull on a saturated
output is multiplied by almost zero. So the one thing that needed fixing
received almost no correction.

**The fix.** Train on an error whose pull does not fade when the output is
confidently wrong. Result: 120 of 120 runs mastered, with no extra nodes.
This is a known cure in published work (it is the pull given by the
"cross-entropy" error), which we had not been using.

## 9. Learning with no error passed backwards

One strategy found by the search never uses backpropagation.

1. When a hidden node is needed, draw 32 candidates. Each is a node connected
   to the inputs with random strengths.
2. For each candidate, compute its output on every question, and measure how
   well that pattern matches the error still left at the output.
3. Keep the best candidate. **Its incoming strengths are never changed
   again.**
4. Adjust only the connections going *into the output node*. Each is changed
   in proportion to the output's error times the value the connection
   carries. Nothing is passed further back.

So the hidden nodes are chosen, not trained. This was the cheapest method on
small true-or-false tasks. Whether it survives on harder tasks is discussed
in [[Theory notes]].

## 10. One small rule applied at every node

The person's idea: treat the network itself as the picture, and slide one
small rule over it, the way a convolution slides one small detector over an
image.

The version tested looks at one node at a time: how active it is, the pull on
the output it feeds, whether a mastered task depends on it, and how old it
is. It answers with an operation for that node: freeze it, remove it, recycle
it, or grow beside it. The same rule runs at every node every five steps.

Found on networks of at most 8 hidden nodes, it still worked on networks of
16, where it mastered 0.992 of tasks against 0.817 for the best rule that
looks at the whole network.
