# Node vectors and steering

This page states a major hypothesis of the project, proposed by the person on
2026-12-12, and the theory around it. Symbols are defined in
[[Formal definitions]]. Plain-word meanings are in [[Glossary]].

## The hypothesis

> **Every node should carry a vector that says what the node is for. With
> that vector, a network can be grown in the right place, protected in the
> right place, and switched on only where it is needed, so that it learns
> many skills without forgetting and without wasting work.**

The reasoning. When the network is stuck on a task, it must decide where to
put a new node and what to connect it to. Today it decides blindly: a new
node is connected to all the inputs, and every later task reads every node.
If we knew which nodes are involved in the skill at hand and which belong to
other skills, we could build on the first and leave the second alone.

## How the meaning-space of a language model arises

A language model starts with a random vector for every word piece (token).
It is trained on one exercise: predict the next token. Nobody tells it what
any word means.

Words that appear in similar surroundings need to make similar predictions.
"Cat" and "dog" are both followed by "barked" rarely and "ate" often. The
cheapest way for the model to make similar predictions for two words is to
give them similar vectors. So training pushes words used alike toward each
other. After enough text, direction and distance in that space carry
meaning. Meaning was never put in. It is what is left when prediction forces
similar things to share.

**The lesson for us.** A space of meaning appears when (1) each thing has a
vector, (2) the vector affects how well the system does its job, and (3)
things that play similar roles are rewarded for having similar vectors.

## The same idea for nodes and tasks

Give each node $v$ a vector $e_v$ and each task $T$ a vector $z_T$, both in
$\mathbb{R}^k$.

**Version 1: a record (simplest, being tested first).** The node vector is a
running record of which tasks the node has mattered to. During training on
task $T$, the backward pass gives the attribution $A(v, T)$ for free (how
much node $v$ contributed to the loss on $T$). Update

$$e_v \leftarrow (1 - \eta)\, e_v + \eta\, A(v, T)\, z_T .$$

With one coordinate per task ($z_T$ a one-hot vector) $e_v$ is literally a
list: "how much each task leans on me". This satisfies condition (1) only.
It is a memory of the node's experience, as the person described.

**Version 2: a key (the real proposal).** Let the node vector decide when the
node is active. For task $T$, each hidden node gets a **gate**

$$\gamma_v(T) = \sigma\!\left(\beta\, (e_v \cdot z_T) - \theta\right) \in (0, 1), \qquad a_v = \gamma_v(T)\, \varphi_v(z_v).$$

A node whose vector points the same way as the task's vector is switched on.
A node whose vector points elsewhere is switched off for that task. Now all
three conditions hold: the vectors affect the answer, so gradient descent
shapes them, and tasks that need the same nodes are pushed toward similar
vectors. Similar tasks end up near each other for the same reason similar
words do.

## What the vectors would buy

| Problem today | What the vectors do about it |
|---|---|
| A new node is wired blindly | Connect it to the nodes whose vectors are closest to the task's vector, and let it read them |
| Old tasks are protected by freezing whole nodes for ever | A node that is switched off for a task receives no gradient from it. Protection becomes automatic and graded, and the node stays free to change for the tasks that do use it |
| Every task reads every node, so compute grows with the size of the network | Only the switched-on part fires, and only that part is charged as compute |
| Nothing says which tasks are related | Distance between task vectors says it |
| No specialised regions | Nodes with similar vectors form a region. Regions should appear as the number and variety of skills grows, as they did in the brain, without being designed |

This is one mechanism for five things we have been treating separately:
where to grow, what to protect, what to share, what to compute, and how
tasks relate.

## What "steering" means

"Steering" was this page's word for one specific thing: letting the signal
that says *which task is being asked* switch hidden neurons on, off, or
upside down. The standard name is **gating**, and the connection that does
it is a **gate**. The rest of the wiki uses "gate".

**First, what a neuron computes.** A neuron takes each of its inputs,
multiplies it by the weight of the connection it arrived on, and adds the
results up. That is its **weighted sum**. It then passes the weighted sum
through its activation function to get its output.

**The ordinary way to tell the network which task is being asked.** Give it
one extra input neuron per task. The neuron for the task being asked is set
to 1 and the others to 0. Like any input, that 1 is multiplied by a weight
and added into the weighted sums of the neurons it connects to. So all it
can do is push a neuron's weighted sum up or down by a fixed amount.

**The gate.** Here the task's input neuron does not add to anything.
Instead, a hidden neuron's output is multiplied by a number that the task
sets: +1 leaves the output as it is, 0 switches the neuron off, and -1
turns its output upside down.

**Why adding is not enough: a worked example.** Take two tasks on two
inputs. "Same" answers yes when the inputs are equal. "Different" answers
yes when they are not. One hidden neuron `h` is enough for both: it gives +1
when the inputs are equal and -1 when they are not.

Now suppose both tasks must be answered by **one shared output neuron**,
which reads `h` through a weight `w`, plus an amount `c` added by the task's
input neuron. The output says yes when `w x h + c` is above zero.

| | "Same" needs | "Different" needs |
|---|---|---|
| Inputs equal (`h = +1`) | `w + c` above zero | `w + c` below zero |
| Inputs not equal (`h = -1`) | `-w + c` below zero | `-w + c` above zero |

With `w` positive, "same" works with `c = 0`. But "different" needs `c`
below `-w` and above `+w` at once, which no number satisfies. Whatever is
added, the output still rises when `h` rises, and "different" needs it to
fall.

With a gate, "different" multiplies `h` by -1 before the output reads it.
The output then sees `-h`, and the same weight `w` gives the right answer.

**What was measured.** In round one, a shared output with the task added as
extra inputs learned the tasks on 45 of 60 runs, where a separate output per
task never failed (60 of 60). In round four, with a gate that can go from -1
to +1, a shared output learned all eight tasks on 10 of 10 runs; with the
task added as inputs, on 4 of 10; and with a gate that can only go from 0 to
1, which cannot turn anything upside down, on 0 of 10 (`s001`).

It is also why steering is the route to **shared outputs**: if the same
output nodes must serve many tasks, something has to change what they
compute from one task to the next. See [[Channels and shared outputs]].

## Attention, and where it fits

**What attention is.** In a language model, each token asks a question (a
*query* vector). Every token also offers a label (a *key* vector) and a
content (a *value* vector). The query is compared with every key. Where they
match, that token's value is passed along, in proportion to the match:

$$\mathrm{out}_i = \sum_j \alpha_{ij}\, v_j, \qquad \alpha_{ij} = \mathrm{softmax}_j\!\left(q_i \cdot k_j\right).$$

Attention is content-based routing: what flows where is decided by
similarity of vectors, on the fly, for each input.

**The key-value cache** is an engineering detail of running such a model.
When it produces text one token at a time, the keys and values of all
earlier tokens do not change, so they are stored instead of recomputed. It
matters only for long sequences.

**The connection to this page.** The gate above *is* attention at the level
of nodes: the task vector is the query, each node vector is a key, and the
node's activation is the value. So if node vectors work, a first form of
attention has arisen from the growth mechanism itself.

**What our primitives lack.** Attention needs multiplication of one signal
by another. Our connections only add. A network of adding nodes can imitate
a product, but only with many nodes, which is expensive. So attention cannot
arise cheaply until there is a multiplicative primitive: a connection whose
signal is scaled by a third node. The gate is the first, restricted form of
it.

**When it should arise on its own.** Three conditions: (1) the
multiplicative primitive exists; (2) tasks contain several items, and which
item matters depends on the others (bracket expressions, sequences, game
boards); (3) work is being minimised, so routing a signal is preferred to
building a wider network. Conditions (2) and (3) are already present on the
bracket tasks, which is one reason they are so expensive today.

**Attention over time** needs sequences, which need connections with a
delay. It is filed until the first tasks with several steps are on the
ladder.

## Published work this resembles (from memory, not checked)

Gating hidden units by task to prevent forgetting; "hard attention to the
task"; scaling a network's features by a description of the task; mixtures of
experts; networks that produce another network's weights. As far as the
coordinator knows, none of these also grows the network using the same
vectors.

## First results (round four, 2026-12-12)

The simplest form was tested: at each hidden node, one number per task, a
running average of how much the node contributed while that task was
trained. Thirty-two tasks, ten runs, two task sets.

| Experiment | Result |
|---|---|
| 1. Does the free record agree with switching a node off? | Yes. It ranks nodes almost identically (0.84 to 0.92) |
| 2. Does wiring a new node by vector beat wiring it blindly? | No. No fewer nodes, and reading the inputs only was cheapest |
| 3. Does protecting by vector beat freezing? | No, though close: up to 30 of 32 tasks kept against 32, with no fewer nodes |
| 6. Do regions form? | Barely. Slightly above chance |
| Gates, first try | No. Nodes never switched off unless pushed to |

**So the hypothesis is not supported in its simplest form.** The record is
trustworthy, which is worth having, but acting on it did not help yet.

**Steering itself does work, for a different purpose.** The agent
`shared-io` found that one answer node can serve many tasks when the task
multiplies each hidden node by a number from -1 to +1, and cannot when the
multiplier is limited to 0 to 1 (10 of 10 runs against 0 of 10). So the
gate in the formula on this page should be allowed to go negative. It also
found that steering does not protect old tasks by itself.

What the test left out, each of which could change the answer: reviewing old
tasks; learned vectors in which similar tasks sit close, instead of a plain
list; protection per connection instead of per node; and any margin in
training. The agent `shared-io` is testing gates for shared outputs, where
steering is needed for a different reason. Full account:
`swarm/agents/vectors/handoff.md`.

## The experiments

| # | Question | How it is answered |
|---|---|---|
| 1 | Does the cheap record (version 1) say the same as the expensive test? | Compare $A(v,T)$ with the ablation effect $D(v,T)$ on the ladder network |
| 2 | Does wiring a new node by vector similarity beat wiring it to everything? | Same tasks, same rule, two ways of wiring. Compare tasks learned, then work |
| 3 | Does protection by vector beat freezing? | Scale each node's plasticity by how little other tasks lean on it. Compare with freezing and with nothing frozen, at 8, 16 and 32 tasks |
| 4 | Do gates (version 2) let one set of outputs serve many tasks? | See [[Channels and shared outputs]] |
| 5 | Do related tasks end up with nearby vectors, and does a new task learn faster when started from a nearby vector? | Hold tasks back; find only the new task's vector with the network fixed |
| 6 | Do regions form? | Cluster the node vectors after many tasks of several skills |

Experiments 1 to 4 are in round four. What would refute the hypothesis:
wiring by vector does no better than wiring to everything (experiment 2),
and protection by vector keeps tasks no better than plain training
(experiment 3).
