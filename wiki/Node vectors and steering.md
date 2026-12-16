# 20261213 Node vectors and steering

*A major hypothesis of the project, proposed by the project owner on 12
December 2026: every neuron should carry a vector that says what it is for.
This page states the hypothesis, explains how meaning arises in a language
model, explains gates (earlier called "steering") with a worked example, and
reports what was found. Read it if you want to know why we measured which
neurons a task relies on, and why the answer so far is "not as a stored
vector". Brought up to date on 13 December 2026, after round ten.*

Symbols are defined in [[Formal definitions]]. Plain-word meanings are in
[[Glossary]]. Findings are in [[Findings]]. Older pages and file names say
"node" for what this wiki now calls a neuron, and "node vector" for the
vector of a hidden neuron. A **hidden neuron** sits between the inputs and
the answer. A **task** is one exact job with a complete list of questions.

## The hypothesis

> **Every neuron should carry a vector that says what the neuron is for. With
> that vector, a network can be grown in the right place, protected in the
> right place, and switched on only where it is needed, so that it learns
> many skills without forgetting and without wasting work.**

The reasoning. When the network is stuck on a task, it must decide where to
put a new neuron and what to connect it to. Today it decides blindly: a new
neuron is connected to all the inputs, and every later task reads every
neuron. If we knew which neurons are involved in the skill at hand and which
belong to other skills, we could build on the first and leave the second
alone. (A skill is a family of related tasks.)

**Status on 13 December 2026: against, in its simplest form, three times.**
A vector stored at every neuron did not make growth or protection cheaper
(findings C9, J2 and K4). Section "First results" below gives the numbers.
The project treats this as a working hypothesis, not a conviction: it will
be dropped if the evidence keeps going against it.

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

## The same idea for neurons and tasks

Give each neuron $v$ a vector $e_v$ and each task $T$ a vector $z_T$, both
lists of $k$ numbers (in $\mathbb{R}^k$).

**Version 1: a record (simplest, tested first).** The neuron vector is a
running record of which tasks the neuron has mattered to. During training on
task $T$, the backward pass gives the attribution $A(v, T)$ for free: how
much neuron $v$ contributed to the loss on $T$. The record is updated by

$$e_v \leftarrow (1 - \eta)\, e_v + \eta\, A(v, T)\, z_T .$$

Here $\eta$ is a small number that sets how fast the record changes. With
one coordinate per task ($z_T$ a vector with a 1 for task $T$ and 0
elsewhere) $e_v$ is literally a list: "how much each task leans on me". This
satisfies condition (1) only. It is a record of the neuron's experience, as
the project owner described.

**Version 2: a key (the real proposal).** Let the neuron vector decide when
the neuron is active. For task $T$, each hidden neuron gets a **gate**

$$\gamma_v(T) = \sigma\!\left(\beta\, (e_v \cdot z_T) - \theta\right) \in (0, 1), \qquad a_v = \gamma_v(T)\, \varphi_v(z_v).$$

Here $\sigma$ is the sigmoid curve, $\beta$ and $\theta$ are numbers that set
how sharp and how high the threshold is, $\varphi_v$ is the neuron's
activation function (the curve it applies to the sum of its inputs), $z_v$
is that sum, and $a_v$ is the neuron's output. A neuron whose vector points
the same way as the task's vector is switched on. A neuron whose vector
points elsewhere is switched off for that task. Now all three conditions
hold: the vectors affect the answer, so gradient descent shapes them, and
tasks that need the same neurons are pushed toward similar vectors. Similar
tasks end up near each other for the same reason similar words do.

**The rule of no outside hands.** In version 2 the gate is computed inside
the network from the task's vector, which enters through the ordinary
inputs. That meets the project owner's rule of 13 December 2026
([[Formal definitions]], section 0). A table of on-or-off settings per task,
kept outside the network, would not.

## What the vectors would buy

| Problem today | What the vectors would do about it |
|---|---|
| A new neuron is wired blindly | Connect it to the neurons whose vectors are closest to the task's vector, and let it read them |
| Old tasks are protected by freezing whole neurons for ever (setting to zero how easily the weights into them can change) | A neuron that is switched off for a task receives no gradient from it. Protection becomes automatic and graded, and the neuron stays free to change for the tasks that do use it |
| Every task reads every neuron, so compute grows with the size of the network | Only the switched-on part fires, and only that part is charged as compute |
| Nothing says which tasks are related | Distance between task vectors says it |
| No specialised regions | Neurons with similar vectors form a region. Regions should appear as the number and variety of skills grows, as they did in the brain, without being designed |

This would be one mechanism for five things we have been treating
separately: where to grow, what to protect, what to share, what to compute,
and how tasks relate.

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
sets: +1 leaves the output as it is, 0 switches the neuron off, and -1 turns
its output upside down.

**Why adding is not enough: a worked example.** Take two tasks on two
inputs. "Same" answers yes when the inputs are equal. "Different" answers yes
when they are not. One hidden neuron `h` is enough for both: it gives +1 when
the inputs are equal and -1 when they are not.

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
extra inputs learned both of two tasks on 45 of 60 runs, where a separate
output per task never failed (60 of 60). (A run is one training from one
random start.) In round four, with a gate that can go from -1 to +1, a
shared output learned all eight tasks on 10 of 10 runs; with the task added
as inputs, on 4 of 10; and with a gate that can only go from 0 to 1, which
cannot turn anything upside down, on 0 of 10 (experiment `s001`; finding
D5). Higher is better in all these counts.

It is also why gates are the route to **shared outputs**: if the same output
neurons must serve many tasks, something has to change what they compute
from one task to the next. See [[Channels and shared outputs]].

## Attention, and where it fits

**What attention is.** In a language model, each token asks a question (a
*query* vector). Every token also offers a label (a *key* vector) and a
content (a *value* vector). The query is compared with every key. Where they
match, that token's value is passed along, in proportion to the match:

$$\mathrm{out}_i = \sum_j \alpha_{ij}\, v_j, \qquad \alpha_{ij} = \mathrm{softmax}_j\!\left(q_i \cdot k_j\right).$$

Here $\mathrm{out}_i$ is what token $i$ receives, $v_j$ is the value of token
$j$, $q_i$ is the query of token $i$, $k_j$ is the key of token $j$, and
softmax turns the scores for one token into shares that add up to one.
Attention is content-based routing: what flows where is decided by
similarity of vectors, on the fly, for each input.

**The key-value cache** is an engineering detail of running such a model.
When it produces text one token at a time, the keys and values of all
earlier tokens do not change, so they are stored instead of recomputed. It
matters only for long sequences.

**The connection to this page.** The gate above *is* attention at the level
of neurons: the task vector is the query, each neuron vector is a key, and
the neuron's activation is the value. So if neuron vectors worked, a first
form of attention would have arisen from the growth mechanism itself.

**What our building blocks lacked.** Attention needs multiplication of one
signal by another. Our connections only add. A network of adding neurons can
imitate a product, but only with many neurons, which is expensive. The gate
was the first, restricted form of a multiplying building block. Since then
the product neuron (a neuron that multiplies two sums of its inputs) and the
softmax group (neurons whose outputs add up to one) have been added and
tested (findings K5, L2 and M2). A softmax group answered 0.97 to 1.00 of
held-back pointer-lookup questions, where a plain network answered 0.00 to
0.04 (finding M2).

**When it should arise on its own.** Three conditions: (1) the
multiplying building block exists; (2) tasks contain several items, and
which item matters depends on the others (bracket expressions, sequences,
game boards); (3) work is being minimised, so routing a signal is preferred
to building a wider network. Conditions (2) and (3) are already present on
the bracket tasks, which is one reason they are so expensive today.

**Attention over time** needs sequences, which need connections with a
delay. One connection with a delay was enough for a first task that needs an
earlier input remembered (finding C8), and attention over the recent symbols was tried in finding N1.

## Published work this resembles (from memory, not checked)

Gating hidden units by task to prevent forgetting; "hard attention to the
task"; scaling a network's features by a description of the task; mixtures of
experts; networks that produce another network's weights. As far as the
coordinator knows, none of these also grows the network using the same
vectors.

## First results (round four, 12 December 2026)

The simplest form was tested: at each hidden neuron, one number per task, a
running average of how much the neuron contributed while that task was
trained. Thirty-two tasks, ten runs, two task sets: 32 random true-or-false
tables on five inputs, and 32 tasks of three skills on six inputs (finding
C9).

| Experiment | Question | Result |
|---|---|---|
| 1 | Does the free record agree with switching a neuron off? | Yes. It ranks neurons almost identically (rank agreement 0.84 to 0.92) |
| 2 | Does wiring a new neuron by vector beat wiring it blindly? | No. No fewer neurons, and reading the inputs only was cheapest |
| 3 | Does protecting by vector beat freezing? | No, though close: up to 30 of 32 tasks kept against 32, with no fewer neurons |
| 6 | Do regions form? | Barely. Slightly above chance (0.53 to 0.56 against 0.48 to 0.49 for shuffled labels) |
| Gates, first try | Do neurons switch off by themselves? | No. Neurons never switched off unless pushed to |

**So the hypothesis is not supported in its simplest form.** The record is
trustworthy, which is worth having, but acting on it did not help yet.

**Later results.** Recomputing the record when it is needed was as good as
storing it at every neuron (finding J2), so the stored vector adds nothing.
Watching which neurons are active did not work in tanh networks, where no
neuron is ever silent, and did work once neurons can be exactly silent
(finding K4; the table is in [[From skills to language]]).

**Gates do work, for a different purpose.** The agent `shared-io` found that
one answer neuron can serve many tasks when the task multiplies each hidden
neuron by a number from -1 to +1, and cannot when the multiplier is limited
to 0 to 1 (10 of 10 runs against 0 of 10). So the gate in the formula on this
page should be allowed to go negative. It also found that gates do not
protect old tasks by themselves (finding D5).

What the first test left out, each of which could change the answer:
reviewing old tasks; learned vectors in which similar tasks sit close,
instead of a plain list; protection per connection instead of per neuron; and
any margin in training. Full account: `swarm/agents/vectors/handoff.md`.

## The experiments that were planned

| # | Question | How it is answered | Outcome |
|---|---|---|---|
| 1 | Does the cheap record (version 1) say the same as the expensive test? | Compare $A(v,T)$ with the ablation effect $D(v,T)$ (how far the task's accuracy falls when the neuron is switched off) on the task-ladder network | Yes (finding C9) |
| 2 | Does wiring a new neuron by vector similarity beat wiring it to everything? | Same tasks, same rule, two ways of wiring. Compare tasks learned, then work | No (finding C9) |
| 3 | Does protection by vector beat freezing? | Scale each neuron's plasticity (how easily its weights can change) by how little other tasks lean on it. Compare with freezing and with nothing frozen, at 8, 16 and 32 tasks | No (finding C9) |
| 4 | Do gates (version 2) let one set of outputs serve many tasks? | See [[Channels and shared outputs]] | Yes, with signed gates (finding D5) |
| 5 | Do related tasks end up with nearby vectors, and does a new task learn faster when started from a nearby vector? | Hold tasks back; find only the new task's vector with the network fixed | No result is recorded in [[Findings]] |
| 6 | Do regions form? | Cluster the neuron vectors after many tasks of several skills | Barely (finding C9) |

What would refute the hypothesis: wiring by vector does no better than wiring
to everything (experiment 2), and protection by vector keeps tasks no better
than plain training (experiment 3). The first happened in the simple form.
The second did not: protection by vector kept up to 30 of 32 tasks, where
plain training kept 1 or 6, though freezing kept all 32 (finding C9).
