# The formal language

**What it is.** A way of writing down, as plain data, exactly how a network
is to be taught, so that a program can run it with no further explanation.
The full specification is `docs/formal-language.md` (version 0.4). This page
is the short version. Terms: [[Glossary]].

**Why it exists.** "We think growing the network helps" cannot be tested,
because nobody can say afterwards whether it was tested. If the recipe is
written as data, then (a) any agent can run exactly the same recipe, (b) a
search can generate recipes by the thousand, and (c) a result can be replayed
step by step. It has already paid for itself: rewriting two agents' Python in
it exposed a slip in one and a flaw in the other.

## 1. How the network is represented

A network is two lists.

```json
{"nodes": [
   {"id": 0, "kind": "in"}, {"id": 1, "kind": "in"},
   {"id": 3, "kind": "hid", "bias": 0.12, "bias_plasticity": 1.0},
   {"id": 2, "kind": "out", "bias": -0.4, "bias_plasticity": 1.0}],
 "connections": [
   {"from": 0, "to": 3, "weight":  1.8, "plasticity": 0.0},
   {"from": 1, "to": 3, "weight": -1.7, "plasticity": 0.0},
   {"from": 3, "to": 2, "weight":  2.2, "plasticity": 1.0}]}
```

Each neuron has an id that never changes. Each connection has a weight
("weight") and a plasticity from 0 (frozen) to 1 (free). That is the whole
state of a network, and it can be saved and rebuilt exactly.

## 2. How operations on the network are represented

There are ten, and they are the only ways a network may change.

| Operation | Written as |
|---|---|
| Add a neuron | `add_node` |
| Remove a neuron | `remove_node` |
| Add a connection | `add_connection` |
| Remove a connection | `remove_connection` |
| Strengthen or weaken a connection | `change_weight` |
| Raise or lower a bias | `change_bias` |
| Raise or lower plasticity | `change_plasticity` |

Every run records the list of operations it applied, in order. Replaying that
list on the starting network rebuilds the final network exactly. That is the
proof that a strategy did nothing outside the language.

## 3. What a rule may look at

A rule may only decide from a fixed list of observations. This matters as
much as the operations: a rule that could look at anything could hide any
amount of hand-built cleverness.

| Observation | Meaning |
|---|---|
| `error`, `score`, `mastered` | How wrong the network is on a task (the loss); share of questions right (the accuracy); all right (learned) |
| `stalled` | The loss has stopped falling |
| `slope` (the pull) | Which way a task wants a weight to move (the gradient) |
| `dependence` | How far a task's accuracy falls if a neuron is silenced (the ablation effect) |
| `activity` | How active a neuron is |
| `age`, `step`, `size` | How old a neuron is; how far the run has gone; how big the network is |
| `work` | Connection uses so far |

## 4. A rule

A rule says: **when** something is observed, **do** an operation, **on**
chosen neurons or connections, **by** some amount.

Gradient descent itself is one rule:

```json
{"when": "always",
 "do": [{"change_weight": {"on": "existing", "by": {"times": [-0.5, "slope"]}}}]}
```

In words: at every step, change every existing connection by minus one half
times its gradient.

The growth rule is another:

```json
{"when": {"all": [{"stalled": {"window": 200, "drop": 0.01}},
                  {"not": {"mastered": "current"}}]},
 "do": [{"add_node": {"connect_from": "inputs", "connect_to": "outputs",
                      "strength": {"normal": 0.1}}}]}
```

In words: when the loss has fallen less than 1% over 200 steps and the task
is not learned, add a neuron connected from the inputs to the outputs with
small random weights.

## 5. A strategy

A strategy is a starting network, a list of rules applied every step, a
schedule saying which task to practise, and a stopping condition. The
strategies written so far are in
`growing_networks/work/language/strategies/`: gradient descent alone, grow
when stuck, grow with a lined-up neuron, grow then remove what is idle, protect
by freezing, and eight schedules.

## 6. How tasks are represented

A task is a named, complete list of questions and answers in plain values
(true, false, small numbers). It says nothing about how those values become
numbers on neurons. That translation is a separate, named **representation**
([[Representations]]), recorded with every experiment. Keeping the two apart
is what lets the same task be tried under several representations.

Which task is being asked is not represented in the network's input at all,
today: each task has its own output neuron. See "How the network knows which
task" in [[How a network is taught here]].

## 7. What was added in round three

- **Rule state.** A strategy can keep a number per connection from one step to
  the next. This is what a per-connection step size needs, and the rule that
  learned the bracket tasks is now written as data.
- **Local rules.** One small rule that looks only at one connection or neuron,
  applied everywhere. The checker refuses a rule that reads anything outside
  its own neighbourhood.
- **Work as the cost** of every run, tests included.
- **Schedules** written as ordinary rules.

## 8. What it cannot say yet

- Growing or removing a neuron as a *local* rule.
- Choosing which questions to show.
- Connections that loop back (state carried between steps inside the network).
- Changing the representation during a run.

## 9. A hypothesis in this language

A hypothesis is an experiment record whose prediction a program can check:

```json
{"id": "g000-grow-when-stuck",
 "arms": {"plain": "gradient-only", "grow": "grow-when-stuck"},
 "tasks": ["same"], "representation": "signed", "seeds": [0,1,2,3,4,5,6,7,8,9],
 "prediction": {"all": [
   {"measure": "mastered:same", "arm": "plain", "is": "<=", "value": 0, "stat": "max"},
   {"measure": "steps_to_mastery:same", "arm": "grow", "is": "<", "value": 5000}]}}
```

In words: plain gradient descent never learns "same"; the growth rule
learns it within 5,000 steps on the middle run of ten. A program computes
the verdict.

## 10. Is there a better space than this? Embeddings

**The person's hunch.** Language models work because every token is turned
into an embedding: a list of numbers in which similar meanings sit close
together. Perhaps we need the same for the network, for tasks, and for the
changes we make, with a translation from that space to the basic operations.

**The coordinator's view.** The language above is *symbolic*: every operation
is named exactly, which is why a run can be replayed to the last digit. An
embedding is *learned and continuous*: similar things are near each other,
which is what lets a system generalise to things it has not seen. The two are
not rivals. They belong at different levels:

| Level | Keep exact | Make learned |
|---|---|---|
| What is done to the network | The ten operations, applied exactly and logged | |
| What a rule looks at | | A small list of numbers kept at every neuron and connection, updated every step: an embedding of "what this neuron is doing and has been doing" |
| How the rule decides | | A small learned function from that list to a score for each operation; an operation fires when its score is high enough |
| What a task is | Its exact questions and answers, for scoring | A learned description that is fed to the network, in which similar tasks sit close together |

In this picture the **embedding lives at each neuron**, the **kernel** is the
small function that reads it, and the **primitives stay exact** because the
kernel's output is turned into a yes-or-no for each operation. That keeps the
fidelity the person asked for, since nothing is ever done to the network
except one of the ten operations, and it gives the rule a space in which to
generalise. Round three made the two ingredients available: rule state per neuron
and connection, and local rules. The step not yet taken is to *learn* the
kernel and the per-neuron numbers instead of writing them by hand.

**What is known from published work (from memory, not checked).** Three
lines of work are close to this: "learned optimizers", where a small network
decides each weight's change from that weight's own history; "neural
cellular automata", where one small learned rule applied at every cell grows
a whole pattern; and "hypernetworks", where one network produces another
network's weights from a description. None of them, as far as the
coordinator knows, also adds and removes neurons while protecting earlier
tasks.

**What our own evidence says so far.**

- A local rule found on networks of 8 neurons kept working at 16 (`s201`). That
  supports the idea that a per-neuron rule generalises across network size.
- A learned description of each task put similar tasks close together, but
  the network could not use it to pick up a new task (`l010` to `l014`). So a
  task embedding that is merely *fed in* is not enough. It probably has to
  *steer* the network, for example by scaling which hidden neurons are active.

These are filed in the idea log under the theme "Embeddings for the network,
for tasks and for changes".
