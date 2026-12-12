# A formal language for networks, operations, strategies and hypotheses

*Version 0.4, 2026-12-12 (round three: work as the unit of cost, memory inside a strategy, local rules applied everywhere, schedules inside the interpreter: sections 5.5 to 5.7 and 13.8; grammar 0.4 in section 8; schedules in section 13, task descriptions in section 14). Written by the agent `language`. Version 0.1 (a
first design) is in the git history. This version has an interpreter that runs
every example below. It is the design of the "teaching strategy" part in
`docs/components.md`.*

## Why this exists

"We think growing the network helps" cannot be tested, because nobody can say
afterwards whether it was. A hypothesis has to be precise enough that a
program can run it and compute the verdict. That needs four things written
down exactly: what a network is, what can be done to it, what a rule is
allowed to look at, and what counts as the prediction coming true.

The test of this language is simple. **Anything an agent wants to try must be
writable in it, and anything written in it must run with no further
explanation.** If an idea cannot be written, the language is missing
something, and that is a finding. Section 11 lists what it cannot say yet.

## What changed since 0.1, and what was shown

- There is an interpreter: `growing_networks/work/language/gnlang.py`. It runs
  a strategy written as data and changes the network only through the ten
  basic operations.
- The two arms of the first growing experiment (gradient descent alone; add a
  node when learning stalls) are written as data and reproduce that
  experiment's numbers exactly: steps to mastery, hidden nodes, connections,
  and the final network down to the last digit, on 6 tasks, 10 seeds and 2
  arms. This is a recorded experiment (`l000-interpreter-reproduces-g000`,
  verdict supported).
- Every run keeps a trace, the list of operations applied. Rebuilding the
  network from the trace alone gives the identical network. A test checks this
  for every example strategy and for random ones.
- The rules written by hand by the agent `growth` (a gate on the size of the
  slope, large starting strengths, a node lined up with the remaining error,
  growing then removing idle parts, learning a second skill with the first
  protected) are all written as data and give that agent's exact networks,
  with one exception that turned out to be a flaw in the Python (end of section 9).
- A generator draws random valid strategies; section 8 says how many exist.
- Three of the open questions in 0.1 are settled (section 9).
- **0.3 (round two):** a new rule family for sequences (freeze what old tasks depend on, then add a lined-up node at once; grammar 0.4);
  the interpreter can take its random numbers from tables a caller supplies (`gnlang.TableRNG`), so another engine can be checked against it on the same numbers;
  section 13 lays out the space of schedules (what to practise next) and measures the simple ones; section 14 tests a learned description of a task.

- **0.4 (round three):** every result now carries **work** (connection uses; section 5.7), and a look at a task costs work like a practice step.
  A strategy can **keep a number per connection or per node** between steps (`memory`, section 5.5); with that the per-connection step rule
  that mastered the bracket tasks is written as data. A strategy can state **one small local rule and apply it at every place** (`kernels`, `apply`, section 5.6),
  with a check that the rule reads only local things, and a size that does not grow with the network. The schedules of round two are
  written as strategies and run by the interpreter (section 13.8), and the question left open at the end of round two (is "go back only to a slipped task"
  still cheapest once looking costs something?) is answered in section 13.9.

## 1. A network

A network is a list of nodes and a list of connections.

| Thing | Has |
|---|---|
| Node | an id that never changes; a kind (input, hidden, output); a bias; a bias plasticity from 0 to 1 |
| Connection | the node it comes from; the node it goes to; a strength (any number, may be negative); a plasticity from 0 to 1 |

Signals flow one way, from inputs through hidden nodes to outputs. Each node
adds up (strength × incoming signal) over its connections, adds its bias, and
passes the total through a activation function. The activation function is a
setting of the strategy (`hidden_squash`) and of the way the task is shown to
the network (the output squashing). A network is saved as plain data
(`Network.to_dict()`), so any network that appears in a result can be rebuilt
exactly.

## 2. The operations: the only ways a network may change

| # | Operation | Written as | Allowed when |
|---|---|---|---|
| 1 | Add a node | `add_node(bias)` | always; the new node has no connections |
| 2 | Remove a node | `remove_node(node)` | the node is hidden |
| 3 | Add a connection | `add_connection(from, to, strength)` | `from` comes before `to`; `to` is not an input; no such connection yet |
| 4 | Remove a connection | `remove_connection(from, to)` | the connection exists |
| 5, 6 | Strengthen, weaken | `change_weight(from, to, amount)` | the connection exists; the actual change is amount × plasticity |
| 7, 8 | Raise, lower a bias | `change_bias(node, amount)` | the node is not an input; the actual change is amount × plasticity |
| 9, 10 | Raise, lower plasticity | `change_plasticity(amount, from, to)` or `(amount, node)` | result is held between 0 and 1 |

These are implemented in `growing_networks/core/network.py`. Gradient descent
is not on this list. It is a recipe that computes an amount for every
connection and bias and then calls 5 to 8. In a strategy it is two actions
(section 5.4). The interpreter writes every operation it applies into the
trace, and the replay uses nothing else.

## 3. The observations: what a rule is allowed to look at

A rule may only decide from quantities on this list. A rule that could look at
anything could hide any amount of hand-built cleverness. "Cost" is counted in
passes: one pass is every question of one task going through the network once.

| Observation | Meaning | Cost |
|---|---|---|
| `error(task)` | how wrong the network is on the task right now | 1 pass |
| `score(task)`, `mastered(task)` | share of questions right; all right | 1 pass |
| `stalled(window, drop)` | the error has not fallen by the share `drop` over the last `window` steps | free (uses the history) |
| `slope(connection)`, `slope(bias of node)` | how much the error rises if this strength is raised. Defined for a connection that does not exist too: there it says how much a new connection would help. (0.1 called this `pull`; the sign is the slope's, so descent is minus a rate times the slope.) | 1 pass for all of them together, shared with `error` |
| `slope_norm`, `slope_norm_allowed` | the size of all slopes of existing connections and biases; or of every connection that could exist too | free once the slopes are measured |
| `ago(series, n)` | the value of the error or of a slope size n steps ago | free |
| `dependence(node, task)` | how far the score falls if the node is silenced | 1 pass per node, plus one |
| `breaks(node or connection, tasks)` | how many of the tasks that are mastered now would not be if the node were silenced or the connection removed (the connection is tried on a copy) | 1 pass per task |
| `activity(node)` | the node's average absolute output | 1 pass |
| `weight`, `abs_weight`, `plasticity`, `bias` | what the network holds now | free |
| `size` | number of nodes, hidden nodes, connections | free |
| `age(thing)` | steps since a node or connection was added | free |
| `step`, `steps_on_task`, `steps_since_change` | the clock | free |
| `coactivity`, `mean_act`, `mean_sq` | what the two ends of a connection do together; a node's mean and mean-square output | 1 pass (shared with `activity`) |
| `memory(name)` | the number a strategy kept for this item (section 5.5) | free |
| `gain(task, n)` | how far the task's error has fallen over the last n completed steps (20 unless said); infinite while the task is younger than n | 1 pass per task, kept each step |
| `mastered_for(task, n)` | the task has been mastered at each of the last n completed steps | 1 pass per task, kept each step |
| `n_tasks(set)` | how many tasks are in a set such as `slipped_ever` | the passes the set needs |
| `tasks_left` | tasks not yet introduced | free |

Every measure is cached until the network changes, so a rule that asks for the
error three times pays once. The interpreter counts the steps, the passes and
the questions (passes × questions per pass) of every run.

## 4. A strategy, and exactly how it runs

A strategy is plain data (JSON) with these parts:

```json
{"language": "0.2", "name": "grow-when-stuck", "version": "0.1",
 "params": {"rate": 0.5},
 "network": {"layout": "single", "hidden_squash": "tanh"},
 "setup": [ ...rules run once before step 1... ],
 "rules": [ ...rules run in order at every step... ],
 "memory": {...numbers kept per connection or node, 5.5...},
 "kernels": {...named local rules, 5.6...},
 "watch": "current" | "seen"}   (whose error the stall test follows; default "current")
```

A **rule** has exactly two parts, `when` (a condition) and `do` (a list of
actions run in order if the condition holds). A run is exactly this:

1. Create the network with the right numbers of inputs and outputs for the
   tasks and the layout (section 9, question 5), with no connections.
2. Run the `setup` rules once.
3. Repeat until a rule says `stop` or the budget (steps, passes or questions)
   is used up: add one to the step count; measure the error of the current
   task (or, with `"watch": "seen"`, of every task so far) if the strategy uses it and record it in the history; go through the
   `rules` in order, and for each whose condition holds, do its actions. An action `again` ends the pass at once and starts another in the same step (the history gets one more entry, the step count does not move);
   an action `end_step` ends the pass without another.

Four details that a result depends on, stated here because the Python they
came from left them implicit:

- **Within one rule, every action reads what was measured before the rule's
  first action.** Strengthening and then raising biases from one gradient
  measurement are two actions of one rule and use the same slopes. The next
  rule sees the changed network.
- **The history restarts when the shape changes or the current task changes.**
  `stalled(window, drop)` is true when the history since then has at least
  `window` entries and the latest error is above `(1 - drop)` times the entry
  `window` places back. So after a node is added, at least `window` steps pass
  before the next stall can be declared. The history entry of a step is the
  error at the start of that step, before any rule has run.
- **There is one random stream per run, seeded by the seed, and draws happen
  in the order the actions are written and the targets are listed** (nodes by
  position, connections source first). Two runs with the same seed give the
  same trace.
- **A rule that stops the run ends it at once**, in the middle of a step if it
  must. This is how "stop when mastered" is checked right after the learning
  move and before the growth rule, as the first experiment did.

### 4.1 Conditions

| Written | Meaning | Example |
|---|---|---|
| `"always"` | true | `"when": "always"` |
| `{"all": [c, ...]}`, `{"any": [...]}`, `{"not": c}` | and, or, not | `{"not": {"mastered": "current"}}` |
| `{"mastered": T}` | every task in `T` has every question right | `{"mastered": "seen"}` |
| `{"stalled": {"window": 200, "drop": 0.01}}` | see above | |
| `{"every": n}` | the step number is a multiple of n | `{"every": 50}` |
| `{"shape_changed": "this_step"}` | an operation that changes shape or plasticity has already run this step | used to skip a gradient step on the step a node was added |
| `{"<": [a, b]}`, `"<="`, `">"`, `">="`, `"=="`, `"!="` | compare two numbers | `{"<": [{"size": "hidden"}, 6]}` |

### 4.2 Numbers

A number is a plain number, or one of: `{"times": [a, b, ...]}`, `{"plus": [...]}`,
`{"neg": a}`, `{"normal": s}` (a random draw from a bell curve of width `s`;
each use draws a fresh one), `{"error": T}`, `{"score": T}`, `{"size": "hidden"}`,
`"step"`, `{"steps_on_task": null}`, `{"tasks_left": null}`,
`{"slope_norm": T}`, `{"ago": {"of": "error", "steps": 50}}`, and
`{"max": {"of": set, "q": quantity}}`, `{"min": ...}`, `{"count": set}`.
`{"param": "rate"}` reads a number from the strategy's `"params"` (for example
`"params": {"rate": 0.2}`), and `{"div": [a, b]}`, `{"round": a}`, `{"floor": a}`
do arithmetic, so a window can be written in learning time, as `round(50 / rate)`.
A word such as `"slope"` or `"abs_weight"` stands for that quantity of the
node or connection being acted on, and is only allowed where a rule is acting
on a set (5.2).

Example, "1.05 times the gradient size 50 steps ago":
`{"times": [1.05, {"ago": {"of": "slope_norm_allowed", "steps": 50}}]}`. If the
history is shorter than 50 steps the value is "not a number" and every
comparison with it is false.

### 4.3 Tasks

A task reference `T` is `"current"`, `"seen"` (all introduced), `"all"`,
`"old"` (seen, except the current), `"slipped"` (old and not mastered now),
`"newest"`, `"lowest_seen"` (the seen task with the lowest score), or a task
name. Wherever a slope or an error is asked of several tasks it is their sum;
`{"mix": [["current", 1.0], ["old", 0.25]]}` gives a weighted sum, which is how
"practise the new task and mix the old ones back in at a quarter weight" is
written.

## 5. Actions

### 5.1 Sets of nodes and connections

An action acts on a set. Node sets: `"inputs"`, `"hidden"`, `"outputs"`,
`"computing"` (hidden and outputs), `"all"`, `{"outputs_of": T}`, and
`{"union": [a, b]}`. Connection sets: `"existing"`, and
`{"pairs": {"from": nodes, "to": nodes}, "which": "missing"}` (the default is
the ones that do not exist yet; `"existing"` gives the ones that do). Any set
can be narrowed:

| Written | Meaning |
|---|---|
| `{"of": S, "where": [q, op, value]}` | keep the members whose quantity satisfies the test |
| `{"of": S, "top": k, "by": q}` or `"bottom"` | the k members with the highest or lowest quantity (ties keep their order) |
| `{"of": S, "sorted": q}` | all members, lowest quantity first (`"descending": true` reverses) |
| `{"of": S, "random": k}` | k members chosen at random |

Example, "the hidden node the task depends on least":
`{"of": "hidden", "bottom": 1, "by": "dependence"}`. Example, "every
connection into a hidden node that an old task depends on":
`{"pairs": {"from": "all", "to": {"of": "hidden", "where": [{"dependence": "old"}, ">", 0]}}, "which": "existing"}`.
More examples of quantities in a set: the hidden nodes nobody needs,
`{"of": "hidden", "where": [{"breaks": "seen"}, "==", 0]}`; the oldest node,
`{"of": "hidden", "top": 1, "by": "age"}`; three connections at random,
`{"of": "existing", "random": 3}`; how many hidden nodes are idle,
`{"count": {"of": "hidden", "where": ["activity", "<", 0.05]}}`; the largest
slope among the missing connections,
`{"max": {"of": {"pairs": {"from": "all", "to": "outputs"}}, "q": "abs_slope"}}`.
The "every connection into a hidden node that an old task depends on" form is
how a **region** is written (open question 6 in 0.1): a region is a set chosen
by a dependence test.

### 5.2 The actions

| Action | Written | Does |
|---|---|---|
| Add a node | `{"add_node": {"bias": 0.0, "connect_from": nodes, "connect_to": nodes, "strength": number}}` | operation 1, then operation 3 for each listed source and target, each with its own draw of the strength |
| Add a node lined up with the error | `{"add_node": {"aligned": {"restarts": 24, "steps": 80, "rate": 0.5, "out_scale": 0.1, "connect_all": false}}}` | see 5.3 |
| Remove a node | `{"remove_node": {"on": nodes}}` | operation 2 on each |
| Add connections | `{"add_connection": {"on": set, "strength": number}}` | operation 3 on each |
| Remove connections | `{"remove_connection": {"on": set}}` | operation 4 on each |
| Change strengths | `{"change_weight": {"on": set, "by": number}}` | operations 5 and 6; the number is worked out for each member |
| Change biases | `{"change_bias": {"on": nodes, "by": number}}` | operations 7 and 8 |
| Change plasticity | `{"change_plasticity": {"on": set, "by": number}}`, `{"change_bias_plasticity": {"on": nodes, "by": number}}` | operations 9 and 10 |
| Bring in the next task | `{"introduce_next_task": {}}` | the next task becomes current |
| Practise another | `{"set_current": T}` | the named single task becomes current |
| Try it on a copy | `{"attempt": {...}}` | see 5.3 |
| Stop | `{"stop": "mastered"}` | ends the run |

### 5.3 Two actions that are more than one operation

**`attempt`** is "try a change on a copy, and keep the copy only if it works".
It is how removing parts that turned out idle is written. For each member of a
set, in the order given, a copy of the network gets the change, then the
listed rules run on the copy for up to `steps` steps. The first copy that ends
with the current task mastered replaces the network; its operations are added
to the trace, so replay still works. With `"repeat": true` the search starts
again from the new network until nothing works.

```json
{"attempt": {"over": {"of": "hidden", "sorted": "dependence"},
             "try": [{"remove_node": {"on": "item"}}],
             "rules": [ <the gradient rule> ], "steps": 300, "repeat": true}}
```

reads: "least needed node first: remove it on a copy, retrain the copy for up
to 300 steps, keep the copy if the task is mastered; repeat". `"item"` stands
for the member being tried. The same machinery gives the quantity
`{"trial": {...}}`, which reports 1 or 0, the steps used or the final score of
such a copy, without keeping it. The copy gets its own random stream, started
from one draw of the run's. The cost of every trial is added to the run.

**`aligned`** adds one node whose incoming strengths and bias are chosen, as
in the published work on cascading networks, to line up with the error that is
left: `restarts` candidate nodes, each fed by every node that is not an
output, are trained for `steps` steps to move with the remaining error; the
best wins; each of its connections to an output gets strength plus or minus
`out_scale`, signed to reduce that output's remaining error. It is the one
recipe in the language not made from the listed observations, because the
candidate training uses an objective (agreement with the remaining error) that
is not on the list. It is named, written out in the interpreter, and costs
`restarts × steps` passes. A cleaner way to write it needs a way to train on a
copy with an objective other than the error (section 10).

### 5.4 Gradient descent, written out

```json
{"when": "always",
 "do": [{"change_weight": {"on": "existing", "by": {"times": [-0.5, "slope"]}}},
        {"change_bias": {"on": "computing", "by": {"times": [-0.5, "slope"]}}}]}
```

Every existing connection moves by minus one half times its slope, every bias
of a hidden or output node likewise. This is exactly what the network's own
gradient step does, number for number.

### 5.5 Memory: a number kept per connection or per node

A strategy may declare numbers that the interpreter keeps between steps, one for every connection or one for every node (it is the node's bias that is meant):

```json
"memory": {"m": {"on": "connection", "init": 0.0}, "mb": {"on": "node"}}
```

Reading: `{"memory": "m"}`, inside a rule that is talking about one connection (or node). Writing: the action
`{"remember": {"name": "m", "on": SET, "to": EXPRESSION}}`. All the new values for the set are worked out first, from the memory as it stands, then written, so no item sees
another's new value. A connection that is added starts at `init`; a connection or node that is removed takes its memory with it. Memory is bookkeeping, not a network
operation: it is not in the trace, and it costs no work, but it costs space, and the interpreter can say how much (two memories on every connection and every bias is about
twice the size of the network). The expressions gained `abs`, `sqrt`, `pow`, `sign`, `maximum`, `minimum` so that a step rule can be written.

**Worked example: the per-connection step rule built from running averages.** Each connection keeps a running average of its slope (`m`) and of its slope squared (`v`);
its step is the first divided by the square root of the second, each corrected for the number of steps taken so far. Written as data (`strategies/local-per-connection-step-from-running-averages.json`):

```json
{"name": "per-connection-step-from-running-averages",
 "params": {"rate": 0.01, "b1": 0.9, "b2": 0.999, "eps": 1e-8},
 "memory": {"m": {"on": "connection"}, "v": {"on": "connection"}, "mb": {"on": "node"}, "vb": {"on": "node"}},
 "kernels": {"adam_connection": {"item": "connection", "do": [
     {"remember": {"name": "m", "to": {"plus": [{"times": [{"param": "b1"}, {"memory": "m"}]},
                                                {"times": [{"plus": [1, {"neg": {"param": "b1"}}]}, "slope"]}]}}},
     {"remember": {"name": "v", "to": {"plus": [{"times": [{"param": "b2"}, {"memory": "v"}]},
                                                {"times": [{"plus": [1, {"neg": {"param": "b2"}}]}, {"pow": ["slope", 2]}]}]}}},
     {"change_weight": {"by": {"neg": {"times": [{"param": "rate"},
        {"div": [{"div": [{"memory": "m"}, {"plus": [1, {"neg": {"pow": [{"param": "b1"}, "step"]}}]}]},
                 {"plus": [{"sqrt": {"div": [{"memory": "v"}, {"plus": [1, {"neg": {"pow": [{"param": "b2"}, "step"]}}]}]}}, {"param": "eps"}]}]}]}}}}]},
   "adam_node": "... the same with change_bias and the memories mb, vb ..."},
 "rules": [{"when": "always", "do": [{"apply": {"kernel": "adam_connection", "over": "existing"}},
                                     {"apply": {"kernel": "adam_node", "over": "computing"}}]}]}
```

What was checked (record `l017-step-rule-as-data-on-brackets`, `test_local.py`): on a 128-hidden-node bracket network from `tasks`' own starting numbers, the strengths after 50 and after 300 steps differ from `tasks`' hand-written
step rule by at most 1.1e-15; the rule as data masters the 486-question bracket task on all five start seeds of `tasks`' t007 and the protected scorer agrees on all five. Steps to mastery 15,050, 9,400, 5,900, 7,400, 7,650 against `tasks`' 13,550, 9,550, 5,850, 7,300, 7,600: three seeds are within 100 steps, one is 150 off and one 1,500 off. The registered bound (within 100 steps on every seed) failed, so the verdict is refuted on that part; the cause is rounding, which grows over thousands of steps, not a different rule. Work to mastery is 11.5 to 29.2 billion connection uses (3,916 connections, 486 questions, a mastery test every 50 steps, which is paid for). The memory the rule keeps is 8,112 numbers.
The same rule shape gives momentum (`local-momentum.json`).

### 5.6 A local rule, applied everywhere

The person's theme: one small rule, looking at one connection or node and its neighbours, answering with basic operations, applied at every place in the network. In the language:

```json
"kernels": {"NAME": {"item": "connection" | "node", "do": [ACTION, ...]}}
{"apply": {"kernel": "NAME", "over": SET}}
```

An action in a kernel is `remember`, or the operation that fits the item (`change_weight`, `change_plasticity` for a connection; `change_bias`, `change_bias_plasticity` for a node), written **without `on`**:
the place the rule is applied supplies it. Applying a kernel means: for each action in order, work out its number at every item of the set from the network and the memory as they stand, then make all the changes together.
The interpreter checks, before running, that a kernel reads only what a local rule may read:

| A local rule may read | Meaning |
|---|---|
| `slope`, `abs_slope` (also `{"slope": task}`) | the pull on this connection or bias: how much the error rises if it is raised |
| `weight`, `abs_weight`, `plasticity`, `bias`, `age` | what this item holds, and its age in steps |
| `activity`, `mean_act`, `mean_sq` (node) | the node's average absolute, signed and squared output over the current task's questions (one pass) |
| `coactivity` (connection) | the average, over the questions, of the output of its source times the output of its destination (one pass; **no error signal**) |
| `{"at": ["src" or "dst", node expression]}` | a node quantity read at one end of the connection: the activity at each end |
| `{"sum_in": q}`, `{"sum_out": q}`, `{"max_in": q}`, `{"max_out": q}` (node) | a connection quantity added up or maximised over the connections arriving at or leaving the node |
| `{"memory": name}`, `step`, `{"param": name}`, numbers, and the arithmetic | |
| `dependence` | how far a task's score falls without this node (costly: a pass per node) |

It may **not** read the error, the score, the size of the network, counts over sets, trials, or anything about "the best" or "the worst" item. That is what makes it local, and `check` refuses a kernel that does.
**Size:** `gnlang.kernel_size(strategy, name)` counts the parts of a kernel's expressions. It does not change when the network grows (a test builds the same rule on 2 and on 40 hidden nodes).
**Cost:** applying a kernel costs the passes that its observations need (one pass for all slopes, one for all activities), not one per item; the memory costs space. A large network is handled by the same small rule:
the interpreter has a fast path that works out the rule for every item at once, and a test requires that it gives the same strengths as working item by item (to 1e-12 on random starts; the trace records one bulk entry per application so that replay still rebuilds the network exactly).

**Example 1, gradient descent itself.** Every connection moves by minus the rate times its slope, every bias likewise (`local-gradient-descent-as-a-local-rule.json`). It equals the written-out rule of section 5.4 bit for bit, steps and work included (test).

```json
"kernels": {"gd_connection": {"item": "connection", "do": [{"change_weight": {"by": {"times": [{"neg": {"param": "rate"}}, "slope"]}}}]},
            "gd_node":       {"item": "node",       "do": [{"change_bias":   {"by": {"times": [{"neg": {"param": "rate"}}, "slope"]}}}]}}
"rules": [{"when": "always", "do": [{"apply": {"kernel": "gd_connection", "over": "existing"}}, {"apply": {"kernel": "gd_node", "over": "computing"}}]}]
```

**Example 2, a rule that uses no error signal** (Oja's rule, `local-oja-no-error-signal.json`). Each strength moves toward how often its two ends are on together, pulled back in proportion to how strongly its far end is on:

```json
{"change_weight": {"by": {"times": [{"param": "rate"}, {"plus": ["coactivity", {"neg": {"times": ["weight", {"at": ["dst", "mean_sq"]}]}}]}]}}}
```

It reads the output at each end and its own strength. The interpreter reports that this run uses no error (`uses_error` is false), which a test checks. It does not teach a task by itself; it is the shape of rule that `search` can now search over.

**What a local rule cannot yet do:** reach more than one step away (a neighbour's neighbour), add or remove a node or connection by a local test (shape changes still go through the set actions with `where`), or look at a different task for each connection except through `{"slope": task}`.

### 5.7 Cost in work

The interpreter has counted steps, passes and questions. Round three adds **work**: every question put to the network, whether for training or only for testing, costs one use of every connection the network has at that moment, so a pass over a task of `q` questions on a network of `c` connections costs `q x c`.
`result["work"]` is the sum; `result["work_per_answer"]` is `c`, the cost of one answer once trained. A look is a pass: a score, an error, a slope, a dependence, an activity, a `breaks`. Failed attempts and trials on copies count, and so does the candidate training of an aligned node
(`restarts x steps x questions x the number of connections each candidate has`). Looks are cached while the network does not change, so asking twice in one step costs once. What is not charged: the outside scorer.

## 6. The two arms of the first experiment, whole

Gradient descent alone (`strategies/gradient-only.json`):

```json
{"language": "0.2", "name": "gradient-only", "version": "0.1",
 "network": {"layout": "single", "hidden_squash": "tanh"},
 "setup": [{"when": "always", "do": [{"add_connection": {
     "on": {"pairs": {"from": "inputs", "to": "outputs"}}, "strength": {"normal": 0.1}}}]}],
 "rules": [
  {"when": "always",
   "do": [{"change_weight": {"on": "existing", "by": {"times": [-0.5, "slope"]}}},
          {"change_bias": {"on": "computing", "by": {"times": [-0.5, "slope"]}}}]},
  {"when": {"mastered": "current"}, "do": [{"stop": "mastered"}]}]}
```

Grow when stuck (`strategies/grow-when-stuck.json`) is the same with one more
rule at the end:

```json
{"when": {"all": [{"stalled": {"window": 200, "drop": 0.01}},
                  {"not": {"mastered": "current"}},
                  {"<": [{"size": "hidden"}, 6]}]},
 "do": [{"add_node": {"bias": 0.0, "connect_from": "inputs", "connect_to": "outputs",
                      "strength": {"normal": 0.1}}}]}
```

Read in words: every step move all strengths and biases a step downhill; stop
when the task is mastered; if learning has stalled, the task is not mastered
and there are fewer than six hidden nodes, add one hidden node joined to every
input and every output with small random strengths.

## 7. Other strategies, each one written and run

| File in `growing_networks/work/language/strategies/` | What it says |
|---|---|
| `grow-gate-big-start.json` | Add a node only if the gradient is not still growing, and start it with large strengths (the rule that reaches the smallest network on "same" and "different"). |
| `grow-aligned-node.json` | The same gate, with the new node lined up with the remaining error. |
| `grow-then-prune.json` | Grow freely, and when the task is mastered, try removing each hidden node and then each connection (weakest first) on a copy, retrain the copy, keep it if the task is mastered again. On "same" it ends at 1 hidden node and 5 connections, the proven smallest. |
| `two-tasks-revisit.json` | Two tasks, one output each; when the current is mastered bring in the next; while practising, mix the old tasks back in at a quarter weight; grow when stalled. |
| `sequence-reuse-protect-prune.json` | Several tasks in a row: stalled growth, skipping the gradient move on the step a node is added, halving plasticity when a task is mastered, removing a node no task needs, wiring the next task's output to the inputs when it arrives. |

`check_growth_rules.py` and `check_ab.py` in that folder run `growth`'s rules in
both forms and compare the final networks.

## 8. Strategies drawn at random, and how many there are

`growing_networks/work/language/grammar.py`:

```python
s = grammar.draw(seed=123, max_rules=3, frame="single")   # one valid strategy
grammar.from_genome(s["genome"])                          # rebuild it
grammar.describe(s)                                       # the same in plain words
grammar.table(6, "single")                                # counts by size
```

A drawn strategy has a fixed frame (every input joined to every output at the
start; stop when mastered; for a sequence, bring in the next task when the
current is mastered), a header (the step size of gradient descent: 5 choices;
the size of the starting strengths: 3; for a sequence, the weight of old tasks:
3), and 0 to `max_rules` optional rules, each from a different family:

| Family | In words | Variants |
|---|---|---|
| grow node | when stalled (and, if gated, the gradient is not still growing) and the task is not mastered, add a node joined to all inputs and outputs, up to a limit | 288 |
| grow aligned node | the same, with the new node's strengths chosen to line up with the remaining error | 96 |
| grow connection | when stalled and not mastered, add the missing connection with the largest slope | 24 |
| prune node | once the last task is mastered, remove the hidden node that all the tasks seen depend on least, if silencing it costs no more than a threshold | 2 |
| prune by trial | once the last task is mastered, try removing each hidden node (or each connection, weakest first) on a copy, retrain the copy, keep it if the task is mastered again | 4 |
| prune connection | every so many steps, remove the weakest connection if it is below a threshold | 6 |
| freeze after mastery | when mastered, make every connection harder to change | 2 |
| thaw when stalled | when stalled, make every connection fully changeable again | 2 |
| freeze what old tasks use (sequences only) | when a new task arrives, zero or halve the plasticity of connections into hidden nodes an old task depends on | 2 |
| protect then align (sequences only) | when a new task arrives and an old one exists, zero or halve the plasticity of connections into hidden nodes an old task depends on, and at once add one node lined up with the remaining error, feeding the new task's output | 2 |
| revisit slipped (sequences only) | when an old task slipped, practise the lowest one | 1 |

Number of distinct strategies, one task: 15 with no optional rule, 6,360 with
one, 652,320 with two, 19.4 million with three, 214 million with four. For a
sequence of tasks: 45, 19,305, 2.05 million, 68 million (grammar 0.4; 0.3 had one family fewer and is kept as `grammar_v03.py`, so the draws of the earlier surveys can be rebuilt). Rule order is fixed
(the order of the table, then the stop rule last), repeated families are
excluded, and some different strategies behave the same (for example two growth
rules whose limits are never reached), so the counts are upper bounds on
different behaviours. All draws are plain dictionaries and are stored whole in
the experiment record. The first version of the grammar (0.1, kept as
`grammar_v01.py` because the first survey used it) had seven families and
829,755 strategies with up to three rules; in it the removal and freezing rules
never fired in single-task runs, because the stop rule ran before them. 0.2
runs the stop rule last.

### The smallest grammar that still contains the rules worth finding

Two surveys of random strategies on the task "same" (which needs exactly
one hidden node and five connections, the proven smallest network), each run on
3 seeds:

- **First grammar, 1,200 strategies, 1,000 steps** (`l001-which-families-matter`,
  verdict supported). A random strategy masters "same" on 81% of runs if it has
  the grow-a-node family and on 0 of 2,718 runs without it. Among those that have
  it, more extra rules means worse: 94% with one rule, 85% with two, 74% with
  three. Bigger gradient steps help (70% at 0.1, 92% at 2.0).
- **Second grammar, 1,500 strategies, 1,000 steps and 20,000 passes**
  (`l003-what-reaches-the-smallest-network`, verdict supported). Of the 472
  strategies that can grow, 78% end on the smallest network. Removal by trial on a
  copy raises that from 75% to 88% (103 strategies with it, 369 without) and
  raises mastery from 87% to 93%. Every other family changes it by no more than
  noise for this task, except one that hurts: "remove the weakest connection
  every so many steps" drops mastery from 97% to 56% and the smallest-network rate
  from 94% to 21%, because it cuts connections the network still needs. The
  cheapest strategies to reach the smallest network on all three seeds are a
  single grow-node rule with a large gradient step, about 120 passes.

So for one task the smallest grammar that holds the rules worth finding is: the
frame, a header, **one growth rule (plain or aligned)** and **optionally removal
by trial**. That is 15 headers × 384 growth variants × 5 (no removal, or one of 4
removal variants) = 28,800 strategies, which contain the best strategies of the
survey and everything `growth` found for one task. The other families are not
needed for one task, and "weakest connection" removal should be dropped or
rewritten to test before cutting. For several tasks in a row the answer is in
the sequence surveys below.

Three surveys on sequences of tasks (one output node per task, up to three
optional rules, three seeds per strategy):

- **same, then and, then or** (`l004`, then `l005` after a flaw was fixed). In the
  first run, removal rules judged a node by the current task only and cut a node
  the first task needed, so strategies with them mastered the sequence on 14% of
  runs against 85%; the grammar (now 0.3) judges by every task seen so far. The
  first run's verdict (freezing helps, 87% against 74%) was mostly that flaw
  spread through the baseline: on the same draws with the flaw fixed, strategies
  that can grow keep all three tasks on 96% of runs with no protection, and 100%
  with freezing (18 strategies) or with removal by trial (19). These two-input
  tasks barely disturb each other, so nothing needs protecting.
- **same_ab, then same_bc, then parity of three** (`l006`, verdict refuted). On
  `growth`'s three-input tasks, only 7% of random runs master all three. What
  separates them is how a new node starts: 34% with the aligned-node family
  against 2% without, 20% with a plain node against 5% without. The freezing
  family as drawn did not help (26% against 31%, 9 against 51 strategies), and
  neither did "revisit slipped". `growth`'s hand-written rule is narrower than the
  family: freeze only nodes with a positive dependence for an old task, and add
  an aligned node at once. The grammar has not yet been given that exact rule as
  one family.

For sequences the smallest grammar so far is therefore: the frame, a header, an
aligned-node growth family, and removal judged against all tasks. The
protection families are kept in the grammar because `growth` showed they matter
on three inputs, but no random survey has yet confirmed it.

## 9. The open questions of 0.1, settled

1. **Text or data.** Data. JSON is written by every agent and generated by the
   program; a second form would have to be kept equal to it, and nothing so far
   needed one. A plain-words rendering for drawn strategies exists
   (`grammar.describe`). Revisit if a person needs to write strategies by hand.
2. **A grammar that search can generate from.** Section 8. Ten families (grammar
   0.3) cover the growth, removal, freezing and revisiting rules written by hand
   in this round, except the careful "freeze only nodes an old task depends on,
   then add an aligned node at once" as one family, and the stall detector that
   measures its windows in learning time (writable, not drawn).
3. **What a step costs.** One step is one pass of the loop in section 4. A look
   costs passes (section 3); every run reports its steps, its passes, and its
   questions (passes times the questions in the task). Budgets may be set on
   any of the three. The recommended unit for comparing two strategies is
   **questions**, because it counts every look a rule takes, not only the
   learning moves. Counting only gradient steps times questions (what the
   growth experiments report as "examples") undercounts rules that look a lot:
   removal by trial costs 4,000 to 5,000 passes where plain learning costs about
   800. For the first experiment: 2 passes per step (one for the slopes, one
   for the mastery check).
4. **Schedules.** A schedule is rules like any other. "Bring in the next task
   when the current is mastered" is
   `{"when": {"mastered": "current"}, "do": [{"introduce_next_task": {}}]}`.
   "Practise the old task again when its score slips" is
   `{"when": {"all": [{"<": [{"score": "lowest_seen"}, 1.0]}, {"mastered": "current"}]}, "do": [{"set_current": "lowest_seen"}]}`.
   "Mix old tasks into every step" is the weighted mix in 4.3. A task that the
   strategy has not seen cannot be looked at: references name only introduced
   tasks, and `introduce_next_task` is the only way to bring one in.
5. **Several tasks on one network.** Both are writable and both run:
   `"layout": "per_task_outputs"` (one output node per task) or
   `"layout": "task_signal"` (one shared output, one extra input per task that is
   +1 for the task being asked). A third, `"single"`, is for one task. Measured
   (experiment `l002-one-output-per-task-or-a-signal`, verdict supported): with
   the same strategy on 6 task pairs and 10 seeds, one output per task masters
   both tasks on 60 of 60 runs, with 0.87 hidden nodes on average, and the signal
   layout on 45 of 60, with 1.33. Outputs not owned by the task being practised
   are given the network's own answer as target, so they add nothing to the
   error. How a task is shown to the network (one input per variable, or two
   per variable as "true line, false line") is the representation, chosen when
   the run starts; the interpreter takes the network's width from it.
6. **Regions.** A set chosen by a dependence test (5.1).
7. **Composition.** A strategy can contain other rules inside `attempt` and
   `trial`, written out in full. It cannot call another strategy by name. No
   strategy so far needed to; copying the rules is enough, and a call would add
   a second way to say the same thing.
8. **Replay.** Done. `replay(result)` in the interpreter; the tests
   `test_replay_gives_identical_network` (every strategy file) and
   `test_generated_strategies_are_valid_run_and_replay` (random ones) check it,
   and a third test changes one operation of a trace by a billionth and checks
   that the replay then differs.
9. **Merging the two experiment registries.** Not touched. The protocol in
   `swarm/protocol.py` is used as it is. 0.2 adds one habit: a record names the
   strategy files it used, with `gnlang.fingerprint(strategy)`, a short code of
   the strategy's exact content.

### Things this round showed about the Python the language replaced

When `growth`'s learning-a-second-skill rules were written as strategies, the
"plain" arm differed from the Python in 8 of 12 runs, and the difference had
one cause: the Python built the target for the new node before the learning
move and read the network after it, so for the outputs of tasks not being
practised the remaining error was not zero, and the new node was wired to
those outputs. The strategy takes the error after the move. Giving the Python
the same fix makes the two identical, bit for bit, on 10 of 10 seeds. This
explains part of the damage that "plain" training did to the first skill.

## 10. A hypothesis

A hypothesis is an experiment record (`swarm/protocol.py`) whose prediction a
program can check. The reproduction is itself one:

```json
{"id": "l000-interpreter-reproduces-g000",
 "arms": {"interpreted": "both arms as strategies run by gnlang.py"},
 "tasks": ["and", "or", "same", "different", "and_then_or", "or_then_and"],
 "seeds": [0,1,2,3,4,5,6,7,8,9], "budget": {"steps": 5000},
 "prediction": {"all": [{"measure": "mismatches:same", "arm": "interpreted",
                         "is": "<=", "value": 0, "stat": "max"}, "..."]}}
```

Each run's record should also name the strategy files it used (name, version
and `gnlang.fingerprint`), so that "the strategy" in a result is a file that can
be run again and checked to be the same.

## 11. What the language cannot say yet

*Revised in 0.4. Items that became sayable are listed first.*

**Now sayable (0.4):** state inside a strategy, per connection or per node (momentum, per-connection step sizes, counters; section 5.5); one small rule applied at every place, checked to be local, with a size that does not
grow with the network (5.6); work as the unit of cost, tests included (5.7); the schedules of round two, with their looks and their memory of "once mastered" (13.7, 13.8).

**Still not sayable:**

1. **Memory inside the network.** No connection loops, no state that persists between questions. Needs a new operation. (The memory of 5.5 belongs to the strategy, not to the network's answers.)
2. **A local rule that reaches further than one step**, or that adds or removes a node or connection by a local test. A local rule can change strengths, biases and plasticities; shape changes are still made by set actions with `where`/`top`/`bottom`, which look across a set.
   This is the main gap for the theme "one rule applied everywhere": growth and removal, the part of the rules that matters most to scale, are not yet local. A first form would be a kernel action `{"split": ...}` / `{"drop": ...}` guarded by a local condition.
3. **Choosing which questions to show.** Every step shows the whole task. A strategy cannot pick a subset, a batch, or an order. Fine for tasks of a handful of questions, wrong for tasks that cannot be listed in full (and the work unit would then charge only for the questions shown).
4. **Training on a copy with another objective.** `aligned` is built in because there is no way to say "train these new connections to agree with the remaining error" from the listed observations. (A kernel on a copy would do it; `attempt` already makes copies but does not accept a different objective.)
5. **Changing the activation function of one node**, or the representation during a run (a learned code).
6. **Writing the tasks.** A strategy orders the tasks it is given; it cannot produce a new one.
7. **Different budgets for different tasks, or for a practice phase.** One budget per run (steps, passes, questions, and now work could be added to it; the interpreter counts work but a budget in work is not yet a stop rule).
8. **Calling one strategy from another by name** (a choice, section 9 question 7). A kernel is the first named, reusable piece; whole strategies are not.
9. **Anything about the Connect Four stream.** The language covers networks of nodes and connections whose changes are the ten operations. A large trained policy is outside it; whether a rule found here survives there is stream A's test. The fast path
   for kernels is a step toward networks of thousands of connections, but the interpreter's network is still the core's node-by-node one (a 128-hidden-node run takes about 0.04 seconds a step).
10. **A learned number on an input line** (section 14): a task description that the error signal moves has no operation here.
11. **A cheap test for "can this many nodes hold all these skills"** is not a language gap but is blocked on one: it needs an objective on a copy (item 4).
12. **Memory costs are not charged.** The numbers a strategy keeps are reported, not counted in work; a rule with a memory per connection doubles or triples the space of the network.

## 12. How this was checked, and what was assumed

Checked by running: the exact reproduction in section "What changed" (6 tasks
× 10 seeds × 2 arms × 4 comparisons, all equal); `growth`'s gate, large start,
aligned node, grow-then-remove and (apart from the flaw above) second-skill
rules, in the numbers given in the handoff; replay on every example and on
random strategies; the tests in `growing_networks/work/language/test_language.py`.

Assumed: that the two activation functions, the learning step size and the
number of steps are settings of the run that the experiment record states; that
the order of draws from the random stream is as written in section 4 (the
reproduction would fail if it were not, because the first experiment's draws
come in that order); that "mastered" means what the protected scorer says.


**Checked in 0.4:** `test_work.py` (the work harness reproduces round two's harness exactly when looks are free); `test_local.py` (10 tests: gradient descent written as a kernel equals the written-out rule bit for bit; the fast path equals item-by-item application on the step rule, momentum and Oja's rule; the step rule as data equals `tasks`' hand-written one to 1.1e-15 after 300 steps on a 128-hidden-node bracket network;
locality is enforced; kernel size does not grow with the network; memory goes with its connection; bulk trace entries replay); `test_language.py` and `test_sched.py` still pass on the changed interpreter; l016, l017, l018, l019 (sections 5.5, 13.8, 13.9).
**Assumed in 0.4:** that a look costs `questions x connections` however it is made (a look at a different task asks different questions; here all six tasks share the same eight inputs, so one joint look at all the tasks so far would cost a K-th of the figure used for K tasks looked at: the work of looking is, if anything, overstated, and a cheaper schedule that looks at all tasks together is not measured here); that freezing a hidden node's incoming strengths and bias is
what "protect" means (the other half of protection, a node's output to old outputs, is never changed by new-task training here because each task has its own output); that the numbers kept in a memory are free in work.

## 13. Schedules: what to practise next

**The short answer.** From four tasks on, a schedule must go back to old tasks, and the cheapest way is to practise again only the tasks
that are in trouble: any task that has slipped or is not yet mastered. That kept 0.96 of six tasks mastered for about 4,000 examples.
Practising every task at every step kept 0.97 for about 22,000. Mastering each task once and never returning kept 0.60. Once old tasks are
revisited this way, the order of the tasks hardly matters, and a new task can be brought in as early as every 5 steps at a cost of about
0.04 of the tasks. Every number below is for one fixed network rule on one family of small tasks; section 13.6 says what that limits.

### 13.1 What a schedule can look at

For each task that has been introduced: its score (share of its questions answered right), whether it is mastered now, its error, whether it was
ever mastered, whether it has slipped (ever mastered, not now), its age (steps since it came in), how long since it was practised, its gain (how
much its error fell over the last 20 steps), and whether it has been mastered on each of the last 20 steps (stable). For the run: the step, how
many tasks are in, how many are left, and the number of hidden nodes. Looking costs nothing in the measurements below (an assumption; section 13.6).

### 13.2 What a schedule decides

1. **Practice weights.** At each step, how much each introduced task pulls on the shared strengths. Zero means not practised and not paid for.
   A task practised for a step costs its number of questions.
2. **When the next task comes in.** On mastery of the newest, on every task being mastered, on every task being stable, after a fixed time, or
   (in every rule) when the newest has been there too long (here 400 steps).
3. **What to do with a task that is not mastered when the next one arrives.** Keep practising it, or drop it. This turned out to matter most
   (section 13.5).
4. Not tested: when to stop revisiting.

### 13.3 The simple schedules

| Name | Practise | Next task comes in | Writable in the language today? |
|---|---|---|---|
| master once | the newest only | newest mastered | yes |
| mix | the newest, old tasks at weight r | newest mastered | yes (`mix`) |
| round robin | every introduced task | all mastered | yes |
| fixed mix | the newest; all old tasks on every p-th step | newest mastered | yes (`every`) |
| unfinished first | every task that is not mastered now | newest mastered | nearly (`slipped` also keeps never-mastered old tasks) |
| slipped first | the lowest-scoring slipped old task, else the newest | newest mastered and none slipped | no: needs "was once mastered" |
| fastest | the unmastered task whose error fell most lately | newest mastered | no: needs `gain` |
| stable intro | the newest and every slipped task | all mastered for 20 steps | no: needs "mastered for N steps" |

`sched_space.py` writes every schedule as a small dictionary with a practice rule (10 kinds) and an introduction rule (5 kinds), 84 combinations in all,
and the eight above as named ones. A test checks that the named ones written this way reproduce the hand-coded runs exactly.

### 13.4 How they were measured

`sched_harness.py`. One network rule for every arm: signed values, tanh nodes, one output per task; a task's output starts joined to every input and every
hidden node (strengths of size 0.3); a step is one gradient step of size 0.5 on the weighted errors; when the total error of the introduced tasks has not
fallen by 1% over 50 steps and some task is not mastered, a hidden node is added (up to 6), joined to every input and to the output of the introduced task with
the largest error. Tasks: 40 functions of three inputs (`sched_tasks.py`): one input, a pair of inputs, or all three. Seven of them need a hidden node
alone (xor and same on each pair, parity of three). Half of each sequence is drawn from those seven, the rest from the 33 easy ones, in random order. Every schedule
runs on the same sequences and network seeds (paired). The gradient arithmetic is the protected core network's own.

### 13.5 What was found

(Recorded experiments: `l007-simple-schedules`, `l008-order-of-tasks`, `l009-introduction-speed`.)

**Going back matters from four tasks on.** Mean share of tasks mastered at the end, 40 sequences per length (examples in thousands in brackets):

| Tasks | master once | mix 0.25 | round robin | fixed mix p=2 | fastest | slipped first | stable intro |
|---|---|---|---|---|---|---|---|
| 2 | 0.95 (1.5) | 0.96 (3.0) | 0.96 (2.5) | 0.96 (2.2) | 0.96 (1.4) | 0.96 (1.4) | 0.96 (1.5) |
| 3 | 0.97 (1.5) | 0.98 (4.1) | 0.98 (3.4) | 0.98 (2.6) | 0.98 (1.2) | 0.98 (1.4) | 0.98 (1.8) |
| 4 | 0.66 (5.8) | 0.90 (15.5) | 0.96 (10.3) | 0.96 (7.2) | 0.93 (2.8) | 0.96 (3.0) | 0.96 (3.4) |
| 6 | 0.60 (6.5) | 0.86 (27.6) | 0.97 (21.9) | 0.93 (13.5) | 0.86 (4.3) | 0.96 (4.0) | 0.97 (5.9) |

At six tasks, practising the slipped task first beats master-once by +0.36 of the tasks (95% interval 0.31 to 0.41; better on 38 of 40 sequences, worse on none).
Slipped first against stable intro: 0.013 fewer tasks, 1,900 fewer examples. Practising the fastest-improving task is worse (0.86): a task that has stopped improving
is never chosen again, including one that is not mastered.

**Order matters only when old tasks are not practised again.** Same task sets in four orders, 40 sets per length. Four tasks, master once: easy first 0.81, hard first 0.64
(paired difference +0.16, 95% interval +0.09 to +0.23). With slipped first the gap is +0.06 at four tasks and +0.02 at six (interval -0.01 to +0.05). Neighbours close
in their answers against far apart: no effect anywhere (master once, four tasks: +0.006, interval -0.07 to +0.08; every other cell within 0.03).

**How early a new task can come in depends on whether unmastered tasks stay in the practice.** Six tasks, a new task every T steps whatever has been mastered:

| Practise | T = 5 | 25 | 100 | 200 | wait for mastery |
|---|---|---|---|---|---|
| every unmastered task | 0.917 (6.8k) | 0.925 (7.8k) | 0.942 (6.1k) | 0.963 (5.0k) | 0.954 (5.3k) |
| only slipped tasks | 0.49 (5.0k) | 0.50 (5.8k) | 0.87 (7.4k) | 0.95 (9.6k) | 0.971 (3.9k) |
| fixed mix every 2nd step | 0.82 (16.6k) | 0.83 (17.9k) | 0.95 (16.6k) | 0.98 (19.9k) | 0.946 (13.1k) |

Rushing costs tasks and nodes (4.6 hidden nodes against 3.5), not examples, as long as unmastered tasks stay in. A rule that only revisits tasks that were once mastered
drops a task it never mastered for good, and that is where early arrival becomes expensive.

**Searching the space (`l013-schedule-space-search`).** All 84 schedules of `sched_space.py` were run on 16 sequences of six tasks; 20 keep at least 0.95 of the tasks mastered.
The three cheapest of those (picked by a rule fixed beforehand) were run again on 40 new sequences next to slipped first and stable intro. The cheapest is slipped first itself
(0.958 mastered, 3,983 examples; the other two picks, 3,978 and 5,081 examples, are the same idea: practise only tasks that slipped or are not mastered). Stable intro keeps a little
more (0.979) for 5,264. Nothing was cheaper than slipped first at the same mastery, so the cheap end of the space is a plateau at about 4,000 examples per six tasks. The recorded
verdict is "refuted" for the prediction that something beats it by 10% on examples. The ranking held under three other settings of the network rule (a slower step, smaller starting strengths, smaller new-node strengths; `l015-schedule-result-under-other-network-rules`, 20 new sequences each): master once 0.51 to 0.62, slipped first 0.95 to 0.99, stable intro 0.95 to 0.99. That is still one family of network rule: none of the variants protects old nodes, and `growth`'s finding that plain training forgets little once an ordering slip was fixed suggests a protecting rule could shrink the gap. Not tested.

### 13.6 What this does not show

*(Updated in 0.4. Sections 13.1 to 13.5 are round two's results as they were reported, with looking counted as free; 13.9 redoes the comparison with looking paid for.)*
One network rule family (added nodes, no protection of old nodes, no removal; 13.9 adds two protecting variants). One family of tasks with exact answers, six at most, 8 questions each. "Mastered" means every answer has
the right sign. 40 sequences per cell, one network seed each. The harness of round two is a separate implementation; 13.8 checks it against the interpreter.

### 13.7 What the language needs to write these

Round two's list was `gain`, `idle`, `mastered_for` and a stall test over `seen`. Round three added what writing the eight schedules turned out to need:

| Added | What it is |
|---|---|
| `gain(task)` | error fall over the last 20 completed steps (infinite for a younger task) |
| `mastered_for(task, n)` | mastered at each of the last n completed steps |
| "was once mastered" | the interpreter notes every task it has seen mastered at a look; the task set `slipped_ever` is the older tasks seen mastered and not mastered now |
| `"watch": "seen"` | the stall test follows the total error of all tasks so far instead of the current task's |
| task sets `unmastered`, `slipped_ever`, `lowest_slipped`, `fastest`, `highest_error`, and `n_tasks(set)` | what a schedule practises, brought in, or grows toward |
| `again` | end this pass and run the rules again at once in the same step (a task has just come in, or a node was just added: look again before taking the step) |
| `end_step` | the rules below this one do not run in this pass (an "else"; without it a rule that changes the network lets the next rule see the new network) |

`idle` was not needed by any of the eight. All are in `gnlang.py`; the eight schedules are `strategies/sched-*.json`, produced by `make_schedule_strategies.py`.

### 13.8 The schedules inside the interpreter, checked against the harness

A schedule is now a strategy: its network rule (one output per task wired to every input and hidden node at arrival; a gradient step on the weighted errors of the tasks practised; add a node when the total error has not
fallen 1% over 50 steps) and its practice and introduction rules are all rules in one file, and what it looks at is paid for in work like anything else.
Check: 40 fresh sequences of six tasks per schedule, interpreter against round two's harness, same seeds, agreeing when tasks mastered, hidden nodes and connections are all equal.

| Schedule | Agreement, first run (`l018`) | After the `end_step` fix (`l019`) |
|---|---|---|
| seq_pure | 1.000 | 1.000 |
| seq_mix_0.25 | 0.975 | 1.000 |
| round_robin | 0.950 | 0.975 |
| fixed_mix_P2 | 0.925 | 0.975 |
| fastest | 1.000 | 0.975 |
| slipped_first | **0.575** | **1.000** |
| stable_intro | 1.000 | 1.000 |
| unfinished_first | 0.975 | 1.000 |

The first run found a real difference, and it was in the language, not in the harness: two rules that practise (one for slipped tasks, one for the newest) were both allowed to run in the same step, because the first one changed
the network and the second then read the changed network and found nothing slipped. `end_step` is the repair. The rerun (`l019`, 40 other sequences, verdict supported) agrees on at least 39 of 40 sequences for every schedule. The remaining disagreements (one sequence each for round_robin, fixed_mix_P2 and fastest) are of the size expected from adding the slopes of the tasks one by one (the harness takes one joint gradient): a stall or a mastery decision at the edge flips.
The interpreter charges for every look the rules as written make (the error of every task, and whether each is mastered, at every step): 2 to 3 million connection uses per run of six tasks, against 0.4 to 0.9 million for the harness looking at every task every step. The two are counting different looks, so section 13.9 uses the harness with the look rate as a setting, and the interpreter's figure shows what the schedules cost when nothing is economised.

### 13.9 When looking costs work: is "go back only to a slipped task" still the cheapest good schedule?

Registered as `l016-schedules-with-work` (verdict supported, four of four parts). Harness `work_harness.py`: same network rule, a task not practised in the last step is looked at again once `L` steps have passed since its last look, each
practice or look costs 8 questions times the connections the network has then, the stall test and every schedule see only what has been looked at. A look rate of "free" is the old accounting (a test checks that it reproduces round two exactly).
Representation: signed, one output per task. Six tasks (three-input functions), 40 paired sequences, one network seed each. Work is in connection uses; "work per answer" is the connection count.

| Schedule | Looks every | Protection | Tasks mastered | Work | Hidden nodes | Connections (= work per answer) |
|---|---|---|---|---|---|---|
| never go back (`seq_pure`) | never | none | 0.617 | 193k | 2.6 | 35.8 |
| practise everything every step (`round_robin`) | never | none | 0.950 | 896k | 3.6 | 42.4 |
| slipped first | free (old accounting) | none | 0.950 | 117k | 4.0 | 43.2 |
| slipped first | 1 step | none | 0.971 | 371k | 3.7 | 42.0 |
| **slipped first** | **5 steps** | none | **0.950** | **178k** | 4.1 | 43.6 |
| slipped first | 25 steps | none | 0.942 | 171k | 5.2 | 46.1 |
| stable_intro | 1 step | none | 0.971 | 746k | 3.6 | 43.7 |
| stable_intro | 5 steps | none | 0.963 | 355k | 4.1 | 46.6 |
| unfinished_first | 5 steps | none | 0.912 | 308k | 4.6 | 43.8 |
| never go back | never | freeze every hidden node at each arrival | 0.896 | 147k | 4.2 | 46.0 |
| slipped first | 5 steps | freeze every hidden node at each arrival | 0.912 | 264k | 4.2 | 45.7 |
| never go back | never | freeze nodes whose silencing breaks a task (paid) | 0.900 | 149k | 4.1 | 44.8 |
| slipped first | 5 steps | freeze nodes whose silencing breaks a task (paid) | 0.929 | 243k | 4.1 | 44.6 |

Paired differences (95% interval from 2,000 resamples of the 40 sequences; the full list is `growing_networks/work/language/l016_paired.txt`):

- Without protection, slipped first looking every 5 steps against practising everything: mastery equal (0.000, -0.029 to +0.033), work 718k lower (-406k to -1,061k).
- Looking every step against every 5 steps: mastery +0.021 (+0.004 to +0.046) for 193k more work (+105k to +297k). Looking every 25 steps against every 5: mastery -0.008 at six tasks (not separable), but -0.050 at four tasks (+0.013 to +0.100 in favour of 5).
- Free looking understated the cost: the same rule costs 1.5 times its free figure when it looks every 5 steps and 3.2 times when it looks every step.
- **With old skills protected, looking is wasted.** Freezing every hidden node at each arrival lifts "never go back" from 0.617 to 0.896 (+0.279, +0.225 to +0.333) at 147k work; slipped first with looks every 5 steps is then 0.912 at 264k (paired gap in mastery +0.017, -0.021 to +0.050; 117k more work, +72k to +163k). With protection nothing slips, so the looks find nothing.
- **Protection costs mastery of the best schedule.** Slipped first falls from 0.950 to 0.912 (-0.037, -0.079 to 0.000) with freezing, to 0.929 with the paid, dependence-based freezing: frozen nodes cannot be shared and the six-node limit bites. The best mastery in the table (0.971) is unprotected and looks every step.

**The answer.** Ranked as the round-three rules require (tasks mastered first, then work, then size): among the unprotected rules, slipped first that looks every 5 steps is still the cheapest rule that reaches 0.95 (178k against 896k for practising everything; the practise-everything network is half a node smaller, 3.6 against 4.1 hidden nodes). It is still 5 times cheaper than practising everything (178k against 896k), but round two's assumption that finding the slipped tasks costs nothing understated its work by a factor of 1.5. One look every 5 steps is the best of 1, 5 and 25 here: every step buys +0.02 for 2.1 times the work, every 25 steps starts to lose tasks. If old skills are protected (freezing), the schedule changes: never go back is as good (within 0.02) and
costs 55% of the work, and no look is needed. So the better answer to "how should a schedule look?" is: look rarely (every few steps) or protect and do not look at all; looking every step is the one thing not to do.

What was not shown: protection by freezing was taken from `growth`'s rule as a simple stand-in (freeze all, or freeze by silencing); the rethink rule that shares nodes was not combined with a schedule; the tasks are functions of three inputs with a cap of six hidden nodes; one network seed per sequence.

## 14. A description of a task, learned

**The short answer.** Giving each task a short list of learned numbers, fed to one shared network as extra inputs, does put similar tasks near each other. It does not give a way
into a task the network has not seen: the numbers for a new task cannot be found from a few of its answers, not even from all of them, and more training tasks or training for findability did not
change that. (`descr.py`, `descr_meta.py`; records `l010`, `l011`, `l012`, `l014`.)

What was built: three question inputs and `d` description numbers feed 16 tanh nodes and one shared output. The description numbers are parameters moved by the same gradient step as every strength
(the gradient was checked against finite differences). Per seed, 32 of the 40 tasks are trained on and 8 are held out; 10 seeds.

- **Closeness, yes.** The correlation (Spearman) between how far apart two descriptions are and on how many of the 8 answers the tasks differ is +0.33 (4 numbers; 2 and 8 numbers: 0.29 and 0.33), where shuffled
  labels give 0.00 (95th percentile 0.07). A task's nearest neighbour in description space differs from it on 2.18 of 8 answers; a random partner on 4.10; the best possible is 1.86. It is not only a count of True
  answers: among pairs with the same count the correlation is +0.32 (`check_description_confound.py`, not registered). A task and its exact opposite (xor, same) are not close: 0.03 when opposites count as equal.
- **Training tasks mastered**: 4 numbers 0.90, 8 numbers 0.98, bare one-hot label 0.97. Round one (`l002`) found the bare label worse than one output per task; here, with 16 hidden nodes, it is not worse than learned numbers.
  It simply carries no geometry.
- **A new task, no.** With the network frozen, the description found from 4 of 8 answered questions gives 0.66 right on all 8, against 0.72 for the same fit on a random untrained network and 0.80 for a fresh network taught the same 4. From all 8 questions,
  26 of 80 held-out tasks reach 8 of 8 (a fresh network: 73 of 80). The best of the 32 existing descriptions reaches 0.77. More training tasks do not help: 0.88, 0.79, 0.77, 0.69, 0.77 with 8, 16, 24, 32, 36 training tasks (`l012`).
  Training the network so that descriptions are findable from 4 questions fixes the training tasks (0.80) and not new ones (0.69 from 4 questions, 0.85 from 8; `l014`).
- **Cost.** Even if it had worked, the shared network costs 3,000 steps over 256 questions (768,000 questions) before the first new task, against about 8 questions times a few hundred steps for a fresh network.

What it means for the language: a learned description is a number on an input line that the error signal moves. The language has no operation for that (section 11, item 11b); the experiments run in separate code.
