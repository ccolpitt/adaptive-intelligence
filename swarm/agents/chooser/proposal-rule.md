# The task chooser written as a rule (terms of wiki/Formal definitions.md sections 3 and 6)

**Where it sits.** It is the schedule pi of a strategy (section 6): the list of rules whose action is "train on task T".

**What it observes (section 3 only).** For every available task T: learned(T) (acc_T = 1) and the training loss L_T
measured on the forward pass of each visit to T (free: the pass the training step does anyway). Every 25 steps it
also reads acc_T and L_T for all tasks (a check; cost n_T forward passes per task, charged). It reads nothing else.

**Rule state it keeps (counts toward M).** Per task: the last 8 visit losses (8 numbers) and a visit count. Globally:
the step counter. That is 8 numbers per task, a few hundred numbers in all, and no node or connection is touched.

**What it changes.** Nothing in the network. Its only action is "train on task T": T = the unlearned task with the
largest progress p(T) = mean(older 4 visit losses) - mean(newer 4 visit losses); a task with fewer than 8 visits has
p = infinity (it is tried first); with probability 0.1 T is a random unlearned task instead (so progress keeps being
measured); if no task has p > 0, T is a random unlearned task. A learned task is not trained until a check finds it
wrong again.

**The stall rule (separate rule, same section).** Condition: for the task T just trained, its count of wrong
questions has set no new low in its last 200 visits and T is not learned. Action: operation 1 (add a node) with zero
outgoing weights to every answer neuron and random incoming weights. Where: the shared hidden layer. After the
action every task's counter restarts.

**Measured (ch001, ch004).** See handoff.md. In short: this rule beats fixed order and random order; it does not
beat "random among unlearned tasks", which uses the first sentence of the rule (skip learned tasks) and nothing else.
