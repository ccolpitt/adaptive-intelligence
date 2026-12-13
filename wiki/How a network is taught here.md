# 20261213 How a network is taught here

*The moving parts of the "growing networks" experiments, in the order you
need them: the network, how it knows which task is asked, how its weights
are changed, how it grows, how old tasks are protected, what is practised
and when. Read it before the findings if you want to know what the words in
them refer to. Brought up to date on 13 December 2026, after round ten.*

Every technical word is explained where it first appears in a section.
Further terms are in [[Glossary]], and the tasks are in
[[Tasks and skills]]. The results behind each statement are in
[[Findings]], and finding numbers such as "finding C1" refer to it.

## 1. The network

A **network** is made of artificial neurons wired together. Numbers enter at
**input neurons**, pass through **hidden neurons** (neurons between the
inputs and the answer), and come out at **output neurons**. A **weight** is
the number on a connection between two neurons, and learning mostly means
changing weights. The size of a network is counted in hidden neurons.

The networks are small. A typical one has 2 to 5 input neurons, between 0
and about 20 hidden neurons, and one output neuron per task. The network
that holds the whole task ladder (the 16 tasks of [[The ladder climb]]) is
the large exception, with between about 30 and a few hundred hidden neurons
depending on the recipe.

Signals flow one way: from the inputs, through the hidden neurons, to the
outputs. An input may also connect straight to an output, skipping the
hidden neurons. In most experiments a hidden neuron reads only the inputs,
so there is a single layer of hidden neurons. Letting a hidden neuron read
hidden neurons added before it halved the network on the bracket tasks
(finding B6), and two layers of product neurons (neurons that multiply two
sums of their inputs, where an ordinary neuron only adds) learned the large
bracket tasks with half the neurons (finding L2).

A network usually **starts with no hidden neurons at all**: only connections
from inputs to outputs. Hidden neurons are added when a rule says so.

## 2. How the network knows which task is being asked

This is a design decision, and we tested it.

**What most experiments do: one output neuron per task.** The network is not
told which task is being asked. It answers *every* task at once, each on its
own output neuron, and we read the neuron for the task we care about. During
training, only the output neuron of the task being taught receives
corrections.

For tasks where the operation is part of the question, such as "a
(operator) b", the operator is simply one of the inputs: the network sees "2,
times, 1" and must act on the middle input. So adding and multiplying are
told apart by an input, inside one task.

**What it was compared with.**

- *A task signal.* One shared output neuron, plus extra input neurons that
  say which task is meant. This did worse: both of two tasks were learned on
  45 of 60 runs (runs are trainings from different random starts), against
  60 of 60 for one output per task, and it needed a bigger network
  (finding D4).
- *A learned description of each task.* Each task gets a few learned
  numbers, fed in as extra inputs. Similar tasks did end up with similar
  numbers. But the network could not use the description to pick up a new
  task (finding D4).
- *A gate.* A gate is a connection that multiplies another neuron's output
  instead of adding to it, so that the signal for the task can switch a
  hidden neuron on (1), off (0) or upside down (-1). With one shared output
  neuron and a gate that can go from -1 to +1, all eight tasks were learned
  on 10 of 10 runs, against 4 of 10 for the task as extra inputs and 0 of 10
  for a gate limited to 0 to 1 (finding D5). A worked example is in
  [[Node vectors and steering]].
- *An instruction built from shared parts.* With a person-written
  instruction that names the task by parts other tasks share, a network
  answered 83% to 86% of the questions of tasks it had never been trained
  on. That is good, since guessing the commonest answer scores 35%. The
  network could not find such an instruction by itself (findings D6, D7 and
  J6).

**The rule of no outside hands.** The project owner's rule of 13 December
2026 ([[Formal definitions]], section 0) says that when the network answers,
nothing outside the network may look up the task and then switch neurons
off. A gate is allowed when it is a connection from an input neuron that
carries the instruction, or from another neuron. A table of on-or-off
settings per task, held outside the network and looked up by the task's
number, is not. Some experiments before 13 December used such per-task
settings, for example the 96% of neurons that a task switched off in finding
L5. The agent `nohands`, in round eleven, is checking which findings break
the rule.

**What this means for the long term.** One output neuron per task cannot be
the final answer. A system that talks, plays the piano and fills in a
spreadsheet cannot have a separate set of outputs for every job, and it has
to work out *from its inputs* what is being asked. That needs the task to be
described in the input, in a form where similar tasks look similar. It is
partly solved when a person writes the description and unsolved when the
network must find it. It is where the idea of embeddings for tasks belongs
([[The formal language]]; [[Channels and shared outputs]]).

## 3. How weights are changed: gradient descent

Almost every experiment trains the network by gradient descent with
backpropagation, the standard method. Each step:

1. Show the network every question of the current task.
2. Measure the **loss**, a number saying how wrong the outputs are. The
   default is cross-entropy, the standard loss for choosing between answers.
3. For every connection, work out its **gradient**: which way its weight
   should move to reduce the loss, and how hard.
4. Move every weight a little that way. How far is the **step size**. A rule
   that gives each connection its own step size (the well-known version is
   called Adam) was needed for the bracket tasks (finding C6).

Gradient descent changes weights and biases. It never adds or removes
anything. Everything below is what we add around it.

## 4. How the network grows

**The growth rule.** Train by gradient descent. If learning **stalls** (the
loss stops falling and the task is not learned), add one hidden neuron, wire
it in, and carry on.

Refinements that were measured, with what they did:

| Refinement | What it does | Result |
|---|---|---|
| Lined-up new neuron | Choose the new neuron's starting weights so that its output already moves together with the error that remains | Exactly one neuron on 100 of 100 runs, where a random neuron often needed two or three (finding C2). A later check found that the 80 steps of lining up matter and the choice among candidates does not (finding O2) |
| Better stall test | Also require that the size of the correction is not growing; later, count wrong questions | False alarms cut from 55% to 5 to 15% |
| Add one at a time | Adding several neurons at once always left some that were not needed | Needed (finding O2) |
| Removing what is idle | After a task is learned, delete the neurons and connections no task needs, keeping a removal only if the network is right again after up to 300 steps of training | Ends at the smallest possible network on 180 of 180 runs (finding C2) and on 360 of 360 new runs (finding O2), on small tasks that need at most one neuron. Not yet shown on tasks that need several neurons |
| Cross-entropy as the loss | Fixes "wall one", below | 120 of 120 runs learned (finding C1) |
| Growing from one neuron, with weight decay | Weight decay is a small pull of every weight toward zero; the network is stopped at the first size that fits | Answered 0.35 to 0.46 of held-back sums, against 0.03 to 0.05 for a large network (those are shares of held-back questions answered right; higher is better, but a share near 0.4 is still well short of right) (finding M2) |
| A warm-up | A short stretch of training on a few of a task's questions before the main training; 10 steps on 32 questions in finding O1 | Made the separate networks that a shared network is compared with much cheaper (findings N4 and O1) |

## 5. How old tasks are protected

When a second task is taught, training can damage the first. Four ways of
handling that were compared:

| Way | What it does | What happened |
|---|---|---|
| Plain | Just train the new task, with weights left open | Tiny tasks: loses a little (0.990 of tasks kept, worst run 0.75, which means one run kept only 75% of its tasks). Games: loses a lot, for example tic-tac-toe fell from about 0.97 to about 0.85 (finding G5) |
| Lessons | Mix practice on old tasks back in while a new task is learned | Keeps tasks. Costs several times the work if done on every old task at every step; cheap if done only on old tasks that have slipped (section 7) |
| Freeze-and-read | **Freezing** sets to zero how easily the weights into the hidden neurons that old tasks depend on can change. The new task is then allowed to *read* every neuron | Keeps every task. Neurons are reused by reading |
| Kept apart | Give each task hidden neurons of its own | Keeps every task. Nothing is shared: 66 neurons for 32 tasks |

**What "freeze" really means.** Freezing fixes what a hidden neuron
*computes* (the connections coming into it). It does not stop other tasks
*using* that neuron. A new task's output neuron can connect to a frozen
neuron and read it. That is how 32 tasks ended up on 19 hidden neurons:
later tasks mostly read neurons that already existed.

**What freezing costs.** A frozen neuron cannot be reshaped to serve a new
task better. So the network grows a new neuron where reshaping an old one
would have done. When the network may keep growing, freezing is the cheaper
way to keep 32 tasks (21 hidden neurons). When the network's size is fixed
at 11 hidden neurons, freezing kept a median of 20.5 of 32 tasks and leaving
weights open with lessons kept all 32 on 10 of 10 runs (finding A5). With
unlimited tasks and a limited number of neurons, freezing alone cannot be
the final rule.

**The recipe that reached the one-network milestone.** Leave weights open,
teach the tasks easiest first, never train a task that is already learned,
and give an old task lessons only when a test shows that it has slipped
(finding L4). For the milestone itself, see [[Home]].

## 6. How neurons are shared more tightly: the rethink

Four particular tasks fit in three hidden neurons. Freeze-and-read uses four.
To get to three, old neurons must change.

**The rethink.** Before adding a neuron for a stalled new task, redraw the
hidden weights and teach *all* tasks so far together for a short while. If
that learns everything, no new neuron is needed.

It reaches three neurons on 19 of 20 runs, at 5.8 times the work of the
kept-apart rule (a ratio of two costs; above 1 is bad) (findings A2 and A3).
Two attempts in three are wasted, because the network is not yet big enough
for any reshaping to work. A cheap way to predict that was the next step.

## 7. What to practise next: the schedule

With several tasks, something must decide which to practise. A **look** is
asking an old task's questions without training, to see whether it has
**slipped**, meaning it is no longer answered correctly. Looks cost compute.

- **Go back only to a task that has slipped.** Practise the newest task;
  every five steps or so, look at the old ones; go back only to one that has
  slipped. On six tasks this learned 0.950 of the tasks, the same as
  practising everything at every step, for 178,000 connection uses against
  896,000 (finding E1). Looking every step, with the cost counted, bought
  0.021 more tasks for 2.1 times the compute, so look rarely (finding E2).
- **Let the learner choose its own next task.** On the task ladder, choosing
  by learning progress, or just not training what is already learned, cost
  less compute than a fixed order (3.06 and 3.10 billion operations against
  4.21; lower is better). Most of the saving came from skipping tasks
  already learned (finding K3).

## 8. "Wall one", and how it fell

**The symptom.** On about half of a random set of small tasks, the growth
rule got stuck with exactly one question answered wrongly, and stayed stuck.

**The cause.** The output neuron was saturated: confidently giving the wrong
answer for that one question. With squared error, the gradient on a
saturated output is multiplied by almost zero. So the one thing that needed
fixing received almost no correction.

**The fix.** Train on a loss whose gradient does not fade when the output is
confidently wrong. Result: 120 of 120 runs learned, with no extra neurons
(finding C1). This is a known cure in published work (it is the gradient
given by the "cross-entropy" loss), which we had not been using.

## 9. Learning with no error passed backwards

One rule found by a search never uses backpropagation. It was found by the
search agent's own fast code, and no other code has reproduced it yet
(finding C4).

1. When a hidden neuron is needed, draw 32 candidates. Each is a neuron
   connected to the inputs with random weights.
2. For each candidate, compute its output on every question, and measure how
   well that pattern matches the loss still left at the output.
3. Keep the best candidate. **Its incoming weights are never changed
   again.**
4. Adjust only the connections going *into the output neuron*. Each is
   changed in proportion to the output's error times the value the
   connection carries. Nothing is passed further back.

So the hidden neurons are chosen, not trained. On small true-or-false tasks
it learned 0.989 of the tasks on new three-input sequences at less compute
than any gradient rule the search tried. Whether it survives on harder tasks
is discussed in [[Theory notes]].

## 10. One small rule applied at every neuron

The project owner's idea: treat the network itself as the picture, and slide
one small rule over it, the way a convolution slides one small detector over
an image.

The version tested looks at one neuron at a time: how active it is, the
gradient on the output it feeds, whether a learned task depends on it, and
how old it is. It answers with an operation for that neuron: freeze it,
remove it, recycle it, or grow beside it. The same rule runs at every neuron
every five steps.

Found on networks of at most 8 hidden neurons, it still worked on networks of
16, where it learned 0.992 of tasks against 0.817 for the best rule that
looks at the whole network (finding C5). This is thin evidence: part of the
gap came from the whole-network rule never letting a new task read old
neurons, and not from the rule being local.

## 11. Letting a new task join a group of neurons only where it helps

A shared network that was grown from small cost 2.64 times as much to teach
as the best separate networks on the four bracket tasks, which is bad. A
nearly free test brought it level (0.89 to 0.98). Before a new task is
trained, the network answers 32 of its questions once inside each existing
group of neurons, with no training. If the loss is already low (below 0.35,
where a network that knows nothing scores 0.69), the task joins that group.
Otherwise it starts a small network of its own (finding O1).
