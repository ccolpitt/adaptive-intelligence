# 20261213 Theory notes

*The coordinator's thinking about why the results came out as they did, kept
beside the experiments. Read it when you want the reason behind a result and
not only the result. Each note says how sure it is, and what the later
experiments did to it. Brought up to date on 13 December 2026, after round
ten.*

"Known" means a standard result in published work, recalled from memory and
not re-derived here. "Reasoning" means the coordinator's argument, not
tested. Terms are in [[Glossary]], and results are in [[Findings]]. A
**network** is made of artificial neurons, a **hidden neuron** sits between
the inputs and the answer, and a **weight** is the number on a connection.
Older files call neurons "nodes".

## 1. Why "wall one" existed, and why the fix is the right one (known)

"Wall one" is our name for a failure: the growth rule got stuck with exactly
one question wrong and a flat output, on about half of a random set of small
tasks.

A neuron applies an activation function, a curve that is steep in the middle
and flat at both ends. Gradient descent (the standard way of training: move
each weight a little in the direction that lowers the loss) multiplies every
correction by the steepness at the neuron's current value. With the usual
squared error, a correction to an output neuron's weight is:

(how wrong the output is) x (steepness of the output's curve) x (the value
arriving on the connection)

When an output is confidently wrong, "how wrong" is large but the steepness
is almost zero, so the product is almost zero. The network is most stuck
exactly when it is most wrong.

The fix removes the steepness factor from the output's correction. This is
not a trick: it is what you get if you use the loss that statisticians
recommend for yes-or-no answers (cross-entropy) instead of squared error.
With that loss the steepness cancels out exactly. **Recommendation: use it
everywhere by default.** We lost two rounds to a wall that the standard
choice of loss would have avoided. **Later result:** the fix learned all 12
test tasks on 120 of 120 runs (finding C1), and cross-entropy alone cut the
network that held the task ladder from 99 hidden neurons to 30 (finding J7).

## 2. Why +1 and -1 beat 1 and 0 (known)

The correction to a connection is proportional to the value it carries. A
"false" shown as 0 carries nothing, so that connection learns nothing from
every question where its input is false. Shown as -1, false carries as much
as true. Also, inputs that average to zero make the loss surface rounder, so
gradient descent takes a straighter path. **Recommendation: codes centred on
zero, for inputs and for hidden neurons.** **Later result:** with +1 and -1,
32 five-input tasks needed 19 hidden neurons, against 30 with 1 and 0
(finding D2).

## 3. Why one layer of hidden neurons makes brackets expensive (reasoning, partly tested)

To answer (a op b) op c, the natural way is to compute the inner result and
then use it. In a network that means a hidden neuron that reads other hidden
neurons. The first growing networks had one hidden layer: a hidden neuron read
only the inputs. A single layer *can* represent any function of a few inputs,
but only by, in effect, listing cases, and the number of cases grows quickly
with the number of terms. That fits what was seen in round three: the three
large bracket tasks took 199 of the task ladder's 216 hidden neurons, and
earlier tasks gave them no carry-over (a new task being cheaper because of
tasks already learned), because a new neuron had no way to stand on an old
one.

**The prediction written then:** letting new hidden neurons read existing
hidden neurons will cut the neurons needed for brackets several-fold and make
carry-over appear on those tasks. **What happened.** It cut them by about half
and not several-fold: the three large bracket tasks added 83 new hidden
neurons against 199, and the whole network ended at 99 hidden neurons against
219 (finding B6). Carry-over in training steps was small there (bracket task
3 took 7,326 steps against 8,285 alone). Two layers of product neurons (neurons
that multiply two sums of their inputs) later learned the large bracket tasks
with half the neurons (finding L2). The large saving in steps came from round
six on, with weights left open and the tasks taught easiest first: on one
shared network a later bracket task needed a fifth to a third of the steps it
needs alone (findings K1 and N4). So the explanation is partly right for
neurons and not the main reason for steps.

## 4. Why choosing random neurons works on small tasks, and where it should stop working (known in outline)

The learner with no error passed backwards picks each hidden neuron as the
best of 32 random ones and then trains only the output's connections. It is
described in [[How a network is taught here]], section 9.

Training only the last layer is a problem with a single best answer and no
traps, which is why it is cheap and reliable. Everything then rests on
whether the hidden neurons on offer are good enough. With three or four
true-or-false inputs there are only a handful of genuinely different ways to
split the questions, so 32 random tries will usually include a useful one.
That is what was measured: it learned 0.989 of the tasks on new three-input
sequences, at less compute than any gradient rule the search tried, in the
search agent's own code only (finding C4).

As inputs grow, the number of different splits explodes, and the chance that
a random neuron is useful falls correspondingly. Published results on "random
features" say the number of random neurons needed can grow exponentially with
the number of inputs, where trained neurons do not. So:

| Size of problem | Expectation |
|---|---|
| A few inputs, up to tens of hidden neurons | Works, and is cheap. This is what we measured. |
| Tens of inputs, hundreds of neurons | Works only with many more candidates per neuron, or far more neurons than a trained network needs. |
| Images, game boards, language; thousands to millions of neurons | Not expected to compete as it stands. |

There is a middle path, also from published work (the "cascade-correlation"
method of 1990): do not pick a candidate at random, *train* each candidate
briefly to match the remaining error, then freeze it (set to zero how easily
its incoming weights can change), and let later candidates read earlier
ones. That keeps "no error passed backwards through the whole network" while
giving shaped, stacked hidden neurons. Our "lined-up neuron" is already half
of this: the 80 steps of lining up matter and the choice among candidates does
not (finding O2). **This is the version worth scaling.**

## 5. Why "together" needs 9 neurons and "in sequence" 15 to 19 (reasoning, partly tested)

Taught together, the network can choose hidden neurons that are useful to many
tasks at once: it is solving for a shared set. Taught in sequence with
freezing, each neuron is shaped for the task that was current when it was
added, then fixed. Later tasks can read it, but only as it is. The sequence is
greedy, and a greedy choice of shared parts is never better than a joint one
and usually worse.

This is the same problem brains face, and the leading account of how they
handle it (two learning systems, with replay during sleep) amounts to: learn
new things quickly in a separate place, then periodically re-teach old and new
*together* so that the shared structure is reshaped. Our "rethink" (re-teach
all tasks so far together for a short while before adding a neuron) is a
crude form of that. **The prediction:** a periodic joint re-teaching of all
tasks, followed by removing idle neurons, will get sequence learning to
within a couple of neurons of "together", and the right interval is every few
tasks, not every task. **What happened.** At 32 five-input tasks, a rethink
before each added neuron ended with 15 hidden neurons against 19 for freezing
and 66 for giving each task its own, but it cost 5.8 times the work of the
kept-apart rule (a ratio of two costs; above 1 is bad) (findings A1 and A3).
Re-teaching everything together every 8 tasks made 84% of old tasks come to
depend on a neuron added after they were first learned, and the network ended
smaller (14 hidden neurons against 20), but again at a cost in work
(finding A6).

## 6. Why freezing and sharing pull against each other (reasoning)

Freezing a neuron guarantees every task that reads it keeps working. Sharing a
neuron tightly needs it to move a little toward each new task. Both cannot be
absolute. The useful middle is to let a shared neuron move only in directions
that do not change the answers of the tasks that depend on it. Published work
has methods of this kind (for example "orthogonal gradient" methods, from
memory). In our terms: allow a change to a frozen neuron if a look at its
dependent tasks (asking their questions without training) still passes. That
costs compute, which we now price. **Later result.** Which of freezing or
leaving weights open is cheaper depends on the case: while the network may
keep growing, freezing is cheaper; at a fixed size, leaving weights open and
practising old tasks that slipped kept every task where freezing did not
(finding A5). Freezing protects every old task but holds the network to one
task per neuron (finding A4).

## 7. Why less work pushes toward reuse (reasoning, partly tested)

The first measure of work was questions times connections. A strategy that
adds a private neuron for every task pays for those connections on every later
question. A strategy that reads an existing neuron pays for one extra
connection. Work is now defined as compute and memory together, weighted 60
to 40, where a part of the network that does not fire costs nothing
([[Glossary]]). Under either measure, reuse is the cheaper way to learn a
task. It needs no separate reward, only an honest price on size. **What was
found.** Among the 50 best of 40,000 random teaching strategies, ranked on
tasks learned and then on work, 78% let a new task read old neurons, against
50% of random strategies; an extra reward for shared neurons added a factor of
1.13 against a registered prediction of 1.2 or more, so that part was refuted
(finding E3).

## 8. How many hidden neurons should many tasks need? (rough counting)

A rough upper guide. A network with k hidden neurons over n true-or-false
inputs gives each output k intermediate yes-or-no features to combine. For
tasks that are unrelated random truth tables on 5 inputs (32 questions each),
the features must together separate all 32 input patterns well enough for
every task. Around 9 to 10 features turned out to be enough for 32 tasks when
taught together, which is far fewer than one per task. For *related* tasks the
number should be smaller still, because the same feature means something in
several tasks. This is why the experiments on random tasks probably
understate how much sharing real tasks allow. In the measurements, 32 random
five-input tasks taught in sequence ended at 15 to 19 hidden neurons, against
66 when each task had its own (finding A1).

## 9. Why the best separate networks keep getting cheaper (found, not predicted)

Each time we learned to train a single task more cheaply, the separate
networks benefited more than the shared network. Fixing the size by tuning,
giving the separate networks product neurons, growing them from small, and
starting them with a short warm-up each moved the learning compute ratio (the
compute of one shared network divided by the compute of separate networks;
below 1 is good for the shared network) against the shared network
(findings M4, N4 and O1). The explanation in finding N4 is that the shared
network is larger, so each of its training steps costs more, and it also pays
for practice on old tasks and for tests. What would change it, as a working
hypothesis: let a new task start on only the part of a group of neurons that
it needs, so that a joining task does not run the whole group from its first
step (finding O1).
