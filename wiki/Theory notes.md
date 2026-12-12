# Theory notes

The coordinator's thinking about *why* the results came out as they did, kept
beside the experiments. Each note says how sure it is. "Known" means it is a
standard result in published work, recalled from memory and not re-derived
here. Terms: [[Glossary]].

## 1. Why wall one existed, and why the fix is the right one (known)

A node squashes its total with a curve that is steep in the middle and flat
at both ends. Gradient descent multiplies every correction by the steepness
at the node's current value. With the usual squared error, a correction to an
output node is:

(how wrong the output is) x (steepness of the output's curve) x (the value
arriving on the connection)

When an output is confidently wrong, "how wrong" is large but the steepness
is almost zero, so the product is almost zero. The network is most stuck
exactly when it is most wrong.

The fix removes the steepness factor from the output's correction. This is
not a trick: it is what you get if you use the error that statisticians
recommend for yes-or-no answers ("cross-entropy") instead of squared error.
With that error the steepness cancels out exactly. **Recommendation: use it
everywhere by default.** We lost two rounds to a wall that the standard
choice of error would have avoided.

## 2. Why +1 and -1 beat 1 and 0 (known)

The correction to a connection is proportional to the value it carries. A
"false" shown as 0 carries nothing, so that connection learns nothing from
every question where its input is false. Shown as -1, false carries as much
as true. Also, inputs that average to zero make the error surface rounder, so
gradient descent takes a straighter path. **Recommendation: codes centred on
zero, for inputs and for hidden nodes.**

## 3. Why one layer of hidden nodes makes brackets expensive (reasoning, not yet tested)

To answer (a op b) op c, the natural way is to compute the inner result and
then use it. In a network that means a hidden node that reads other hidden
nodes. Our growing networks have one hidden layer: a hidden node reads only
the inputs. A single layer *can* represent any function of a few inputs, but
only by, in effect, listing cases, and the number of cases grows quickly with
the number of terms. That fits what we saw: brackets took 199 of the ladder's
216 hidden nodes, the smallest bracket network is unknown but large, and
earlier tasks gave no carry-over, because a new node had no way to stand on
an old one. **Prediction: letting new hidden nodes read existing hidden nodes
will cut the nodes needed for brackets several-fold and make carry-over
appear on those rungs.** Filed as idea `i102`.

## 4. Why choosing random nodes works on small tasks, and where it should stop working (known in outline)

The learner with no error passed backwards picks each hidden node as the best
of 32 random ones and then trains only the output's connections.

Training only the last layer is a problem with a single best answer and no
traps, which is why it is cheap and reliable. Everything then rests on
whether the hidden nodes on offer are good enough. With three or four
true-or-false inputs there are only a handful of genuinely different ways to
split the questions, so 32 random tries will usually include a useful one.

As inputs grow, the number of different splits explodes, and the chance that
a random node is useful falls correspondingly. Published results on "random
features" say the number of random nodes needed can grow exponentially with
the number of inputs, where trained nodes do not. So:

| Size of problem | Expectation |
|---|---|
| A few inputs, up to tens of hidden nodes | Works, and is cheap. This is what we measured. |
| Tens of inputs, hundreds of nodes | Works only with many more candidates per node, or far more nodes than a trained network needs. |
| Images, game boards, language; thousands to millions of nodes | Not expected to compete as it stands. |

There is a middle path, also from published work (the "cascade-correlation"
method of 1990): do not pick a candidate at random, *train* each candidate
briefly to match the remaining error, then freeze it, and let later
candidates read earlier ones. That keeps "no error passed backwards through
the whole network" while giving shaped, stacked hidden nodes. Our "lined-up
node" is already half of this. **This is the version worth scaling.**

## 5. Why "together" needs 9 nodes and "in sequence" 15 to 19 (reasoning)

Taught together, the network can choose hidden nodes that are useful to many
tasks at once: it is solving for a shared set. Taught in sequence with
freezing, each node is shaped for the task that was current when it was
added, then fixed. Later tasks can read it, but only as it is. The sequence
is greedy, and a greedy choice of shared parts is never better than a joint
one and usually worse.

This is the same problem brains face, and the leading account of how they
handle it (two learning systems, with replay during sleep) amounts to:
learn new things quickly in a separate place, then periodically re-teach old
and new *together* so that the shared structure is reshaped. Our "rethink" is
a crude form of that. **Prediction: a periodic joint re-teaching of all
tasks, followed by removing idle nodes, will get sequence learning to within
a couple of nodes of "together", and the right interval is every few tasks,
not every task.** Filed as idea `i101`.

## 6. Why freezing and sharing pull against each other (reasoning)

Freezing a node guarantees every task that reads it keeps working. Sharing a
node tightly needs it to move a little toward each new task. Both cannot be
absolute. The useful middle is to let a shared node move only in directions
that do not change the answers of the tasks that depend on it. Published
work has methods of this kind (for example "orthogonal gradient" methods,
from memory). In our terms: allow a change to a frozen node if a feeler test
of its dependent tasks still passes. That costs looks, which we now price.

## 7. Why less work pushes toward reuse (reasoning)

Work is questions times connections. A strategy that adds a private node for
every task pays for those connections on every later question. A strategy
that reads an existing node pays for one extra connection. So under a work
score, reuse is simply the cheaper way to reach mastery. It needs no separate
reward, only an honest price on size. The extra 15% from rewarding shared
nodes directly is a nudge on top.

## 8. How many hidden nodes should many tasks need? (rough counting)

A rough upper guide. A network with k hidden nodes over n true-or-false
inputs gives each output k intermediate yes-or-no features to combine. For
tasks that are unrelated random truth tables on 5 inputs (32 questions
each), the features must together separate all 32 input patterns well enough
for every task; around 9 to 10 features turned out to be enough for 32
tasks when taught together, which is far fewer than one per task. For
*related* tasks the number should be smaller still, because the same feature
means something in several tasks. This is why the experiments on random
tasks probably understate how much sharing real tasks allow.
