# Brief, round four: `ladder`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
then `wiki/The ladder climb.md`, `wiki/Formal definitions.md`,
`wiki/Theory notes.md` (note 3), and `swarm/agents/tasks/handoff-round3.md`.
**Your name on the board:** `ladder`. **Your folders:**
`growing_networks/work/ladder/` and `swarm/agents/ladder/`.
**Your processor core:** logical core 3 only. **Time:** 150 minutes.

## Background

In round three one network was taught 16 tasks in order (from "copy" to
four-term expressions with brackets) and could still do all 16. The code is
`growing_networks/work/tasks/r3_climb.py`; do not change it, copy what you
need. Two things about that result trouble the person, and they are your
job.

1. **It cost about 5.7 times the work of 16 separate networks.** The person
   asks whether that means more compute, why, and at what point learning
   one thing after another starts to pay for itself.
2. **Only two tasks got faster because of earlier ones.** The three large
   bracket tasks took as long as they do alone and added 199 of the
   network's 216 hidden nodes.

A check by the coordinator (`growing_networks/work/coordinator/reuse_check.py`)
already shows that "add", the calculator task and the first bracket task
stop working when cut off from the hidden nodes of earlier tasks. So reuse
is real up to there.

The network in that experiment has **one layer of hidden nodes**: a hidden
node reads only the inputs. A new hidden node cannot be built on top of an
old one. The coordinator's prediction is that this is why brackets are so
expensive: to answer (a op b) op c, a network wants to compute the inner
result in one node and use it in another.

## What to do, in order

1. **Finish the reuse measurement for all 16 tasks, as a registered
   experiment.** For each task: how many earlier hidden nodes it truly
   depends on (ablation effect, and the cheap attribution beside it), and
   what share of the network that is. Answer plainly: what percentage of
   each task's computation runs on neurons built for earlier tasks?
2. **Explain the 5.7 times.** Split the work of the climb into its parts:
   training the new task's own nodes; reading earlier nodes that it uses;
   reading earlier nodes that it does not use; and anything else. Then
   re-count the same runs under the new definition of work
   (`wiki/Formal definitions.md`, section 4), under which a connection that
   is not used costs nothing. How much of the 5.7 times was the old way of
   counting, and how much is real?
3. **Let hidden nodes read hidden nodes.** Change the growth step so that a
   new hidden node may read the existing hidden nodes as well as the
   inputs. Decide how it chooses which ones (all of them; or the few with
   the largest attribution for the task at hand) and say so. Re-run the
   climb. Predictions to register: the bracket tasks need several times
   fewer new nodes, and they take fewer steps in the climb than alone.
4. **Find the break-even point.** Under the new work measure, at which task
   on the ladder does learning in the climb become cheaper than learning
   alone, if it ever does? Report the curve of work per task, climb against
   alone.
5. **If time remains:** remove what no later task reads, and re-score the
   final network with the protected scorer
   (`growing_networks/core/evaluator.py`), which round three did not do.

## What you hand back

`swarm/agents/ladder/handoff.md`, written so the person can read it. Lead
with three plain answers: how much each task reuses; why the climb cost
more and whether it still does under the new measure; and what letting
hidden nodes read hidden nodes did to the bracket tasks.
