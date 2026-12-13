# Brief, round six: `sparse`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND6.md`,
then section 4 of `wiki/From skills to language.md`, findings J2, J3, J4 and
J6 in `wiki/Findings.md`, `swarm/agents/combine/handoff.md`, and
`swarm/agents/instructions/handoff.md`.
**Your name on the board:** `sparse`. **Your folders:**
`growing_networks/work/sparse/` and `swarm/agents/sparse/`. You may import
code from `growing_networks/work/combine/`, `growing_networks/work/vectors/`
and `growing_networks/work/instructions/`; do not change files there.
**Your processor core:** logical core 1 only. **Time:** 150 minutes.

## Background

Work is defined so that a neuron which does not fire costs nothing. But in
every small network so far, nearly every neuron fires for every task: 97 to
100% in round five's gated networks. Those networks use tanh, whose output
is never exactly zero. So one shared network pays for all of itself on
every question, and that is one of the two reasons it costs more than
separate networks.

The Connect Four champion, which uses ReLU, shows it need not be so: on any
one position 12.6% of its units fire, with nobody having asked for that.

The project owner wants regions to arise by themselves: for a given task
only part of the network fires, and tasks of one skill fire overlapping
parts. The owner also asked whether a separate reward for sparsity is
needed. The coordinator's view is that it is not, because work already
charges only for neurons that fire; what is missing is neurons that can be
silent and a training signal that feels the cost.

In round five, `combine` tried a penalty on gates and it did not make them
sparser, and each task used 21 of 27 neurons. But its tasks were random
truth tables on the same five inputs, which share nothing.

## The question

> **With neurons that can be exactly silent and a small cost on activity,
> does each task fire only a small part of a shared network, do tasks of
> one skill fire overlapping parts, and does compute per question fall
> below that of separate networks?**

## What to do, in order

1. **A task set where sparsity is possible.** Use tasks in clear skills
   that use different inputs, for example the three-skill set on six inputs
   in `growing_networks/work/vectors/vlib.py` (`structured_tasks`): logic on
   the first three inputs, logic on the last three, and arithmetic on both.
   Also run random tasks as the hard case.
2. **Ways to be silent.** Compare, on one shared network with shared outputs
   and the task given as an instruction: (a) tanh, as now; (b) ReLU hidden
   neurons; (c) ReLU with a penalty on the size of each hidden neuron's
   activity; (d) a hard gate per task that is exactly 0 for unused neurons
   (network 0.3 has it); (e) the best of these combined. All tasks must end
   right on every question; an arm that loses tasks is reported as such.
3. **Measure firing.** For each arm: the share of hidden neurons firing per
   task; the overlap between two tasks of the same skill and of different
   skills; multiplications actually done per question; and the same for
   separate networks. Ten runs.
4. **Does watching work now?** On the sparsest arm that keeps every task,
   repeat the coordinator's check
   (`growing_networks/work/coordinator/probe_vs_vector.py`): rank neurons
   for each task by whether they fire, by a gradient probe, and by a stored
   vector, against switching each neuron off. On tanh networks watching
   scored 0.51 to 0.60, a coin toss.
5. **The milestone ratio** for the best arm: training compute and
   compute per question against separate networks, and memory.
6. **If time remains:** teach the tasks one after another on the sparsest
   arm. Does a new task of a known skill reuse that skill's region, and
   does a new skill take unused neurons?

## What to hand back

- A handoff at `swarm/agents/sparse/handoff.md` in full sentences, with a
  table of arms against firing share, overlap, tasks kept, compute and
  memory.
- Each experiment registered before it runs, with a prediction, and
  reported with a verdict.
- How sure you are, and one command under ten minutes that would most
  quickly show you wrong and accepts other seeds.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
