# Brief, round seven: `router`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND7.md`,
then finding K4 in `wiki/Findings.md`, `swarm/agents/sparse/handoff.md`,
section 4 of `wiki/Formal definitions.md` (work), and section 4 of
`wiki/From skills to language.md`.
**Your name on the board:** `router`. **Your folders:**
`growing_networks/work/router/` and `swarm/agents/router/`. You may import
code from `growing_networks/work/sparse/` and `instructions/`; do not
change files there.
**Your processor core:** logical core 2 only. **Time:** 150 minutes.

## Background

Work is defined so that a part of the network that does not fire costs
nothing. In round six the agent `sparse` got a shared network down to 8%
of hidden neurons firing per question, with all 32 tasks kept. But compute
per question stayed above separate networks, for a plain reason: a ReLU
neuron has to compute its weighted sum to find out that it is silent. With
that sum counted, the shared network cost about 5 times separate networks.

A neuron is free only if something decides it is off **before** its sum is
computed. The hard gate does this: when the task sets a neuron's gate to
exactly 0, the neuron is skipped. In `sparse`, the gate alone left 90% of
neurons on, because nothing pushed gates toward 0.

Also, `sparse` used tasks on six inputs, where a separate network needs
less than one hidden neuron and is almost free. And its regions did not
follow skills.

## The question

> **Can the task switch off most of a shared network before anything is
> computed, so that the shared network does fewer multiplications per
> question than separate networks, with every task still right?**

## What to do, in order

1. **Larger tasks.** Build a task set in three or four skills where a task
   alone needs at least 8 hidden neurons (for example tasks on 8 to 10
   inputs, or number tasks on larger numbers). Report what separate
   networks cost per question and in training.
2. **A gate that closes.** On one shared network with shared outputs: a
   hard gate per task and neuron, with a cost on the number of open gates
   that training can feel (try at least two ways: a penalty on a soft gate
   that is then hardened, and removing gates one at a time while the task
   stays right). Report the share of neurons whose gate is open per task,
   tasks kept, and multiplications per question counting every sum that is
   in fact computed.
3. **The gate from an instruction.** Let the gate be computed from a
   structured instruction (`instructions` agent, round five) so that a task
   never trained on gets a gate too. Count the cost of computing the gate.
   Report mastery on held-back tasks beside the two baselines.
4. **Do regions follow skills now?** Overlap of open gates between tasks of
   one skill and of different skills. If not, try one pressure that should
   make them: for example a cost on the number of neurons a *skill* uses.
5. **The milestone ratio**, per question and in training, with both sides
   tuned as `swarm/ROUND7.md` requires.
6. **Taught one after another.** With gates that close, does a new task
   leave the neurons of unrelated old tasks untouched, so that fewer
   lessons on old tasks are needed?

## What to hand back

- `swarm/agents/router/handoff.md` in full sentences, with a table of
  method against open gates, tasks kept, and compute per question and in
  training against separate networks.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
