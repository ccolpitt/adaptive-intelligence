# Brief, round five: `ladder`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
`swarm/ROUND5.md`, then `swarm/agents/ladder/handoff.md` (round four),
`wiki/The ladder climb.md`, and `swarm/agents/shared-io/handoff.md`.
**Your name on the board:** `ladder`. **Your folders:**
`growing_networks/work/ladder/` and `swarm/agents/ladder/`. An earlier agent
with your name worked here; build on its files, do not overwrite results.
**Your processor core:** logical core 4 only. **Time:** 150 minutes.

## Background

One network can learn 16 tasks in order, from "copy" to four-term
expressions with brackets, and keep them all. Round four took that result
apart and found:

- Later tasks really do run on neurons built for earlier ones.
- Letting a new hidden neuron read every earlier hidden neuron halved the
  network: 99 hidden neurons against 219.
- But the climb still costs 2.4 to 2.7 times the compute of 16 separate
  networks. The cause is that each new task's answer neurons are connected
  to every old neuron, and trained against all of them at every step.
- Reading only the 12 most useful earlier neurons helped much less than
  reading all of them. Tidying up afterwards removed only 6% of connections.

So reuse works and its cost is that every task touches everything.

The person's question stands: **at what point does learning one thing after
another become cheaper than learning each thing alone?** So far, never.

## The question

> **Can the 16-task ladder be climbed for less compute than 16 separate
> networks, by making each task touch only the neurons it needs?**

## What to do, in order

1. **Cross-entropy first.** Round four used squared error to match round
   three. Re-run the round-four climb (hidden neurons read all earlier
   hidden neurons) with cross-entropy and report what changes: neurons,
   steps, compute. Five runs is enough for this step.
2. **Choose what to read before the long training.** For each new task: a
   short pilot of a few hundred steps with every earlier neuron connected;
   then keep only the earlier neurons with the largest attribution, cut the
   rest, and train. Try keeping 8, 16 and 32, and a rule that keeps as many
   as carry most of the attribution. This applies to the task's answer
   neurons and to its new hidden neurons separately; report both.
3. **Do not pay for frozen neurons twice.** A frozen neuron gives the same
   output for the same question every time. Keep those outputs instead of
   recomputing them, and count the memory that costs. Round four found this
   alone saves little; report what it saves once step 2 is in place.
4. **The break-even curve.** Compute per task, climb against alone, and the
   running total, for the best rule. Say plainly whether there is now a
   task after which the climb is cheaper in total. Ten runs for the
   headline.
5. **Shared outputs on the ladder.** The ladder has two kinds of answer:
   yes-or-no, and a small number. Give the network one yes-or-no output and
   one number output, shared by all 16 tasks, with the task named by an
   instruction and a signed gate (`s001`). Does the climb still keep all 16?
   What happens to neurons and compute? This is the person's requirement of
   a fixed set of outputs, applied to the ladder.
6. **If time remains:** what do the three big bracket tasks have in common?
   Of the neurons the fourth bracket task depends on, how many does the
   third also depend on?

## What you hand back

`swarm/agents/ladder/handoff-round5.md`. Lead with a plain answer to the
question in the box, the break-even curve as a small table, and the command
the coordinator should re-run to check you.
