# Brief, round nine: `world`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND9.md`,
then section 5 of `wiki/From skills to language.md`,
`wiki/Channels and shared outputs.md`, findings K6, L3 and M3 in
`wiki/Findings.md`, and the stones game in `wiki/Tasks and skills.md`.
**Your name on the board:** `world`. **Your folders:**
`growing_networks/work/world/` and `swarm/agents/world/`.
**Your processor core:** logical core 4 only. **Time:** 150 minutes.

## Background

The project owner wants the system to build "an emergent model of the
world that helps the agent predict what will happen in the future", so
that "a new skill, with the good model, should be more about choosing
actions with known consequences, rather than randomly exploring a state
space and seeing what works." The owner also asked for a ladder of physics
tasks with Newton's laws, and noted that how to show mass, velocity and
force is an open question.

Nothing has been done on this yet. This is the first step, and it should
be small and exact, like the rest of the project.

## The question

> **Can a small network learn to predict the next state of a tiny physical
> world, and does having that predictor let it solve a control task in
> that world with far fewer tries than learning the task by trial and
> error?**

## What to do, in order

Build the smallest world that has real dynamics: a ball on a line of, say,
16 positions, with a whole-number velocity, moving one step of time at a
time, bouncing off the ends. Then a push (an action of -1, 0 or +1 that
changes the velocity). Then, if time allows, a constant pull to one side
(gravity) and a second dimension. Everything is whole numbers, so every
answer is exact.

1. **How to show the state.** Position and velocity as numbers (in the
   ordered number code round seven found necessary for unseen values), or
   as two positions one step apart, which is how velocity would have to
   be read from the senses. Say what each costs.
2. **A ladder of prediction tasks**, each learned to every question
   right, with questions needed and network size: where is the ball next
   (constant velocity); the same with a bounce; the same with a push;
   then predict several steps ahead by feeding the prediction back in.
   Hold back some position-and-velocity pairs and report accuracy on
   them, beside the two baselines of `swarm/ROUND6.md`. Grow the network
   as `swarm/ROUND9.md` asks. Which parts does it want: adding neurons
   are enough for "position plus velocity"; is a bounce harder?
3. **Does an earlier rung help a later one?** Constant velocity, then
   bounce, then push, on one network, against each from nothing, with the
   shuffled-answer control.
4. **A control task.** Start anywhere; reach a target position and stop
   there, in as few steps as possible, by choosing pushes. Three learners:
   (a) trial and error with no model (a simple table or a small network
   learning from reward); (b) the same, but it first learned the
   predictor from watching random pushes, and plans by trying actions in
   the predictor; (c) plans with the true rules, as the best possible.
   Report tries in the real world needed to solve every start, and compute.
   Count the watching in (b)'s bill.
5. **A new task in the same world**, for example reach the target with a
   given velocity, or avoid a forbidden position. Does (b) need almost no
   new tries, since the world has not changed?
6. **Write the world down** as a channel and a task family in the style
   of `wiki/Formal definitions.md` and `wiki/Tasks and skills.md`, and
   propose the next three rungs toward mass and force. Post it on the
   board.

## What to hand back

- `swarm/agents/world/handoff.md` in full sentences, with tables.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
