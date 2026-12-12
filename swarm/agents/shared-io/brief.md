# Brief, round four: `shared-io`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
then `wiki/Channels and shared outputs.md`,
`wiki/Node vectors and steering.md` (the sections on steering),
`wiki/Formal definitions.md`, and `swarm/agents/language/handoff.md`
(experiment `l002`) and `handoff-round2.md` (experiments `l010` to `l014`).
**Your name on the board:** `shared-io`. **Your folders:**
`growing_networks/work/shared_io/` and `swarm/agents/shared-io/`.
**Your processor core:** logical core 11 only. **Time:** 150 minutes.

## Background

Until now every task had its own answer nodes: the network was never told
which task it was doing, it answered all of them at once and we read the
answer we wanted. The person points out that this cannot scale. People have
a fixed set of muscles and learn an unbounded set of skills with them. The
network must do the same: **one fixed set of inputs and one fixed set of
outputs for every task.**

That requires two things. The network must be told which task is meant, and
the same output nodes must compute different things for different tasks.

Two earlier results say this is hard done naively. A single shared output
with an extra input naming the task failed on a quarter of runs, where an
output per task never failed (`l002`). And a learned description of each
task, fed in as extra inputs, put similar tasks close together but did not
let the network pick up a new task (`l010` to `l014`).

The coordinator's explanation: an input can only *add* to a node's total.
To make one output node answer both "same" and "different", something has
to *multiply*, so that a hidden node's effect can be turned up, down or
around depending on the task. That is called steering.

## What to do, in order

1. **Set up the protocol.** One skill: logic on two and three true-or-false
   inputs. One input channel for the question. One input channel for the
   task (an instruction). **One** output node for the answer, shared by
   every task. Write the protocol down exactly: channels, types, codes.
2. **Compare ways of telling the network the task**, with everything else
   equal, on 8 and then 16 tasks:
   - a separate output node per task (the old way; the control);
   - the task as added inputs, one input per task;
   - the task as a **gate**: each hidden node's output is multiplied by a
     learned number for that task;
   - the task as a **learned vector** compared with a learned vector at
     each node, the match setting the gate
     (`wiki/Node vectors and steering.md`, "Version 2").
   Report tasks learned first, then work. Under the new work measure a node
   that is switched off costs no compute, so also report what share of the
   network fires for each task.
3. **Measure mastery of the skill, for the first time.** Hold back some
   tasks entirely. After training, find *only* the held-back task's vector
   (or gate settings), with the rest of the network fixed, from a few of
   its questions. Report accuracy on its remaining questions, and the work
   compared with learning that task from nothing. This is the test that the
   learned description failed in round two.
4. **Does gating protect old tasks on its own?** A node that is switched off
   for a task receives no gradient from it. Teach tasks one after another
   with gates and nothing frozen. Are old tasks kept? Compare with freezing
   and with plain training.
5. **Two skills, one set of outputs.** Add a second skill whose answers are
   also yes or no (for example comparing small numbers: equal, less than)
   on the same single output node. Do the two skills end up using different
   parts of the network? Show which nodes fire for which.
6. **If time remains:** an answer that is a small number, on a shared
   number output channel used by "add" and "one more".

## What you hand back

`swarm/agents/shared-io/handoff.md`, written so the person can read it.
Lead with a plain answer: can one set of outputs serve many tasks, which way
of naming the task made it work, and what mastery of the skill came out at
on tasks the network was never trained on.
