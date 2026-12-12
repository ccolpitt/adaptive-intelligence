# Brief, round five: `brackets`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
`swarm/ROUND5.md`, then `wiki/Node vectors and steering.md` (the section on
attention), `wiki/Tasks and skills.md` (sections 4 and 5), and
`swarm/agents/tasks/handoff-round2.md` and `handoff-round3.md`.
**Your name on the board:** `brackets`. **Your folders:**
`growing_networks/work/brackets/` and `swarm/agents/brackets/`.
**Your processor core:** logical core 0 only. **Time:** 150 minutes.

## Background

Expressions with brackets are the hardest tasks we have. A question is, for
example, (2 - 1) x 2, with numbers 0 to 2 and the operators plus, minus and
times given as inputs. The definitions and every question are in
`growing_networks/work/tasks/bridge.py` and `bridge_questions.json`; the
calculator task "a (operator) b" is in
`growing_networks/work/tasks/ladder_v1.py`.

What is known:
- Plain training never learns the 486-question bracket task. With a
  per-connection step size (Adam) a network of 128 hidden neurons does.
- In the 16-task ladder the three big bracket tasks took 199 hidden
  neurons, or 83 when hidden neurons may read hidden neurons.
- The smallest network that can do it is not known.

Why they are expensive, in the coordinator's view. In "a (operator) b" the
operator decides *what is done* with a and b. Our neurons can only add up
their inputs. To let one input choose what happens to two others, an
adding-only network has to build, in effect, a separate small circuit for
every case and add them up. What the task wants is multiplication: the
operator switching a computation on or off.

Round four showed the same thing in a simpler setting. One answer neuron
could serve eight tasks only when the task *multiplied* each hidden neuron
by a number from -1 to +1 (`s001`). An operator is a task named inside the
question.

The person wants attention to arise in this system as naturally as
possible. Attention is routing by multiplication: what flows where is
decided by the inputs themselves. This is the first test of whether a
multiplying connection pays for itself.

## The question

> **If some inputs are allowed to multiply the signals of other neurons, how
> many fewer neurons, and how much less compute, do the calculator and
> bracket tasks need?**

## What to do, in order

1. **The baseline, in your own code.** The calculator task and the
   two-term, three-term and either-bracketing tasks (B1, B2, B3), with an
   adding-only network, hidden neurons reading hidden neurons allowed,
   Adam, cross-entropy. For each: the smallest number of hidden neurons at
   which at least 8 of 10 runs learn every question, and the compute.
2. **Add a multiplying connection.** Each hidden neuron's output is
   multiplied by a signed gate computed from the operator inputs (and, for
   brackets, the input that says where the brackets are). Same tasks, same
   measurements. Report neurons and compute against step 1.
3. **Which inputs should be allowed to multiply?** You chose the operator in
   step 2 because you know the task. The network does not. Let any input
   gate any hidden neuron, with a small penalty on gates so that unused
   ones fall to nothing, and see which inputs the network picks. Does it
   find the operators by itself?
4. **Does the inner part get reused?** In (a op b) op c, the inner result is
   the answer to a smaller task. With multiplying connections and hidden
   neurons reading hidden neurons, teach the two-term task first, then the
   three-term one. Does the second now learn faster than alone, which it
   did not in rounds two to four? Check with the ablation effect that the
   three-term task really uses the two-term neurons.
5. **Tasks it has not seen.** Hold back all questions with one particular
   pair of operators (for example "times then minus") and test them after
   training. With multiplication, can it answer combinations it never saw?
   This is mastery of the skill of evaluating expressions.
6. **If time remains:** four terms (B4), and the smallest network you can
   find for B3 by removing neurons from a learned one.

## What would count against the idea

Say so plainly if you see it: with multiplying connections the tasks need
about as many neurons and as much compute as without.

## What you hand back

`swarm/agents/brackets/handoff.md`. Lead with one table (task down the side;
neurons and compute without and with multiplying connections across) and a
plain verdict. Then a proposal, in a few lines, for how the multiplying
connection should be defined as a basic operation. The agent `core` is
adding it to the shared network this round; read its posts and tell it what
you found you needed.
