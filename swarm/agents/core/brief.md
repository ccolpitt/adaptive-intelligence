# Brief, round five: `core`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
`swarm/ROUND5.md`, then `wiki/Formal definitions.md`,
`swarm/agents/language/handoff-round4.md`, and the proposal for the core
network that `language` posted on the board
(`python swarm/protocol.py read --last 400 --kind proposal`).
**Your name on the board:** `core`. **Your folders:**
`growing_networks/work/core_next/` and `swarm/agents/core/`.
**You may also edit, for this round only:** `growing_networks/core/network.py`
and `growing_networks/tests/test_core.py`, under the conditions below. You
own `docs/formal-language.md` and the interpreter in
`growing_networks/work/language/`.
**Your processor core:** logical core 12 only; keep jobs short.
**Time:** 150 minutes.

## Background

The project has one shared network (`growing_networks/core/network.py`),
defined by a small set of basic operations, and a formal language whose
interpreter runs teaching strategies on it. That was meant to be the common
ground for every experiment.

In round four it was not. Every agent wrote its own small network in its own
folder, because the shared one lacked what they needed and is slow:

- `shared-io` needed a signed gate (a task multiplying a neuron's output).
- `open-weights` and `ladder` needed hidden neurons reading hidden neurons
  at speed, and the new count of compute and memory.
- `language` needed a per-neuron activation function, connections with a
  delay, and cross-entropy loss, and put them in an extension
  (`growing_networks/work/language/extnet.py`).

Independent code is a good check. But the person asked for primitives,
rules and strategies to be **one consistent system**, and results that live
in five private networks are not that.

## The job

**Make the shared network able to express everything round four used, and
prove it by reproducing three round-four results on it.**

## Conditions for editing the shared network

- `growing_networks/core/evaluator.py` and `growing_networks/core/tasks.py`
  are protected. Do not touch them.
- Every existing test must still pass, and old saved networks must still
  load. Old names keep working.
- Raise the network's version and write what changed at the top of the
  file. The coordinator updates `components.json`.
- Work on a copy in your own folder first. Replace the shared file only when
  your copy passes every existing test and your new ones.

## What to do, in order

1. **Add to the network:** an activation function per neuron, settable by a
   rule; a delay on a connection, with loops allowed only through a delay;
   cross-entropy loss beside squared error; and the count of compute
   (multiplications and additions actually performed: forward pass,
   backward pass, update) and memory (stored numbers), as defined in
   section 4 of `wiki/Formal definitions.md`.
2. **Add the signed gate as a basic operation.** This is new. A gate is a
   connection of a second kind: its source multiplies the output of its
   target neuron instead of adding to the target's total. Propose the exact
   definition (what carries the weight, how the gradient flows, what it
   costs in compute) and write it into `docs/formal-language.md` and, as a
   `proposal` on the board, the wording for `wiki/Formal definitions.md`
   section 9, which lists the multiplying connection as missing.
3. **A fast path.** Agents left the shared network partly because it is
   slow at more than a few dozen neurons. Add a matrix form for whole
   batches that gives the same numbers as the node-by-node form, and a test
   that says so. Report the speed-up.
4. **Reproduce three round-four headlines on the shared network**, each as a
   registered experiment with the original numbers as the prediction:
   - the six optimisers against PyTorch (`l020`);
   - eight logic tasks on one answer neuron with four hidden neurons:
     signed gate 10 of 10 runs, gate from 0 to 1 about 0 of 10 (`s001`);
   - one delayed connection learns "is this input the same as the one
     before?" on 10 of 10 runs (`l022`).
   Where your number differs from the original, say so and find out why.
5. **Bring the language up to it:** `docs/formal-language.md` version 0.6,
   with the gate, the stream task and cross-entropy in the interpreter, and
   the consistency table at the end updated.
6. **If time remains:** write open weights with mixed lessons (`ow007`) as a
   strategy in the language, and say what the language still cannot express
   about it.

## What you hand back

`swarm/agents/core/handoff.md`. Lead with: what the shared network can now
express, which of the three results reproduced and how closely, the
speed-up, and the test command the coordinator should run before accepting
the new network.
