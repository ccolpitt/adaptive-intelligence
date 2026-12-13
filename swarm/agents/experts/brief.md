# 20261214 Brief, round eleven: `experts`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND11.md`,
then findings K4, L5, M5, O1 and J6 in `wiki/Findings.md`,
`swarm/agents/router/handoff.md`, `swarm/agents/sparse/handoff.md`,
`swarm/agents/growshared/handoff.md`, and section 0 of
`wiki/Formal definitions.md`.
**Your name on the board:** `experts`. **Your folders:**
`growing_networks/work/experts/` and `swarm/agents/experts/`. You may
import code from `growing_networks/work/router/`, `sparse/`,
`growshared/` and `instructions/`; do not change or write files there.
**Your processor core:** logical core 3 only. **Time:** 150 minutes.

## Background

The project owner wants parts of one network to come to serve different
tasks by themselves, as a mixture of experts does, without the parts
being designed: "I think the human brain doesn't utilize all its neurons
when operating. I don't use my smell neurons when I'm typing something."
The owner also pointed out that the cost of answering matters more than
the cost of teaching if a network is taught once and then used for a long
time.

What we have:

- In round seven, each task switched off about 96% of a shared network
  of 256 hidden neurons, and tasks of one skill shared more neurons than
  tasks of different skills. But each task kept about as many neurons
  (9) as it needs in a network of its own (7), so answering a question
  cost 1.23 times as much as on a separate network (finding L5).
- **That result breaks the owner's rule of no outside hands.** Each task
  had its own table of on-or-off settings, looked up by the task's
  number, and a program outside the network decided which to close. The
  saving was also only counted: the code still did the arithmetic.
- Two things do meet the rule. Switches learned as ordinary numbers
  inside the network found which inputs to ignore (finding M5). And
  switches computed by the network from a written instruction kept
  trained tasks right (part of finding L5).

## The question

> **Can a network, with nothing reaching in from outside, come to use
> only part of itself for each task, with related tasks using the same
> part, so that answering a question takes fewer multiplications than on
> a separate network for that task?**

## What to do, in order

1. **A network that meets the rule.** The task reaches the network only
   as an instruction on ordinary input neurons (a structured instruction
   as in finding J6, not a bare task number). A hidden neuron is switched
   off only by another neuron: a small part of the network reads the
   instruction and its outputs multiply hidden neurons' outputs by
   exactly 0 or 1. Everything is trained by gradient descent in PyTorch,
   with a cost on the number of switches left on. Say how the exact 0 or
   1 is trained.
2. **A real saving, measured.** Write the answering code so that a
   switched-off neuron's sum is truly not computed (for example by
   selecting the rows of the weight matrix that are on), and measure both
   the count of multiplications and the time taken, against a separate
   network per task. Include the cost of working out the switches.
3. **Tasks.** At least 24 tasks in three or four skills, each needing
   several hidden neurons alone, some tasks of a skill being closely
   related (`router`'s task set is a starting point). Hold back a few
   tasks of each skill.
4. **Do parts form, and do related tasks share them?** The share of
   hidden neurons on per task; the overlap between tasks of one skill and
   of different skills; and, most important, how many tasks each neuron
   that is ever used serves. In round seven that was 1.4, which is why
   nothing was saved.
5. **Push toward sharing.** Try pressures that should make one neuron
   serve several tasks: a network deliberately too small for every task
   to have its own neurons; a cost on the total number of neurons ever
   used; teaching related tasks together before unrelated ones. Report
   the three ratios of `swarm/ROUND11.md` for each, and say after how
   many questions any extra cost of teaching is repaid.
6. **Held-back tasks.** A new task of a known skill arrives with its
   instruction. Does it switch on that skill's part, and how well is it
   answered with no training? Give the two baselines of
   `swarm/ROUND6.md`.

## What to hand back

- `swarm/agents/experts/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; how the network
  switches parts of itself off, exactly; the three ratios, with the
  measured time; the rule of no outside hands; how sure you are; the
  command that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
