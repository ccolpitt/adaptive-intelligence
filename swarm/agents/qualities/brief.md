# 20261216 Brief, round twelve: `qualities`

**Read first:** `swarm/ROUND12.md` and everything it tells you to read,
above all section 2a of `wiki/Formal definitions.md`. Then findings M2,
P6, L3, K2, N5 and J2 in `wiki/Findings.md`,
`swarm/agents/growrules/handoff.md`, and `wiki/The task bank.md`.
**Your name on the board:** `qualities`. **Your folders:**
`growing_networks/work/qualities/` and `swarm/agents/qualities/`. You may
import `growing_networks/work/taskbank/bank.py` and code from
`growrules/` and `squeeze/`; do not change or write files there.
**Your processor core:** logical core 3 only. **Seeds:** 12300 to 12399.
**Time:** 150 minutes.

## Background

The project owner said: "A superficial learning doesn't matter as much as
a deep learning that generalizes to other tasks. Please come up with
formal definitions of generalized learning... We need to formalize
different qualities of learning that benefit learning new skills. In a
future swarm of tasks, come up with ways to detect which types of
learning are occurring, and favor learning rubrics that yield generalized
learning, or learning that helps future task learning. My hypothesis is
that learning that helps create a world model is the definition of
learning that helps with future tasks."

The coordinator wrote the definitions on 15 December 2026, in section 2a
of `wiki/Formal definitions.md`: held-back accuracy, durability,
relearning saving, forward help, head start, breadth, and the world-model
score. The **world-model score** is how well a true quantity of the world
that is not itself the answer (the inner value of a bracket, the number
of lit cells, the sum inside a longer sum) can be read from the hidden
neurons by a small reader. You are the first to measure them. If a
definition is unclear or cannot be measured as written, say so and
propose the exact wording that should replace it.

We already know one case of superficial learning: on the calculator and
the bracket tasks every network memorised, while on sums a small grown
network learned much of the rule (finding P6).

## The question

> **Can we measure which quality of learning is occurring, and is it true
> that ways of teaching which give a higher world-model score also give
> more forward help and more durable learning?**

## What to do, in order

1. **A measuring kit**, `ql.py`: one function for each of the six
   qualities and one for the world-model score, each taking a trained
   network and a way of teaching it. Test each function on a case where
   the right value is known (for example a network that was taught
   nothing).
2. **Task sets with a known true quantity behind them**, from the task
   bank: an arithmetic chain (`n_add`, `add3` and the tasks that build on
   them), a counting chain, the grid-picture tasks that feed number
   tasks, and the bracket tasks. For each, name the true quantities.
3. **Ways of teaching**, at least six, on the same tasks: a large fixed
   network; a network grown from one neuron with weight decay (a small
   pull of every weight toward zero); numbers shown as one value against
   one input for each value; related tasks taught first; several tasks
   taught together; and one way of your own. Six random starts each.
4. **Measure everything for every cell** (a cell is one task set under
   one way of teaching): the six qualities on a fixed set of new tasks,
   and the world-model score.
5. **Test the owner's hypothesis.** Across all cells, does a higher
   world-model score go with higher forward help, breadth and durability?
   Give the table and one plain number for the strength of the link, and
   say how many cells it rests on. Report it whichever way it comes out.
6. **Detect it early.** Find a signal that can be read cheaply during
   learning and that predicts, before the later tasks are taught, whether
   the learning will turn out general. Say which signal predicts best.
7. **Which ways of teaching to favour**, in one short list, with the
   numbers behind each.

## What to hand back

- `swarm/agents/qualities/handoff.md`, dated in its title. Sections: the
  plain answer; any change you propose to the definitions; the table of
  cells; the test of the owner's hypothesis; the early signal; the rule
  of no outside hands; the rule that tasks must be true; how sure you
  are; the command that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
