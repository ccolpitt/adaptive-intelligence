# Brief, round ten: `growprune`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND10.md`,
then findings C1, C2, C3, A2, A6, M2 and N3 in `wiki/Findings.md`, the
handoffs in `swarm/agents/growth/`, `swarm/agents/squeeze/handoff.md` and
`swarm/agents/parts/handoff.md`, and the code in
`growing_networks/work/growth/` (the experiments named `g000`, `gr005`,
`gr007` and their neighbours).
**Your name on the board:** `growprune`. **Your folders:**
`growing_networks/work/growprune/` and `swarm/agents/growprune/`. You may
import code from `growing_networks/work/growth/`, `squeeze/`, `parts/` and
`brackets/`; do not change or write files there.
**Your processor core:** logical core 1 only. **Time:** 150 minutes.

## Background

In the first rounds we found that a network which adds a hidden neuron
when learning has stopped improving, and afterwards removes the parts that
turned out not to be needed, learned small true-or-false tasks that
ordinary training could not, and ended at the smallest network known to be
able to do the task. The record says: the task "same" (are two inputs
equal?) was learned on 10 of 10 runs with growing and 0 of 10 without; a
new neuron chosen to line up with the remaining error was enough by
itself on 100 of 100 runs; and growing then removing reached the proven
smallest network on 180 of 180 runs (finding C2). Later, growing from one
neuron with weight decay (a small pull of every weight toward zero) was
found to answer about ten times more questions the network had never seen
(finding M2).

The project owner read finding C2 and wrote: "This is a great finding.
Please do more exploration here to get more confident and nuanced. What
are criteria for pruning? How do we initialize new neurons? What was our
policy?"

Finding C2 is three lines long and answers none of that. The evidence is
"solid on true-or-false tasks of two and three inputs" and has not been
tested beyond them.

## The question

> **What exactly is the grow-then-remove policy that worked, which of its
> choices matter, and does it still reach the smallest network on larger
> tasks?**

## What to do, in order

1. **Write down the policy that was used**, from the code, in plain
   words and exactly: when a neuron is added (what counts as "stalled",
   over how many steps); how the new neuron's incoming weights are chosen
   (the code tries a number of random candidates and keeps the one whose
   output best matches the error that remains; say how many, and how
   "best matches" is measured); how its outgoing weight starts; what
   "removing idle parts" removes (neurons, connections, or both), in what
   order, by what test, and whether training continues afterwards. This
   description is the first section of your handoff.
2. **Repeat the original result** on random starts not used before, to
   confirm it still holds with the present code.
3. **How a new neuron is started.** Compare, on the same tasks: lined up
   with the remaining error (the present way), with different numbers of
   candidates; random weights; small random weights; a copy of an
   existing neuron with a little noise; weights of zero going out, so that
   adding the neuron changes nothing at first. Measure neurons needed,
   steps, compute, and how often the task is learned.
4. **When to add.** The length of the wait before deciding learning has
   stalled (finding M2 found a longer wait helped unseen questions), and
   adding one neuron against several at once.
5. **What to remove, and by what test.** Compare: remove a neuron if the
   task stays learned without it (try each in turn); remove the neuron
   with the smallest outgoing weights; remove the neuron that is least
   active; remove single connections by the same three tests; remove,
   then train a little, then test again. Measure final size against the
   smallest known network, compute spent on removing, and whether the
   task is still learned on every run.
6. **Larger tasks.** Run the best policy and the original policy on:
   three-input and four-input true-or-false tasks; sums and comparisons
   on small numbers; the calculator task; bracket task 1. Where the
   smallest possible network is not known, compare with the smallest
   fixed-size network that learns the task on at least 8 of 10 runs.
   Report also the share of held-back questions answered (a third held
   back), since finding M2 says small grown networks answer more of them.
7. **Several tasks.** With two or three tasks taught one after another on
   one network, does removing after each task damage earlier tasks, and
   does the network end smaller than without removing?

## What to hand back

- `swarm/agents/growprune/handoff.md` written for a reader who was not
  there (see `swarm/ROUND10.md`). First section: the policy, exactly.
  Then a table for each choice (how a neuron is started, when to add,
  what to remove), each row saying what was tried and what happened.
  Last: the policy you recommend as the default, and how sure you are of
  each part of it.
- Each experiment registered before it runs and reported with a verdict.
- One command under ten minutes that accepts other random starts, does
  not overwrite registered result files, and would most quickly show you
  wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in a few sentences, before any detail.
