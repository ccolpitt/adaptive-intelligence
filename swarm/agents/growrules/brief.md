# 20261214 Brief, round eleven: `growrules`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND11.md`,
then findings C2, O2, M2, L1 and N3 in `wiki/Findings.md`,
`swarm/agents/growprune/handoff.md`, `swarm/agents/squeeze/handoff.md` and
`swarm/agents/parts/handoff.md`.
**Your name on the board:** `growrules`. **Your folders:**
`growing_networks/work/growrules/` and `swarm/agents/growrules/`. You may
import code from `growing_networks/work/growprune/`, `squeeze/`, `parts/`,
`products/` and `brackets/`; do not change or write files there.
**Your processor core:** logical core 1 only. **Time:** 150 minutes.

## Background

The project owner called this "a great finding" and a core idea: a
network that adds a hidden neuron when learning has stopped improving,
and afterwards removes what it did not need, learns tasks that ordinary
training cannot and ends at the smallest network that can do the task.
The owner also read a second result as one of the best so far: a network
kept small is forced to learn the rule, where a network with room simply
memorises its training questions. A network grown from one neuron
answered 35% to 59% of sums it had never seen; a network with 20 hidden
neurons answered 3% to 5%, which is no better than guessing.

Round ten took the grow-then-remove policy apart (finding O2). On small
true-or-false tasks it reached the smallest possible network on 360 of
360 runs. Two gaps were left. No task there needed more than one hidden
neuron, so the policy is untested where it matters. And the removal tests
cost about seven times the compute of training. That agent also could not
get the calculator task or the first bracket task learned at all in its
set-up, so it says nothing about them.

## The question

> **Does "grow from small, then remove" still find a small network that
> has learned the rule on tasks that need several hidden neurons, and how
> far beyond half of unseen questions can it be pushed?**

## What to do, in order

1. **A set-up in which the larger tasks are learned.** Earlier rounds
   learned the calculator task and bracket tasks 1 to 3 with
   cross-entropy and the Adam optimiser (finding J5: 10, 6, 16 and 24
   hidden neurons) and with product neurons, which multiply two sums of
   their inputs (findings K5, L2: 4, 3, 8 and 10). Start from that code
   so that the tasks are learned, then put the grow-then-remove policy of
   finding O2 on top.
2. **Does it find the smallest known network?** On the calculator task
   and bracket tasks 1 and 2, with ordinary neurons and with product
   neurons: hidden neurons and connections at the end, against the
   smallest fixed-size network known; compute, split into growing and
   removing; ten runs.
3. **The choices of finding O2, where they can be tested.** How a new
   neuron is started (lined up with the remaining error, against random);
   one neuron at a time against several; the order of removal. These made
   no difference or could not be told apart when one neuron was enough.
4. **A cheaper way to remove.** Removal tests cost seven times the
   training. Try: test a removal on a sample of questions first; remove
   several of the least useful at once and put back only if needed;
   remove during training by a small steady pull on every weight toward
   zero and delete what reaches zero.
5. **Unseen questions.** Hold back a third of the questions of each task
   (for the calculator and bracket tasks, hold back whole pairings of
   operator and numbers). Report the share of held-back questions
   answered right for: a large fixed network; the grown network; the
   grown-then-removed network; each with and without the steady pull
   toward zero, and with a longer wait before adding a neuron. Sums stand
   at 59% at best. What gets furthest, and on which tasks does nothing
   help?
6. **A map.** One table: for each task, the smallest network found, the
   share of unseen questions answered, and whether the network learned
   the rule or memorised. Say what the tasks where it learned the rule
   have in common.

## What to hand back

- `swarm/agents/growrules/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; the policy,
  exactly; the map; the rule of no outside hands; how sure you are; the
  command that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
