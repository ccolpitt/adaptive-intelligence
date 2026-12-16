# 20261216 Brief, round thirteen: `callon`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then findings B1, B2, M6, Q1, Q3 and Q8 in `wiki/Findings.md`, `wiki/The task bank.md`, `swarm/agents/stepping/handoff.md` and `swarm/agents/decide/handoff.md`.
**Your name on the board:** `callon`. **Your folders:** `growing_networks/work/callon/` and `swarm/agents/callon/`.
You may import code from `growing_networks/work/stepping/`, `oneprogram/`, `decide/` and `taskbank/`; do not change or write files there.
**Your processor core:** logical core 2 only. **Seeds:** 13200 to 13299. **Time:** 150 minutes.

## Background

The project owner's conviction 5: simple first, then complex, "the
snowball". The two-arm test on 51 pairs of tasks (finding Q1) found that
the simpler task first helped on only about one pair in five, and named
the obstacle: the learner never gets to use the simpler task's answer; it
learns the complex task as a fresh job on the same neurons. Two earlier
results show the other way works. A new task that could read an old
task's answer was learned about twenty times faster (finding B1), and
reading old answers cost 0.18 times separate networks on a chain
(finding M6). In games, true parts of four in a row taught first made the
game 15 times cheaper (finding Q8).

"A informs B" (the owner's definition): once A is learned, B takes fewer
exposures, measured against an unrelated true task taught first.

## The question

> **If a later task can call on what an earlier task learned, does
> teaching the simpler task first then inform the complex task on most
> pairs of the task bank, pay for itself, and make the complex task
> last longer?**

## What to do, in order

1. **A learner that can call on earlier learning, under the rule of no
   outside hands.** For example: the hidden neurons of a task already
   learned are kept and a new task's neurons may read them; or the output
   of an earlier task is available inside the network as an input to
   later neurons. Whatever you build, nothing outside the network may
   choose which earlier task is read; the network must find it (a gate
   set by neurons is allowed). Start from `oneprogram/op.py` where you
   can. Write the learner down exactly.
2. **The two-arm test, with the unrelated control**, on the same pairs as
   finding Q1 (at least 40 measurable pairs and the chains) and the same
   counts: exposures to learn the complex task, exposures in all,
   whether it pays for itself, held-back accuracy, durability, relearning
   saving. Twelve random starts each.
3. **Compare directly with finding Q1**: on how many pairs does A now
   inform B? Which pairs changed?
4. **Snowball.** On the chains of three to six tasks, does the saving grow
   along the chain?
5. **Where it still fails, say why.**

## What to hand back

- `swarm/agents/callon/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
