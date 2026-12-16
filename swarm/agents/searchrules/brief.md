# 20261216 Brief, round thirteen: `searchrules`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then findings P2, Q2, Q3, Q5, F1, F2 and F3 in `wiki/Findings.md`, `swarm/agents/durable/handoff.md`, `swarm/agents/selfpaced/handoff.md`, and `wiki/The formal language.md`.
**Your name on the board:** `searchrules`. **Your folders:** `growing_networks/work/searchrules/` and `swarm/agents/searchrules/`.
You may import code from `growing_networks/work/selfpaced/`, `durable/`, `oneprogram/`, `exposures/` and `taskbank/`; do not change or write files there.
**Your processor core:** logical core 0 only. **Seeds:** 13000 to 13099. **Time:** 150 minutes.

## Background

The project owner wants the learner's rules found by search, not only
written by hand: "I want this to be an evolved rule... run lots of
experiments... and heat seek on what we empirically see works. We need to
balance following a gradient vs. coming up with refutable hypotheses."
The three core ideas (pick the next task by progress and skip learned
ones; go back only to a task that slipped; add neurons when stuck) may be
replaced if a search finds better rules.

What is known. A self-paced learner with five rules used about 0.7 times
the work of hand-laid practice (finding P2). Showing learned tasks again
at growing intervals cut slips from 88 to 36 (finding Q2), and testing
every 12 steps instead of 25 halved slips for no more compute. Adding as
many neurons as there are unfinished tasks beat "add 4" (finding Q2). A
curvature method cut showings of each question from hundreds to tens
(finding Q5). An earlier blind search over teaching strategies found
whatever its score rewarded (findings F1 to F3), so the score matters.

## The question

> **Can a search over the learner's rules find rules that learn a set of
> tasks with less compute and fewer exposures, and keep them longer,
> than the best hand-written rules, and what do the found rules have in
> common?**

## What to do, in order

1. **A space of rules**, written as data, each a part that can be
   swapped: how the next task is chosen; when and what to test; what to
   show again and at what intervals; when to add neurons and how many;
   when to give up; the training method and step size (Adam, the
   curvature method of finding Q5 for small networks). Include today's
   best hand-written rules as one point in the space.
2. **A score that cannot be gamed**: learning compute and exposures to
   learn every task, plus durability measured after a fixed set of later
   tasks with no practice, plus every task right at the end. Write the
   score down before searching, and say why it cannot be won by a
   trivial rule.
3. **Search** on tuning seeds (13000 to 13049) with an evolutionary
   search (mutate and keep the best) or another method you can justify.
   Count the compute of the search itself and report it.
4. **Test** the best three found rules and today's best hand-written rule
   on seeds 13050 to 13069, on the task ladder and on 24 tasks of the
   task bank in order C (mixed across skills). A found rule counts as
   better only if it wins on the test seeds.
5. **Read the found rules.** What do they share? Which parts of the core
   ideas survived, and which were replaced?
6. **Turn the best rule into one refutable hypothesis** and test it once
   on new seeds.

## What to hand back

- `swarm/agents/searchrules/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
