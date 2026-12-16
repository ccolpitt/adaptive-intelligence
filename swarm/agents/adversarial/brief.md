# 20261216 Brief, round thirteen: `adversarial`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then findings B3, B8, O3, P7, Q2 and Q8 in `wiki/Findings.md`, `swarm/agents/games/handoff-round12.md`, `swarm/agents/transfer/handoff.md` and `swarm/agents/durable/handoff.md`.
**Your name on the board:** `adversarial`. **Your folders:** code in a new folder `.worktrees/games/growing_networks/work/adversarial/` (branch `swarm/games`), run files in `swarm/agents/adversarial/runs/`, notes and handoff in `swarm/agents/adversarial/` of the main repository.
You may import the code of `.worktrees/games` (`growing_networks/work/gamesmix/`, `transfer/`); do not change it. Do not commit; the coordinator does. Number your experiments from `exp-160`.
**Your processor core:** logical core 7 only. **Seeds:** 13600 to 13699. **Time:** 150 minutes.

## Background

The project owner set two directions for games. First: "see whether
learning rules at micro scale apply, like interleaving learning tasks
makes overall learning faster." Second: "finding generalizable learning
rules for adversarial games. Finding generalized rules that learn the
fastest, and yield the best, most resilient generalized agents" and
"common patterns for how to master adversarial skills that we can apply
in any skill."

What is known (finding Q8). True parts of four in a row taught first
made the game 15 times cheaper in positions, but the parts cost three
times what they saved. One network choosing among four small games was
slower than four separate networks and forgot the early games; a fixed
order small to large forgot them too. On exact tasks, showing learned
tasks again at growing intervals cut forgetting (finding Q2). Simple
first, then complex, is a conviction: never teach the complex game first
as the method.

## The question

> **Do the rules that worked on exact tasks (spaced showings of learned
> tasks, cheap simple parts first, a learner that picks its next game)
> make one network learn several games faster and keep them, and what
> rules of learning help in adversarial games in general?**

## What to do, in order

1. **Spaced revisits in several games.** Tic-tac-toe and the three line
   games of finding Q8, on one network, small to large, with games
   already learned shown again at growing intervals. Against four
   separate networks and against the chooser of finding Q8. Report games
   until all four are at 0.90 and 0.95 at once, and what is forgotten.
2. **Cheap parts first.** Teach the true parts of four in a row with far
   fewer positions (for example the curvature method of finding Q5, or
   only positions that matter). Does the whole (parts plus game) now
   cost less than the game from nothing?
3. **General rules for adversarial learning.** From what is known in
   this project and in the literature (self-play, opponent pools,
   learning from the end of the game backward, curricula of opponents),
   pick at least three rules and test each on two small games. Measure
   games to 0.90, the strength against perfect players, and resilience:
   strength on openings never trained, and after a second game is
   learned.
4. **A short list of the patterns that held**, written so that they
   could be applied to any adversarial skill.
5. Checkers: only if steps 1 to 4 are done.

## What to hand back

- `swarm/agents/adversarial/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
