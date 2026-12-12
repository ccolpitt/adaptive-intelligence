# Brief, round two: `tasks` (Stream B, growing networks)

**Read `swarm/README.md` first**, then `swarm/STATUS.md`, then the round-one
handoffs of `tasks`, `growth`, `language` and `search` in
`swarm/agents/<name>/handoff.md`. Your name on the board is `tasks`.
**Your folder:** `growing_networks/work/tasks/` (round one's files are there;
add to them, do not overwrite results).
**Your processor core:** logical core 13 only (`taskset -c 13`, thread
variables set to 1). **Keep jobs short.** This machine has 8 real cores; core
13 shares a real core with a training run that must not be slowed for long.
Prefer many short runs to one long one, and do not use any other core.
**Time:** 150 minutes from when you start.

## The questions for this round

Round one left three sharp facts about how tasks are posed.

1. **The ladder breaks at brackets.** Plain training on a fixed network
   masters every rung up to "the operator is part of the question" and never
   masters expressions with brackets, at 4 to 64 hidden nodes (`t005`). The
   person leading this project asked specifically for a bridge to
   expressions of two, three and four terms with brackets, so this is the
   rung that matters most.
2. **Nothing carried "equal" beyond the taught numbers** (0 of 10 seeds,
   `t002`), though one node carrying the size of the number carried it
   between taught numbers (`t004`, `t006`).
3. **Left to choose its own codes, a network orders numbers only when the
   task depends on order** (`t003`).

## What to do

1. **Why do brackets fail: no room, or bad training?** Decide it with
   evidence. Find, by search or by construction, a small network that does
   answer every bracket question; if one exists at a size plain training was
   given, the failure is training and not room. Then try: a smaller step and
   more steps; teaching the inner expression first and the outer one second;
   and the growth rules from `growth` (`gr005`, `gr008`) in place of a fixed
   network. Report which change, if any, gets the rung mastered.
2. **Build the bridge.** Define the rungs between "and, or, same" and full
   bracket expressions in small steps: two terms, then three, then four, with
   the operator as part of the question at each step. Every question and
   answer listed. Mark which expressions are held back for testing rules.
   Measure whether mastering each rung makes the next one cheaper, which is
   the project's headline measure applied to the ladder itself.
3. **Does "equal" ever carry beyond the taught range?** Round one stopped
   training at first mastery. Published work on small arithmetic tasks
   reports a late jump in handling unseen cases after much longer training
   with a pull toward small weights. Test exactly that for "equal" and for
   "one more" with held-out numbers: train far past mastery, with and without
   that pull, and watch the held-out score. Say plainly whether the jump
   appears.
4. **The smallest network for a number task.** Round one's yardstick covers
   true-or-false functions only. Give at least one number rung (for example
   "equal" on 0 to 7 with one node per number) a smallest known network, and
   say whether it is proven or only the best found.
5. If time remains: a compressed code for numbers (the size node on a
   logarithmic scale), and the first exact definition of a rung that needs
   memory (the answer depends on a sequence shown one item at a time). That
   rung needs connections that loop back, which the network does not have;
   write down exactly what would have to be added.

## Standards

Unchanged: new tasks in your own folder under new names; scoring stays exact;
every measurement a registered experiment with a checkable prediction and
fresh seeds; choose settings on pilot seeds that are not in the registered
list, and say so. `swarm/protocol.py` is now version 0.2, after your own
proposal: a prediction using `times` against a negative measure is returned
as inconclusive, so state such margins as plain differences.

## What you hand back

`swarm/agents/tasks/handoff-round2.md`, an updated
`growing_networks/work/tasks/ladder.md`, and a `handoff` post. Lead with: why
brackets fail, and what the bridge to them looks like.
