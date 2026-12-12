# Brief, round two: `growth` (Stream B, growing networks)

**Read `swarm/README.md` first**, then `swarm/STATUS.md`, then the round-one
handoffs of `growth`, `tasks`, `search` and `language` in
`swarm/agents/<name>/handoff.md`. Your name on the board is `growth`.
**Your folder:** `growing_networks/work/growth/` (round one's files are
there; add to them, do not overwrite results).
**Your processor core:** logical core 4 only (`taskset -c 4`, thread
variables set to 1). This machine has 8 real cores and six training runs are
using six of them. Do not use any other core.
**Time:** 150 minutes from when you start.

## The question for this round

Round one found two ways to keep old skills, and they disagree.

- **Freeze and read** (yours, `gr008`): freeze what feeds the nodes an old
  skill depends on; a new skill may read those nodes. Old skills are kept
  perfectly and related skills are learned about twenty times faster. But
  the network fills up at one skill per node (`gr009`).
- **Keep apart** (found by `search`, `s000`): a new node feeds only the task
  being learned, so a new skill never touches an old one. Cheap and small,
  but nothing can carry over.

Neither shares a node between skills. Yet `tasks` proved that four skills
(same_ab, same_bc, same_ac, parity3) fit in **three** hidden nodes
(`growing_networks/work/tasks/multi_yardstick.py`, `verify_multi.py`). So the
smallest networks share, and no rule we have can get there.

> **Find a rule that protects old skills and still lets skills share nodes.**

## What to do

1. **Fix the slip first.** `language` found that in your multi-task training
   the target is built before the gradient step and the new node's alignment
   reads the network after it, which gives the new node stray connections to
   other tasks' outputs. Fix it, rerun the plain arms of `gr003` and `gr008`
   as new registered experiments, and say how much of the "damage from plain
   training" was the slip.
2. **How much sharing is possible, and what does it cost?** For the four
   skills above, compare on at least 20 seeds: freeze-and-read; keep-apart;
   and at least two new rules aimed at sharing. Ideas, to be judged by
   measurement: lower plasticity in proportion to how much an old skill
   depends on a connection, not all-or-nothing; when a new skill stalls on a
   full network, let it change an old node while old tasks' questions are
   revisited only for that node's skills; train jointly at the end and then
   remove what is idle (does grow-then-remove find the three-node network?);
   merge two nodes that do nearly the same job. Report for each: skills kept,
   examples used, hidden nodes and connections against the proven three-node
   network, and the carry-over to a related new skill.
3. **Carry-over as a number, on purpose.** Build a small set of task
   sequences where a later task is a function of an earlier one, and a
   matching set where it is not. Report examples needed for the later task
   with and without the earlier one, for each rule. A rule that keeps skills
   apart should show no saving; say whether that is what you see.
4. **Replace silencing with something cheaper.** Finding what a skill depends
   on by silencing nodes costs one pass per node. Does the size of each
   connection's pull, which costs one pass in total, pick the same nodes?
5. **Does any of it hold with four inputs?** Rerun your best rule on a
   handful of four-input skills. Say plainly whether the waits and the
   candidate search still work or start to fail.

## Standards

Unchanged from round one: every result a registered experiment with a
checkable prediction, a control arm, at least ten seeds, fresh seeds per
experiment, rules written on the board as *when this is observed, do this
operation there*. `swarm/protocol.py` is now version 0.2: a prediction that
uses `times` against a negative measure is returned as inconclusive, so state
such margins as plain differences. As simple as possible: if a plain rule does
as well as an elaborate one, say so.

## What you hand back

`swarm/agents/growth/handoff-round2.md`, and a `handoff` post. Lead with the
answer to the question in the box: is there a rule that protects and shares,
how close does it get to three nodes for four skills, and what does it cost.
