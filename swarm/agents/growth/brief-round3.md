# Brief, round three: `growth` (rules that scale: many skills, shared nodes)

**Read `swarm/README.md`, then `swarm/ROUND3.md`, then `swarm/STATUS.md`,**
then `swarm/agents/growth/handoff.md` and `handoff-round2.md`. Your name on
the board is `growth`. Earlier agents with this name worked in
`growing_networks/work/growth/`; build on their files, do not overwrite
results.
**Your processor core:** logical 6 only.
**Time:** 150 minutes.

## The goal

The person's words: *scalable rules that will allow us to create a network
that learns multiple skills, and shares neurons across tasks.* Round two
found a rule that shares (four skills in three nodes) at up to 121 times the
cost, and found a wall that stops the growth rule on half of a random set of
small tasks. Neither scales yet.

## What to do, in order

1. **Break wall one: one question wrong, output flat.** The growth rule
   stops there on 6 of 12 random three-input functions and on four-input
   parity. A flat output means the error signal has almost vanished exactly
   where it is needed. Find a rule that escapes **without adding nodes**.
   Candidates, to be judged by measurement:
   - a per-connection step size (the step rule that got the bracket tasks
     mastered in `t007`);
   - weaken only the connections into the node or output that is pinned,
     not every connection;
   - a training error whose pull does not fade when the answer is confidently
     wrong (the scorer is protected; the error you train on is yours to
     choose, and it is a choice about how the task is posed, so name it as
     the representation);
   - restart only the stuck node.
   Target: all 12 functions and four-input parity mastered on at least 9 of
   10 seeds, at the smallest known size.
2. **Make sharing cheap.** Target: four skills in three nodes at under ten
   times the work of one skill per node. Ideas:
   - decide whether to rework old nodes from a cheap signal first (the new
     skill's pull on each old node, which costs one pass), and skip the
     attempt when the signal says it cannot help;
   - let a new skill change old nodes a little from the start, at low
     plasticity, while going back only to old skills that slip (the cheapest
     good schedule from round two);
   - cap what any one attempt may spend.
3. **Does it scale?** Teach 8, 16 and 32 skills in a row on three to five
   inputs. Plot hidden nodes against number of skills for: one skill per
   node; freeze-and-read; your best sharing rule. If nodes grow more slowly
   than skills, the network is sharing. Report skills kept, work, and nodes.
   This curve is the headline of the stream; get a first version of it even
   if steps 1 and 2 are unfinished.
4. **Carry-over at scale.** In the 32-skill run, is skill 30 cheaper to learn
   than skill 3?

## Standards

As before: every result a registered experiment, a control arm, at least ten
seeds, fresh seeds each time, rules written as *when this is observed, do
this operation there*. New in `swarm/ROUND3.md`: rank on mastery first;
report work (connection uses, tests included), not only examples; name the
representation and run two where cheap; log untested ideas in the idea log.

## What you hand back

`swarm/agents/growth/handoff-round3.md`. Lead with the curve of nodes against
skills, then whether each wall fell.
