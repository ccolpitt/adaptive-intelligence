# Brief, round three: `search` (search for rules, including ways to change strengths)

**Read `swarm/README.md`, then `swarm/ROUND3.md`, then `swarm/STATUS.md`,**
then `swarm/agents/search/handoff.md` and `handoff-round2.md`. Your name on
the board is `search`. Build on the files in `growing_networks/work/search/`;
do not overwrite results.
**Your processor cores:** logical 7 and 15 (one real core; two processes at
most).
**Time:** 150 minutes.

## What two rounds showed

Search finds what the score rewards. Scored on mastery, cost and size, it
kept skills apart. With carry-over added, 98% of its winners let a new skill
read old nodes. Scored on a single sum, its top strategy gave up mastery for
smallness. Ranked on one seed, its ranking was mostly luck. And in both
rounds it only chose **when to grow, freeze and remove**. Every change of a
connection's strength was still decided by gradient descent.

## What to do, in order

1. **Fix the ranking.** Mastery first, then work, then size (see
   `swarm/ROUND3.md`). Several seeds before any strategy is ranked: screen
   wide and cheap, then re-score the survivors on more seeds, and report how
   well the two stages agree.
2. **Score work, the person's "minimum energy" idea, and always reward
   reuse.** Work is connection uses: every question put to the network, for
   training or for testing, costs one use of every connection it has. A
   larger network pays more for every question for ever, so work is itself a
   push toward small, shared networks. **The person has ruled out any score
   that rewards mastery alone: every score in this round must carry an
   incentive to reuse nodes.** Compare two scores that both do: (a) mastery,
   then work; (b) mastery, then work, with an added reward for each hidden
   node that more than one skill depends on. Which produces networks that
   share more, measured against the smallest known shared network? Use
   sequences of four to eight skills where some later skills are functions of
   earlier ones.
3. **Search over how strengths change, not only over when to grow.** This is
   the part of the person's question we have not touched: *strategies, or
   algorithms to apply the primitive rules*. Add to the family, each as a
   choice:
   - a per-connection step size with memory;
   - steps that use only the direction of the pull, not its size;
   - a rule that uses only what is at the two ends of a connection (the
     activity of the node it comes from and of the node it goes to), with no
     error signal passed back;
   - mixtures of the above with gradient descent.
   Then ask: does any strategy master the held-back tasks without gradient
   descent at all? Does any beat it on work?
4. **The person's theme: one small rule applied everywhere** (bottom of
   `swarm/ROUND3.md`). Build the simplest version. One rule that looks at a
   single node and its connections (its activity, the pulls on its incoming
   connections, how much each task depends on it, its age) and answers with
   basic operations for that node. Apply the same rule at every node, every
   so many steps. Search over the rule. Compare with rules that look at the
   whole network (the stall test does). The claim to test: a local rule found
   on networks of a few nodes keeps working when the network and the tasks
   are larger.
5. **Aim at the two walls** if time remains: put the one-question-wrong
   plateau in the exam (the 12 random three-input functions from `gr019`).

## Standards

Register before running; record seeds so the search reruns exactly; never
write to `growing_networks/core/`; re-score every reported strategy with the
unmodified evaluator; hold tasks back, including four- and five-input ones;
name the representation. Log untested ideas in the idea log.

## What you hand back

`swarm/agents/search/handoff-round3.md`. Lead with: does ranking on work
alone produce reuse; does anything learn without gradient descent; does the
local rule scale.
