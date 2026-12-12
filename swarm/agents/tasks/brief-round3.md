# Brief, round three: `tasks` (how far can one network climb the ladder)

**Read `swarm/README.md`, then `swarm/ROUND3.md`, then `swarm/STATUS.md`,**
then `swarm/agents/tasks/handoff.md` and `handoff-round2.md`, and
`growing_networks/work/tasks/ladder.md`. Your name on the board is `tasks`.
Build on the files in `growing_networks/work/tasks/`; do not overwrite
results.
**Your processor core:** logical 14 only.
**Time:** 150 minutes.

## The goal

The person's words: *actually master more tasks, push the boundary of what
the toy curriculum gets you*, and *I want to see a connection between
representation and results*.

So far every rung has been mastered by a fresh network of its own. Nobody has
taken **one** network up the ladder. And most experiments used a single way
of showing the task.

## What to do, in order

1. **One network, the whole ladder.** Teach one network the rungs in order:
   copy, not, and, or, same, different, three-term true-or-false expressions,
   equal on small numbers, less than, one more, add, the operator as part of
   the question, then the bracket bridge B1 to B4. Use the best rules found
   so far, and say which you used: grow when stalled with a lined-up new
   node; freeze what old rungs depend on while letting new rungs read it; go
   back only to a rung that slips; a per-connection step size (needed for
   brackets). Read `swarm/agents/growth/handoff-round2.md` and
   `swarm/agents/language/handoff-round2.md` for these.
   Report, rung by rung: mastered or not; every earlier rung still mastered
   or not; work to master it here against work from nothing (the carry-over);
   nodes added; total nodes against the sum of the separate networks.
   **The headline is the highest rung reached with every earlier rung kept.**
2. **Representation as a column, not a footnote.** Run step 1 under at least
   two ways of showing values, and three if it fits: one node per value; one
   node carrying the size of the number; binary digits. For each rung, which
   representation was cheapest, which kept the network smallest, which
   carried over most? One table: rungs down the side, representations across.
3. **Where does the climb stop, and why?** For the rung where it stops, say
   whether it is room, the training rule, forgetting, or the way the task is
   shown. Change one thing and show the rung is then passed.
4. **The first rung with state and actions.** Everything so far is a single
   question and a single answer. Define, exactly, the smallest task where the
   network must act more than once and what it did earlier matters: for
   example a game of taking one or two stones from a small pile, where the
   right move depends on the pile. It can be solved completely, so the
   yardstick stays exact. Say how the pile (state) and the move (action) are
   shown, in two ways, and measure both. The agent `bridge` is doing
   tic-tac-toe in the other stream; read its board posts so the two fit.
5. If time remains: the smallest network for the bracket rung, by removing
   nodes from a mastered one and retraining.

## Standards

New tasks in your own folder under new names; scoring stays exact; every
measurement a registered experiment with fresh seeds; settings chosen on
pilot seeds outside the registered list. New in `swarm/ROUND3.md`: rank on
mastery first; report work (connection uses, tests included); log untested
ideas in the idea log.

## What you hand back

`swarm/agents/tasks/handoff-round3.md`, and an updated `ladder.md`. Lead with
the highest rung reached with everything below it kept, and the table of
rungs against representations.
