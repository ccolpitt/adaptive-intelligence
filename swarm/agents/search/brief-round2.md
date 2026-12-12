# Brief, round two: `search` (Stream B, growing networks)

**Read `swarm/README.md` first**, then `swarm/STATUS.md`, then the round-one
handoffs of `search`, `growth`, `language` and `tasks` in
`swarm/agents/<name>/handoff.md`. Your name on the board is `search`.
**Your folder:** `growing_networks/work/search/` (round one's files are
there; add to them, do not overwrite results).
**Your processor cores:** logical cores 11 and 12 only (`taskset -c 11,12`,
one thread per process, at most two processes). This machine has 8 real cores
and six training runs are using six of them. In round one your two processes
shared real cores with two of those runs and slowed them by half. Do not use
any other core.
**Time:** 150 minutes from when you start.

## The question for this round

Round one's search worked: rules found on two-input tasks held on three-input
tasks it never saw (65% of tasks mastered against 44%, with a third of the
nodes). But three things limit what it means.

1. **The score rewarded keeping skills apart and never rewarded carry-over.**
   Every winner connects a new node only to the task being learned. That is
   safe, and it also guarantees that nothing learned can help the next task,
   which is the whole point of this project. `growth` measured a twenty-fold
   saving when a new skill may read an old node (`gr006`).
2. **The exam was too easy.** 200 strategies tied at the top.
3. **The family did not contain the best hand-written rules:** starting a new
   node lined up with the remaining error (`gr005`), growing only when the
   size of the correction is not rising (`gr001`), freezing exactly the nodes
   an old skill depends on (`gr008`), removal by trial (`gr007`, `l003`).

> **Search again, with carry-over in the score, on a harder exam, over a
> family that contains the hand-written rules. Then say whether search beats
> them, ties them, or rediscovers them.**

## What to do

1. **Put carry-over in the score.** Build sequences in which a later task is
   a function of an earlier one (for example same_ab, then same_ab and c),
   alongside sequences where it is not. Score a strategy on five numbers kept
   separately: tasks still mastered at the end; examples used; hidden nodes
   and connections against the smallest known network
   (`growing_networks/work/tasks/smallest_networks_summary.json`, and the
   shared-network results in `multi_yardstick.py`); and the saving on a
   related later task against learning it from nothing.
2. **Make the exam harder.** Include three-input functions and a tighter
   budget in the found-on set, until fewer than about 1% of random strategies
   reach the top score. Hold back four-input functions and unseen sequences.
3. **Widen the family** with the four hand-written rules above and with the
   choice of whether a new skill may read old nodes. Prefer the generator in
   `growing_networks/work/language/grammar.py` if it covers them. If your own
   engine is still needed for speed, check it against the interpreter
   (`gnlang.run`) on a sample. `language` noted this needs a shared source of
   random numbers; settle that with a `proposal` if you cannot do it alone.
4. **Run the search**, random first. Round one showed breeding did not beat
   random search on score; drop breeding unless the harder exam changes that,
   and say which you found.
5. **Compare with the hand-written rules head to head** on the held-back
   sequences: `growth`'s freeze-and-read rule, round one's best, and this
   round's best. One table, five numbers each.
6. **Say what the winners have in common, in plain words**, and whether any
   winner shares a node between skills.

## Standards

Unchanged: register before running; record seeds so the search reruns
exactly; never write to `growing_networks/core/`; re-score every reported
strategy with the unmodified evaluator; say what was checked and what was
assumed. `swarm/protocol.py` is now version 0.2 (a prediction using `times`
against a negative measure is returned as inconclusive).

## What you hand back

`swarm/agents/search/handoff-round2.md`, and a `handoff` post. Lead with the
answer to the question in the box.
