# Brief: `search` (Stream B, growing networks)

**Read `swarm/README.md` first.** Your name on the board is `search`.
**Your folder:** `growing_networks/work/search/`.
**Your processor cores:** 14 and 15 (`taskset -c 14,15`, thread variables set
to 1 per process; run two processes).
**Time:** 150 minutes from when you start.

## Why this work matters

At the bottom of the ladder a trial costs a thousandth of a second, so we can
afford what is hopeless at real size: try a very large number of candidate
rules, at random or by breeding the ones that do well, and see which survive.
The person leading this project put it this way: life gathered around systems
that could capture energy and copy themselves; this search has to gather
around something else, **systems that master tasks whose answers can be
checked, using the fewest examples and the smallest network.** Rules that
cause forgetting die. Rules that keep skills and speed up the next one
continue. You are also the one who finds out how fast "fast" really is.

## What to do

1. **Make trials cheap, and say how cheap.** Measure how many full trials
   (one strategy, one sequence of tasks, one seed, run to mastery or to the
   budget) you can run per second per core with the core network
   (`growing_networks/core/network.py`). If it is too slow, write a faster
   engine in your folder, for example one that runs many small networks at
   once. A faster engine must give the same answers: check it against the core
   network on a sample of strategies and seeds, and report that check.
2. **Define the space of strategies.** Do not wait for the formal language
   (`language` is building it; read the board and adopt its generator when it
   exists). Start with a small family described by a handful of choices, for
   example:
   - when to act: every step; when the error has stalled for W steps; when an
     old task's score slips;
   - what to do: add a connected node; add one connection where the pull
     toward a missing connection is strongest; remove the weakest connection;
     remove a node no task depends on; lower the plasticity of connections an
     old task depends on; raise it again;
   - what to practise: the new task only; old and new mixed in a set ratio;
     the task whose score is lowest;
   - how far each gradient step moves.
   Write the family down so that someone else could rebuild it.
3. **Score a strategy on a sequence of tasks, not on one task.** The score
   has four parts: how many tasks are mastered *and still mastered at the
   end*; examples used; final network size (compared with the smallest known,
   once `tasks` posts its table); and nothing else. Decide how to combine them
   and say so. Keeping all four numbers separately matters more than the
   combined score.
4. **Search.** First at random, then by breeding the best. Aim for at least
   100,000 strategies evaluated in this session, more if the engine allows.
5. **Hold tasks back.** Find rules on one set of task sequences and test the
   survivors on sequences they never saw, including functions of more inputs
   than they were found on. A rule that only works where it was found has
   fitted its exam. Report the score on both.
6. **Say what the survivors have in common, in plain words.** "The best 20
   strategies all revisit old tasks about one step in four and add a node only
   after 300 stalled steps" is the kind of sentence we want. Compare them with
   the hand-written rules that `growth` posts on the board.
7. **The schedule on its own.** With the network rule fixed, search only over
   what to practise next, for two tasks and then three. How often should an
   old task be revisited? How fast can new tasks be brought in?

## Standards

- Register the search as an experiment before it runs, with a checkable
  prediction (for example: the best strategy found by search masters more
  held-back sequences than grow-when-stuck does). Record the random seeds so
  the search can be rerun exactly.
- The scorer is protected. Your search may never write to
  `growing_networks/core/`. A strategy that scores well must be re-scored by
  the unmodified core evaluator before you report it.
- Use published work for ideas (searches over learning rules, evolving network
  shapes, learning rules that are local to a connection). Record what you read
  in `reading.md`, and say for each source whether you checked it or are going
  from memory.
- As simple as possible. If random search finds everything breeding does, say
  so and drop the breeding.

## What you hand back

`handoff.md`, with: trials per second per core; the family searched and its
size; the best strategies written out in words; their scores on found-on and
held-back sequences; what they have in common; and what you would search next.
