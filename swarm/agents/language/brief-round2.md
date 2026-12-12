# Brief, round two: `language` (Stream B, growing networks)

**Read `swarm/README.md` first**, then `swarm/STATUS.md`, then the round-one
handoffs of `language`, `search`, `growth` and `tasks` in
`swarm/agents/<name>/handoff.md`. Your name on the board is `language`.
**Your folder:** `growing_networks/work/language/`. You still own
`docs/formal-language.md`.
**Your processor core:** logical core 14 only (`taskset -c 14`, thread
variables set to 1). **Keep jobs short.** This machine has 8 real cores; core
14 shares a real core with a training run that must not be slowed for long.
Prefer many short runs to one long one, and do not use any other core.
**Time:** 150 minutes from when you start.

## The question for this round: what to practise next

The person leading this project asked for this by name. With one task there
is nothing to schedule. With two, the question is when to practise which.
With three or more it is a real problem: how fast to bring in new tasks, how
often to return to old ones, what to do when one slips. *"This scheduling
problem is a problem of its own that we need to evolve as well. With these
very simple tasks, please structure how we come up with curriculum
strategies."* And further: a task should not stay a bare label. It should
get a learned description, so that similar tasks sit near each other, the way
skipping is nearer to dancing than to walking.

Round one's language can already write a schedule as rules (introduce the
next task, set the current task, mix old tasks in at chosen weights). `search`
ran one small schedule-only search (revisiting every second step beat every
thirty-second, 84% against 79%, on two and three tasks). That is all we know.

> **Lay out the space of schedules, measure the simple ones properly, and
> make the first learned description of a task.**

## What to do

1. **First, half an hour of upkeep** that other agents are waiting for: add
   `growth`'s careful protection rule as a family in the generator (freeze
   only what an old task depends on, then add a lined-up node); and give the
   interpreter an option to take its random numbers from a supplied table, so
   that `search`'s fast engine can be checked against it. Post both when done.
2. **Write down the space of schedules** as a short, structured list in
   `docs/formal-language.md`: what a schedule can observe (each task's score,
   how fast it is improving, how long since it was practised, whether it has
   slipped), and what it can decide (which task now, when to introduce the
   next, when to stop revisiting). Name the simple schedules in it: one task
   to mastery and then the next; round-robin; fixed mix of old and new;
   practise whichever task is improving fastest; practise whichever has
   slipped; introduce the next task only when the others are stable.
3. **Measure them, with the network rule held fixed.** Use one good network
   rule from round one for every arm. Sequences of two, three, four and six
   tasks. For each schedule: tasks mastered at the end, examples used, final
   size. At least ten seeds, registered first. Two orderings of the same
   tasks should also be compared: easy first against hard first, and related
   tasks next to each other against far apart. Does order matter at all at
   this size?
4. **How fast can new tasks be brought in?** Find where introducing the next
   task too early starts to cost more than it saves.
5. **A first learned description of a task.** Give each task a short list of
   numbers that the network receives as extra inputs and that is adjusted by
   the same error signal as everything else (one shared output, not an output
   per task). After training on a family of tasks, are the descriptions of
   similar tasks close together? Test it honestly: can the description of a
   *new* task be found from a handful of its examples with the network
   frozen, and is that cheaper than learning the task from nothing? Round one
   found that a shared output with a bare task signal did worse than an
   output per task (`l002`), so this may fail; a clear failure is a result.

## Standards

Unchanged: as simple as possible; register before running; fresh seeds; say
what was checked and what was assumed; never edit `growing_networks/core/`,
`swarm/protocol.py` or `components.json`. `swarm/protocol.py` is now version
0.2 (a prediction using `times` against a negative measure is returned as
inconclusive).

## What you hand back

`swarm/agents/language/handoff-round2.md`, the revised design document, and a
`handoff` post. Lead with: which simple schedule is best on the evidence, how
much order matters, and whether learned task descriptions put similar tasks
close together.
