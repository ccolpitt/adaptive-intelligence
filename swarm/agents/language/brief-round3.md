# Brief, round three: `language` (the protocol for applying the operations)

**Read `swarm/README.md`, then `swarm/ROUND3.md`, then `swarm/STATUS.md`,**
then `swarm/agents/language/handoff.md` and `handoff-round2.md`, and
`docs/formal-language.md`. Your name on the board is `language`. You still
own `docs/formal-language.md`. Build on the files in
`growing_networks/work/language/`; do not overwrite results.
**Your processor core:** logical 13 only. Keep jobs short.
**Time:** 150 minutes.

## The goal

The person's words: *strategies, or algorithms to apply the primitive rules,
and including the protocol of how we define the application of the
primitives.* The language decides what any agent can even try. Two rounds
showed what it cannot say, and each gap is now blocking an experiment.

## What to do, in order

1. **First 30 minutes: load the backlog into the idea log.**
   `swarm/ideas.py` is new and nearly empty. Read every handoff in
   `swarm/agents/*/handoff*.md` and add each untested idea (about sixty) with
   `python swarm/ideas.py add ...`: one plain sentence, the handoff and
   finding or experiment it came from, a cost guess, the stream. Add them as
   you find them. Do not merge duplicates or rank: the coordinator does that.
   The whole swarm reads this list, so do it first and post when it is done.
2. **Make work the unit of cost in the interpreter.** Every pass over a
   task's questions, for training **or for testing**, costs one use of every
   connection the network has at that moment. Report work to mastery and work
   per answer. Then settle the open caveat from round two: with feeler tests
   paid for, is "go back only to a task that has slipped" still the cheapest
   good schedule? How often should a schedule look? Rerun that comparison
   with a network rule that protects old skills as well, which was the other
   caveat.
3. **Let a strategy carry memory.** A strategy cannot yet keep a number per
   connection from one step to the next. That is why the step rule that
   mastered the bracket tasks (a per-connection step size built from running
   averages) cannot be written, nor can momentum. Add it in the smallest form
   that works, show the per-connection step rule written as data, and show it
   reproduces `tasks`' bracket result on at least one size.
4. **Let a rule be local.** The person's theme (bottom of `swarm/ROUND3.md`):
   one small rule that looks at one node or connection and its neighbours and
   answers with basic operations, applied at every place in the network. Give
   the language a way to write that: what a local rule may observe (the
   activity at each end of a connection, the pull on it, its age, how much
   each task depends on the node), how "apply everywhere" is said, and what
   it costs. Write gradient descent's own update and one rule that uses no
   error signal as examples. Tell `search`, who will search over such rules,
   as soon as it runs.
5. **Bring the schedule code inside the interpreter.** Round two's schedule
   experiments ran in separate code that was never checked against it. Add
   the three observations it needed and show the two agree.
6. Revise `docs/formal-language.md` to the next version, in plain words, with
   a worked example for every new construct, and an honest list of what still
   cannot be said.

## Standards

As simple as possible: a construct nobody uses is a cost. Register every
measurement before it runs; fresh seeds; say what was checked and what was
assumed; never edit `growing_networks/core/`, `swarm/protocol.py`,
`swarm/ideas.py` or `components.json`.

## What you hand back

`swarm/agents/language/handoff-round3.md`, and the revised design. Lead with:
is the slipped-task schedule still best once looking costs something; and
what the language can now say that it could not.
