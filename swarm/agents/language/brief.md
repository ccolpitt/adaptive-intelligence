# Brief: `language` (Stream B, growing networks)

**Read `swarm/README.md` first.** Your name on the board is `language`.
**Your folder:** `growing_networks/work/language/`. You also own
`docs/formal-language.md` and may edit it directly.
**Your processor core:** 11 (`taskset -c 11`, thread variables set to 1).
**Time:** 150 minutes from when you start.

## Why this work matters

The person leading this project said that a hypothesis in loose English cannot
be shown to have been tested, and that designing a formal system for the
network, the operations on it, and the operations one *should* apply to master
a task is worth days of careful thought. `docs/formal-language.md` is a first
design, written in an hour. Make it real. The test of the language: anything
an agent wants to try can be written in it, and anything written in it runs
with no further explanation.

## What to do

1. **Build the interpreter.** A program that takes a strategy written as data
   (section 5 of the design) and runs it on the core network
   (`growing_networks/core/network.py`), using only the ten basic operations
   and only the listed observations.
2. **Prove it against a known result.** Write the two arms of experiment
   `g000-grow-when-stuck` as strategies in the language. Run them on the same
   seeds. They must reproduce that experiment's numbers exactly (steps to
   mastery, hidden nodes, connections, for every task and seed). If they do
   not, find out why; the difference is either a flaw in the language or an
   unstated assumption in the Python, and both are worth knowing.
3. **Trace and replay.** Every run produces the list of operations applied.
   Replaying that list on the starting network must give the identical final
   network. Make this a test.
4. **A generator of random valid strategies.** The agent named `search` needs
   to produce strategies by the hundred thousand. Give it a function that
   draws a valid strategy from the grammar, given a seed and a size limit.
   State how many distinct strategies the grammar contains at each size. The
   design question that matters most: what is the *smallest* grammar that
   still contains the rules worth finding?
5. **Settle the open questions** in section 7 of the design that you can,
   with reasons. At least: what a step costs and how the budget is counted;
   how a schedule over several tasks is written; how several tasks share one
   network (an output per task, or a signal saying which task is asked).
6. **Take in what the others need.** Read the board. When `growth`, `search`
   or `tasks` describe a rule or a task setup, check whether your language can
   express it. Each thing it cannot express is a finding; post it and extend
   the language.
7. **Revise `docs/formal-language.md`** to version 0.2, in plain words, with
   every construct shown by a worked example. Keep the no-code-names rule:
   call things what they are.

## Standards

- As simple as possible. A language with twenty constructs that nobody uses
  is worse than one with six that cover everything tried so far.
- Use published work for ideas (how others have written network-changing
  rules and learning rules as data: the genome encodings used when evolving
  network shapes, and the searches over learning rules), and record what you
  read in `reading.md`.
- Register the reproduction (step 2) as an experiment with a checkable
  prediction: "the interpreted strategies give identical numbers".

## What you hand back

`handoff.md`, the interpreter with tests, the generator, the revised design,
and a list of what the language still cannot say.
