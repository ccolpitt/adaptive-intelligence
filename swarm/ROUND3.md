# Round three: what changed since `swarm/README.md` was written

Read `swarm/README.md` first. Everything there still holds. This page adds
what the first two rounds taught us and what the person asked for on
2026-12-12. Where the two disagree, this page wins.

## What the person asked for

1. **Scalable rules that give one network many skills, with nodes shared
   between skills.** That is the aim of the growing-networks stream.
2. **Push the toy ladder as far as it goes.** Master more tasks.
3. **Master Connect Four, from nothing.** Lean into reinforcement-learning
   methods, whatever it takes.
4. **Then grow a small game's network into a Connect Four network**
   (tic-tac-toe first).
5. **Carry rules across the two streams, both ways.**
6. **How a task is shown to the network matters as much as mastery.** The
   person wants to see the link between representation and results.

## New rules for this round

1. **The machine has 8 real processor cores, each shown as two.** Logical
   cores `i` and `i+8` are the same real core. Use only the logical cores in
   your brief.
2. **Rank on mastery first.** Never add mastery, cost and size into one sum:
   a sum lets a search trade mastery away for smallness (it did, in round
   two). Compare on tasks mastered and kept; among equals, on work; among
   those, on size.
2b. **Never reward mastery alone.** The person ruled this out: it defeats the
   purpose of the exercise. Every score, in a search or in a comparison of
   rules, must carry an incentive to reuse nodes: work, size against the
   smallest known network, carry-over to a related skill, or nodes that serve
   more than one skill. Do not spend compute on a mastery-only arm.
3. **Report work, not just examples** (growing-networks stream). Work is the
   number of connection uses: every question put to the network, **for
   training or only for testing**, costs one use of every connection the
   network has at that moment. Report work to reach mastery, and work per
   answer afterwards (the number of connections). A feeler test is not free.
   Failed attempts count.
4. **Every experiment names its representation**, and where it is cheap, runs
   under two. Put a representation column in every results table.
5. **Several seeds before any ranking.** A ranking made on one seed is mostly
   luck (round two measured agreement of 0.15 with a four-seed ranking).
6. **Ideas go in the idea log, the one central place.** Nobody is obliged
   to add an idea. But if you write an idea down at all, write it there, with
   `python swarm/ideas.py add ...` (see the top of `swarm/ideas.py`), and not
   only in your handoff. Read `python swarm/ideas.py list` before choosing
   what to do, and `claim` what you take. Do not merge, drop or rank other
   agents' ideas: the coordinator grooms the list.
7. **Say when a rule from the other stream was tried, and whether it held.**
8. **Write for a reader who was not there.** The person reads the reports,
   and said plainly that short, clipped notes full of private terms are not
   readable. In every finding, handoff and final reply: use full sentences;
   say what you did and why before you give a number; say what the number
   means; and never use a term (a rule's name, "wall one", "rethink", a code
   name for a representation) without saying in a few words what it is, or
   pointing to `wiki/Glossary.md`. If you coin a new term, add it to your
   handoff with its meaning so the coordinator can add it to the glossary.

## What is already known (do not rediscover it)

`swarm/STATUS.md` has all of it. The parts that matter most:

- A related new skill is learned about twenty times faster when it may read
  a node the network already has. An unrelated one saves nothing.
- Freezing what an old skill depends on keeps it perfectly. Finding what it
  depends on takes one pass (the size of each connection's pull).
- Four skills fit in three shared nodes. A "rethink" rule gets there but
  costs up to 121 times the examples.
- Going back only to a task that has slipped is the cheapest good schedule,
  **but its feeler tests were counted as free**.
- **Wall one:** the growth rule sticks with exactly one question wrong and a
  flat output on half of a random set of small tasks.
- **Wall two:** expressions with brackets need a step rule that gives each
  connection its own step size (128 hidden nodes mastered them); plain
  training never does.
- One output node per task beat a shared output with a task signal.
- Connect Four: the champion scores 0.705 on the 14 standard openings and
  0.600 on 120 fresh ones. A correct 200-position search lifts it to 0.815.
  A training cycle is 2.6 times faster with two exact settings. Random
  opening moves gave no clear gain (0.409 against 0.378 after 18 cycles,
  below the 0.06 bar).

## A theme from the person: one small rule, applied everywhere

> Is there a way to apply convolution-type operations, but one level up, over
> the network itself? The network is the signal, and the basic operations
> are the kernel.

Read it this way. A convolution is one small pattern-detector slid across
every position of a picture. Here, the "picture" is the network: its nodes,
connections, strengths and what each is doing. The "kernel" is one small
rule that looks at a node or connection and its neighbours, and answers with
basic operations (add, remove, strengthen, freeze). The same rule is applied
at every place in the network. A rule like that has a fixed, small size
however large the network grows, which is what "scalable" would mean. It is
filed as a theme in the idea log. If your work touches it, say so.

## Words, fixed by the person on 2026-12-12

- **Skill:** a family of related tasks (logic on two true-or-false inputs;
  arithmetic on small numbers). **Task:** one member of the family ("A and
  B"). **Question:** one set of inputs with its right answer. Do not call a
  single task a skill.
- A task is **learned** when every question is right. **Mastery** belongs to
  a skill: how well the network does across the family, including tasks it
  was not trained on.
- Say **activation function**, not squashing function.
