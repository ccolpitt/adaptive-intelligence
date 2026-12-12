# Round four: rules and direction

Read `swarm/README.md` first, then `swarm/ROUND3.md`, then this page. Where
they disagree, this page wins. Then read the three wiki pages that define
this round: `wiki/Formal definitions.md`, `wiki/Node vectors and steering.md`
and `wiki/Channels and shared outputs.md`.

## What the person asked for on 2026-12-12

1. **One fixed set of inputs and outputs for every skill.** No new answer
   nodes per task. Information enters through typed channels.
2. **A vector at every node saying what the node is for**, used to decide
   where the network grows, what it protects and what it switches on.
3. **Specialised regions that arise on their own**, with only part of the
   network firing for any one task.
4. **Open weights with review, tested fairly against freezing.** The person
   expects open weights to win and wants the evidence to decide.
5. **Everything formal and self-consistent**: observations, operations,
   rules, optimisers, strategies, and how to say "where" in a network.
6. **Connect Four:** stop training it for its own sake. Use it. Grow a small
   game's network into it, and give it a different view of the board.
7. **Reports a person can read.**

## Words (fixed)

- A **skill** is a family of related tasks. A **task** is one member, with a
  complete list of questions. A **question** is one input with its answer.
- A task is **learned** when its accuracy is 1. **Mastery** belongs to a
  skill: mean accuracy on tasks of the skill that were held back.
- Use the standard names in `wiki/Formal definitions.md`: loss, accuracy,
  gradient, ablation effect, attribution, activation function, rule state.
  Do not write "pull", "score", "squashing function", or "memory" for rule
  state.

## Defaults for every growing-networks experiment

1. **Loss:** cross-entropy (the loss whose correction does not fade when an
   output is confidently wrong). Squared error only as a named control.
2. **Codes centred on zero** (+1 and -1), unless the representation is the
   thing under test.
3. **Rank on accuracy first, then on work.** Never on accuracy alone, and
   never on a single sum of the two.
4. **Work** is compute and memory, as defined in section 4 of
   `wiki/Formal definitions.md`: compute counts the multiplications and
   additions actually performed (a node that is switched off costs
   nothing); memory counts stored numbers. Report both, and the combined
   figure against your control arm (0.6 compute, 0.4 memory).
5. **At least ten runs with different random seeds** for a headline, fresh
   seeds for each experiment, settings chosen on other seeds.
6. **Name the representation**, and run two where it is cheap.
7. **Register before running** (`swarm/protocol.py`), with a prediction a
   program can check. State what result would refute your idea.
8. **Hidden nodes may read hidden nodes.** The single hidden layer of rounds
   one to three was a habit, not a rule. Any node may connect to any later
   node.

## How to report (the person could not read round three's reports)

Every finding on the board, every handoff and your final reply must be
readable by someone who was not there.

- Full sentences. Say **what you did and why**, then **the result**, then
  **what it means**, then **what should happen next**.
- Say what every number counts ("19 of 20 runs", not "19/20 seeds").
- Do not use a name you invented without saying what it is. If you need a
  new term, define it in your handoff so it can go in the glossary.
- Say what you checked and what you assumed. Say how sure you are.
- Give the exact command that reproduces each headline number.

## Git

- Agents in the main folder: do not commit. The coordinator commits and
  pushes after checking.
- Agents in their own working copy: commit there, on your own branch, as
  often as you like. Never commit weights or resume files (`*.pt`,
  `*.ckpt`). Do not push.
- The main branch of this work is now `research`.

## The machine

Eight real processor cores, each shown as two. One Connect Four training run
is using three of them. Use only the logical cores in your brief, one thread
per process, and keep your folder small. No new machines, no paid services,
no new packages.

## Ideas

Any idea you write down goes in the idea log: `python swarm/ideas.py add`.
Read `python swarm/ideas.py list` first and `claim` what you take. The
coordinator merges and ranks.
