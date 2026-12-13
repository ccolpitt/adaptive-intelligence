# Adaptive intelligence: the project wiki

This folder is a wiki for people. It explains what the project is doing, what
every term means, and what has been found, in full sentences. It is plain
Markdown with `[[links]]`, so it opens as a vault in Obsidian (open the
`wiki` folder as a vault) and also reads fine on GitHub.

It is kept in the same repository as the code, so a result and its
explanation never drift apart. The coordinator updates it at the end of every
round.

## Coming back after a break? Start here

[[While you were away]] says, newest first, what was asked, what was done,
what happened and what it means, in plain words, with every term explained
on the page. It also lists the decisions that are waiting for the project
owner.

## Start here

1. [[Glossary]]. Every term, in plain words.
2. [[Tasks and skills]]. What the network is asked to learn.
3. [[How a network is taught here]]. The network, growth, freezing, sharing,
   schedules, and how it knows which task it is doing.
4. [[Findings]]. What we now believe, positive and negative, with evidence.

## The milestone the growing-networks stream is aiming at

**Teach N skills to one network with less work than teaching them to N
separate networks, and keep every task right.** The project owner named this
a huge milestone on 2026-12-13.

Where it stands depends on how good the separate networks are, and they
have kept getting better.

| Separate networks used for comparison | One shared network costs | Finding |
|---|---|---|
| Fixed size, tuned per task, ordinary neurons | 0.62 to 0.85 times: reached, on nested tasks | K1, L4, M4 |
| The same, allowed product neurons | about 1: even | M4 |
| Grown from small with a warm-up (the cheapest known) | 2.0 to 2.55 times on the bracket tasks: not reached | N4 |
| Any of these, for tasks that are not nested | 2 to 50 times with weights left open; about even with fresh, protected neurons | L6, M6 |

What holds in every version: on one network, later nested tasks need a
fifth to a third of the training steps. What does not yet hold: each step
costs more, because the shared network is larger and pays for practice on
old tasks. On this ladder the ratio against fixed-size separate networks
fell from 5.7 in round three to about 0.65 in round eight. Each round
reports this ratio. See [[Findings]].

## Then, by interest

- [[Formal definitions]]. The mathematics: the network, loss, gradient,
  work, rules, optimisers, and how to say "where" in a network.
- [[Node vectors and steering]]. The hypothesis that every node should carry
  a vector saying what it is for; how meaning arises in a language model;
  attention.
- [[From skills to language]]. How the vector at a neuron relates to the
  vector of a token in a language model; whether attention and language can
  grow out of this; sparse firing; curiosity; ladders for the senses.
- [[Channels and shared outputs]]. How one fixed set of inputs and outputs
  can serve every skill; curricula for seeing, hearing and physics.

- [[Representations]]. Every way a task has been shown to the network, and
  what each did to the results.
- [[The ladder climb]]. One network taught 16 tasks in order, with a drawing.
- [[The formal language]]. How a teaching recipe is written as data, and the
  question of embeddings.
- [[Theory notes]]. Why the results came out as they did.
- [[Connect Four]]. How strong the policies are, and how to play one.
- [[Experiments]]. Every recorded experiment and its verdict (generated).

## The project in a paragraph

We want a network that keeps learning new tasks, learns each one faster
because of the ones before, keeps what it knows, and stays as small and cheap
as the tasks allow. Two lines of work run side by side. One trains real
policies on games, starting with Connect Four. The other starts from almost
nothing, networks of a few neurons and tasks like "are these two inputs
equal?", and looks for rules that tell a network when to grow, what to
protect and what to practise. The long-term direction is in `docs/vision.md`.

## How the work is done

A swarm of AI agents runs experiments in rounds of about two and a half
hours. Each agent owns one question. Every experiment is written down before
it runs, with a prediction a program can check. A coordinator assigns the
work, re-runs a sample of the results, and writes this wiki. Three rounds
Four rounds were run on 2026-12-12: twenty-six agent runs and more than 130
recorded experiments.

## Other places to look

| For | Where |
|---|---|
| The terse running log of each round | `swarm/STATUS.md` |
| Ideas not yet tested | `python swarm/ideas.py list` |
| Each agent's own closing notes | `swarm/agents/<name>/handoff*.md` |
| Every working part and its version | `docs/components.md` |
| The long-term direction | `docs/vision.md` |

## Does all of this fit in a repository?

For now, yes. The text, the records and the code are a few tens of megabytes.
What does not belong in git is trained weights and resume files, which are
hundreds of megabytes; those stay on the machine and only their records are
committed. If the wiki is later to be searched by many people or agents at
once, it can be published from this folder without changing how it is
written.
