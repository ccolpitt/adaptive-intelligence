# 20261214 Brief, round eleven: `sources`

**Read first:** `swarm/ROUND11.md`; the opening of `wiki/Findings.md`
down to the index; then these findings in full: C2, O2, M2, K5, L2, K3,
E1, K1, N4, O1, L6, M6, M7, J6, M5, O3, N5, K2, M1.
**Your name on the board:** `sources`. You run no experiments and need no
processor core. You need the web: use whatever web search and web fetch
tools you have. **Time:** 120 minutes.

## Background

The project owner wants to share a document about this work, and has
started asking what is already known: "Are product neurons something that
exists in the literature? A multi-layer perceptron, I thought, did not
have multiply blocks. Let me know." The coordinator answered from memory
and said so. Before anything is shared, each of our main results needs to
be set beside published work, with real references, so that we claim only
what is ours to claim and use the names the field uses.

## The task

> **For each topic below, find what has been published, say in plain
> words how our result relates to it, and give references that a reader
> can open.**

## The topics

| # | Our result | Findings | What to look for |
|---|---|---|---|
| 1 | A network that adds a neuron when learning stalls, and removes what it does not need, ends at the smallest network | C2, O2 | Growing networks (cascade-correlation and what followed), pruning, methods that both grow and prune |
| 2 | A small network grown from one neuron answers unseen questions; a network with room memorises; long training after fitting helped only slowly | M2, L1, M1 | Why small or regularised networks generalise; delayed generalisation on arithmetic tasks ("grokking"); weight decay |
| 3 | Neurons that multiply halve the network on arithmetic tasks; a group of neurons whose outputs add to one answers selection questions never seen | K5, L2, N3 | Units that multiply (sigma-pi, product units, pi-sigma, higher-order and quadratic neurons, arithmetic units), gating, attention, and searches over kinds of unit |
| 4 | A learner that picks its own next task by where it is improving fastest; going back only to tasks that have slipped | K3, E1 | Choosing tasks by learning progress, self-paced and automatic curricula, replay and rehearsal schedules |
| 5 | Teaching tasks one after another to one network: keeping old tasks; open weights against locking; one network cheaper than separate ones only for nested tasks | K1, N4, O1, L6, M6, M7 | Continual or lifelong learning: forgetting, rehearsal, methods that protect weights, methods that add capacity per task, forward transfer and how it is measured |
| 6 | A quick test of whether a new task should share existing neurons | O1, M6 | Measures of how related two tasks are, deciding when to share in multi-task learning |
| 7 | Tasks never trained on answered from a structured instruction; a switch with a cost that finds which inputs to ignore; combinations never shown | J6, M5, L3 | Zero-shot learning from task descriptions, compositional generalisation, learned masks and gates |
| 8 | Transfer between board games when the winning rule is shared and not when it changes | O3 | Transfer in game-playing networks, networks that play several games or board sizes |
| 9 | A learned model of a small world cut attempts about twentyfold, at a large cost in computation | N5 | Model-based reinforcement learning, planning in a learned model, sample efficiency |
| 10 | Digit symbols' learned vectors line up in order of value; next-symbol prediction on arithmetic | K2, M1 | Number representations in word and token embeddings, arithmetic in small sequence models |
| 11 | The owner's rule that nothing reaches into the network from outside, and the aim of a mixture of experts that arises without design | L5 | Mixtures of experts, conditional computation, modular networks whose modules emerge |

## How to work

1. For each topic, search, open the sources, and read enough of each to
   be sure what it shows. Prefer the original paper and one good survey.
2. **Never give a reference you have not opened in this session.** For
   each reference give: authors, year, title, where it appeared, and a
   link that works. If you could not open a source that you believe
   exists, list it separately as "not checked".
3. For each topic write:
   - **What is known**, in three to six plain sentences, with the names
     the field uses.
   - **How our result relates**: one of "already known", "known in
     another form", "a small-scale confirmation of a known result",
     "possibly new, and here is the nearest published work", or "goes
     against published work, and here is where". Give the reason in two
     or three sentences. Be strict: assume a result is known until you
     have looked hard and failed to find it.
   - **What we should call it** when we write about it.
   - **What we should read next**, at most three items.
4. Explain every technical word where you use it. Write for a reader who
   knows what a neural network is and nothing about this project.

## What to hand back

- `docs/related-work-draft.md`, with the date in its title as `YYYYMMDD`:
  a short opening that says what the document is for, then the eleven
  topics in the form above, then the full list of references, then the
  list of sources not checked.
- `swarm/agents/sources/note.md`: which of our claims you think should be
  reworded or dropped before anything is shared, most important first.
- A post on the board when you finish
  (`.venv/bin/python swarm/protocol.py`; read its help first).

You may create exactly those two files and no others. Do not edit any
existing file. Your final message must say in plain sentences which of
our results appear to be already known, which may be new, and how many
references you opened.
