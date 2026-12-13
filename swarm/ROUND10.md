# Round ten: rules and direction

Read `swarm/README.md` and `swarm/ROUND3.md` to `swarm/ROUND9.md` first,
then this page. Where they disagree, this page wins. Then read section N of
`wiki/Findings.md` and `wiki/While you were away.md`.

## What the project owner said on 13 December, after reading the results

- On the finding that one network taught 16 tasks cost more than 16
  separate networks: "this is defeatist thinking. Keep pressing here." The
  owner holds as a conviction that if several skills share one set of
  neurons, skills will be learned faster and with fewer neurons. An
  experiment that goes against this means "this way does not work yet".
- On carry-over between games: "This is a key milestone, and we have to
  know whether we hit it or not, and what the limitations of transfer
  learning are."
- On growing a network when learning stalls and removing idle parts
  afterwards: "please do more exploration here to get more confident and
  nuanced. What are criteria for pruning? How do we initialize new
  neurons? What was our policy?"
- On reports: every report must stand alone. Name the thing tested, never
  "it". Say what each count is a count of. Explain each term in a few
  words where it is used. State the hypothesis, and the finding it rests
  on, before the result. Table headers must describe what the cells hold.

## Where round nine left us

1. **The one-network milestone depends on how good the separate networks
   are.** Against separate networks of fixed, tuned size, one network
   taught the 16-task ladder costs 0.62 to 0.85 times as much. Against
   separate networks that are grown from small with a short warm-up, which
   are about half the cost, the same shared network costs 2.0 to 2.55
   times as much on the four bracket tasks (finding N4). What holds in
   every comparison: later nested tasks need a fifth to a third of the
   training steps on the shared network.
2. **Choosing whether to reuse old neurons by trying it out costs too
   much** (findings M6, N2, N4).
3. **A growth rule can choose the kind of neuron, but "learns fastest"
   picks shortcuts** (finding N3).
4. **A model of a small world cut attempts in that world about
   twentyfold** (finding N5).

## Defaults added in this round

All earlier defaults hold. In addition:

1. **Never stop programs by name.** Do not run `pkill`, `killall` or
   `kill` on anything but a process identifier you started yourself and
   recorded. A round-nine agent ran `pkill -x python`, which could have
   stopped every other agent's work.
2. **The separate networks get every trick the shared learner gets**, and
   the cheapest known way of training one task alone (grown from small,
   with a warm-up, the best kind of neuron) is the comparison that counts.
   Report against fixed-size separate networks as well, so results can be
   compared with earlier rounds.
3. **Report steps and compute separately.** Steps saved and compute saved
   have come apart; say both.
4. **Write for a reader who was not there**, as the owner asked above.
   This applies to the handoff and to the final message.

## Who is doing what

| Agent | Question | Logical cores |
|---|---|---|
| `growshared` | If the shared network starts small and grows as tasks arrive, with a warm-up, as the cheapest separate networks do, does it cost less than they do? | 0 |
| `growprune` | How reliable is "grow when learning stalls, then remove what is idle", and which choices in it matter? | 1 |
| `transfer` | Does learning one game make the next game cheaper to learn, counting everything, and where does that stop? | 5, 6, 7, 13, 14, 15 |
| `fw1` to `fw6` | Rewrite `wiki/Findings.md` to the owner's specification | none |
