# Handoff, round two: growth

Started 2026-12-12 03:05 UTC, written 04:55 UTC. Nothing is running. Code is in `growing_networks/work/growth/` (round one's files untouched except that `share.py` and its helpers are new). Every result is a registered experiment, ids `gr011` to `gr019`, in `growing_networks/records/experiments.jsonl`; raw numbers in `gr0NN_results.json` next to each script. I did not touch any file outside my two folders.

## The answer to the question in the box

**Yes. One rule protects old skills and lets them share nodes, and it reaches the proven three-node size for four skills.** It is not cheap.

> WHEN the newest skill stalls (error flat for the usual window and the gradient not rising) and the network cannot or should not grow, DO set plasticity to 1 everywhere and train every skill so far together at rate 0.2, with no new node, for up to 8,000 to 12,000 steps. If that fails, undo it and add a node.

Four skills (same_ab, same_bc, same_ac, parity3), proven smallest network 3 hidden nodes and 31 connections:

| Rule | Skills kept (20 seeds) | Hidden nodes | Connections (nonzero) | Examples, median |
|---|---|---|---|---|
| One skill at a time: plain, freeze-and-read, graded freezing, one-pass pull | 20/20 all four | 4 (20/20 seeds) | 46 (40) | 3,368 |
| Keep apart | 20/20 | 4 | 40 (28) | 3,368 |
| Plain, then remove idle nodes and connections jointly | 20/20 | 3 on 1/20, else 4 | 22 | 482,672 |
| Plain, then merge near-identical nodes | 20/20 | 4 (no pair correlates above 0.9; 0 merges) | 46 | 3,368 |
| All four together from the start, with growth | 0/20 mastered | 6 | 69 | 160,000 |
| Cap of 3, freeze-and-read, nothing else | 0/20 | 3 | 36 | 42,520 |
| Cap of 3, unfreeze the least depended-on node, revisit only its skills | 0/20 (kept 0.964) | 3 | 36 | 82,520 |
| **Cap of 3, rethink jointly when stalled on the full network** (`cap_rethink`) | **20/20** | **3 (20/20)** | **36 (36)** | **109,524** |
| Same without freezing while there is room | 20/20 | 3 | 36 | 106,644 |
| **No cap, rethink before growing** (gr016, 10 seeds, budget 8,000) | 9/10 | 3 on 9/10, 6 on 1 | 36 | 408,532 |
| Cap 3, the four skills in a random order per seed (gr017) | 19/20 | 3 on 20/20 | 36 | 107,876 |

Source: gr012 (seeds 1000-1019), gr016 (1400-1409), gr017 (1500-1519). The rethink network has 5 more connections than the proven one (36 against 31); the proven count is for on/off nodes and was built with minimum support, so I cannot say 31 is reachable by gradient.

What the rethink costs: 32 times the examples of one-skill-at-a-time (109,524 against 3,368), and 121 times when it does not know the cap (most of that is rethinks at skills 2 and 3 that cannot succeed). Training the whole thing at rate 0.2 is what matters: from the same warm start, at rate 0.1 16/20 reach 3 nodes (median 7,146 steps), at 0.2 19/20 (4,537), at 0.3 3/20 (probe, 20 seeds, unregistered).

What sharing buys afterwards (gr018, 8 random three-input functions that need one node, 10 seeds each, as a fifth skill):

| Network | Fifth skill mastered, all five kept | Hidden nodes | Examples for the fifth, median |
|---|---|---|---|
| Rethink network (3 nodes) | 79/80 | 3 | 84 |
| Freeze-and-read (4 nodes) | 80/80 | 4 | 32 |
| Keep apart | 31/80 | 6 on the rest | 40,000 (failing) |
| From scratch alone | 30/80 | 6 on the rest | 40,000 (failing) |

## The other questions of the brief

**1. The slip (gr011, 20 seeds 900-919).** The slip was almost all of round one's "damage from plain training". With the target rebuilt before the node is aligned, plain training keeps the old skill at 1.000 in all six pairs of gr003 (it was 0.83 to 0.86 in three of them). Over five skills in a row, mean kept goes from 0.931 (worst seed 0.80) to 0.989 (worst 0.956): about 84% of the loss was the slip. Round one's comparison of freezing against plain therefore overstated freezing. The fixed trainer is `ma2.py`; `ma.py` is unchanged so gr003 and gr008 still reproduce.

**2. Does protection still matter?** Yes over longer sequences (gr013, 20 seeds 1100-1119, six of seven three-input skills in random order): plain keeps mean 0.990, worst seed 0.75, all six on 17/20; freeze-and-read, graded freezing, one-pass pull and keep-apart keep 1.000 on 20/20. Protection costs sharing: 3.70 hidden nodes against 3.45 for plain. On the four-skill set alone plain loses nothing (gr012), which is why gr012's verdict is "refuted": I predicted plain would lose some.
*Graded* freezing (plasticity = 1 minus the silencing drop) gave the same numbers as all-or-nothing freezing in every test; no case separated them.

**3. Carry-over as a number (gr014, 20 seeds 1200-1219; six related pairs, six unrelated).** Related later skill: 5.3 steps (about 42 examples) with plain or freeze-and-read, 113.7 steps (about 910) from scratch or with keep-apart: 21 times fewer, no new node, old skill kept. Unrelated later skill: 105 steps in every arm, no saving, one new node. Keep-apart shows exactly zero saving, as expected. Caveat: about 100 of every 105 steps is the wait before a node is added, so the saving is "a node is already there". The fifth-skill table above is the stronger evidence: after four skills nearly any one-node function is readable.

**4. One-pass pull instead of silencing (gr013).** Identical node sets at all 97 skill starts (recall 1.000, precision 1.000), with a threshold of 5% of the largest. One backward pass per old skill against one pass per node. Use it. Not tested: networks with many more nodes than skills, where silencing and pull might differ.

**5. Four inputs (gr015, 20 seeds 1300-1319).** The wait and the candidate search hold for the equality-type skills: and4 and or4 get no node (20/20, 15 steps), same_ab, both_pairs_equal and and_or of pairs get exactly one node on 20/20 (106, 114, 190 steps); 96 candidates instead of 24 change nothing. Four skills in a row (same_ab, same_cd, both_pairs_equal, same_ac): 3 nodes, all kept, both_pairs_equal learned in 11 steps by reading the two earlier nodes (114 alone). **Failure:** four-input parity alone is mastered 0/20 (one question of 16 wrong, output flat, gradient 0.0003, 6 nodes = cap). Weakening every connection by 0.3% per step masters it 20/20 (median 3,282 steps) but still with 6 nodes.

## Findings that change the picture

- **The proven three-node yardstick for shared networks is a bound on on/off nodes, not on what gradient finds.** In a probe (not registered, seeds 0-9), the three equality skills fit in 2 hidden nodes on 4/10 seeds by rethinking; four skills in 2 nodes on 0/8. Worth a registered check, and worth telling `tasks`.
- **The grow rule fails on whole functions, not on unlucky seeds** (gr019, 12 random one-node three-input functions, 120 runs per arm, seeds 1700-1709): 6 of 12 are never mastered on any seed (6 nodes, one question wrong, flat), the other 6 on every seed with exactly one node. Weakening connections raises mastery to 0.90 but the failing functions still end with 6 nodes; a lower rate changes nothing. Probes: choosing the new node by its error after a short fit (6 or 24 candidates, 60 steps) and training candidates longer or harder (400 to 1,500 steps, rates 0.5 and 2.0) fixed none of the six. Round one's five tasks are on the working side of this. This is the weakest part of the whole stream and limits how far every number above generalises.
- Joint training from the start with growth fails (0/20): the same "one question wrong, output flat" plateau.

## What I assumed and what I verified

Assumed: one output node per skill; new nodes wired to every output at weight 0 and to the active outputs at ±0.1; tanh nodes; +1/−1 signs; complete question lists (no sampling); rate 0.5 unless stated; stall test as in round one (100-step window, gradient not rising 5% over 50 steps). The "examples" count is steps times questions times skills trained, including failed rethinks and removal trials.

Verified: each experiment had a prediction in the registry before its run, a control arm, 10 to 20 fresh seeds (900-1719, none reused), verdict from `protocol.judge`. Verdicts: gr011, gr013, gr014, gr015, gr016, gr017 supported; gr012, gr018, gr019 refuted (gr012 only because plain lost nothing; gr018 because I predicted the rethink network would cost over ten times scratch when scratch mostly fails; gr019 on node count and on the lower-rate arm).
Not blind: the predictions of gr012 to gr019 were written after pilots on seeds 0-9 or after the earlier experiments, so their thresholds were informed. gr011's dry run used the registered seeds before the registered run (deterministic, same numbers). gr016 used 10 seeds, the minimum.
Not rechecked: the proven 3-node and 31-connection figures (tasks agent's `verify_multi.py`).

## What I would do next, in order

1. **Cheaper rethink.** Cost is the weak point (32 to 121 times). The error curve does not tell a doomed rethink from a working one in the first 4,000 steps (probe: 0.5012 at step 4,000 in both cases), so a different signal is needed, or a rethink restricted to the nodes whose skills conflict. Rethinks at skills 2 and 3 are futile by construction; a cheap test of "can this many nodes hold all of them" would remove most of the 121 times.
2. **Fix the plateau.** One failure (one question wrong, output flat) explains four-input parity, joint growth, the six failing functions of gr019 and the one failed rethink in 10. A rule for it that does not add nodes is worth more than any other open item. Ideas not yet tried: raise the output node's incoming strengths together; replace the output's slope by a constant when saturated; a node whose job is the single wrong question.
3. Ask `tasks` for the analog (in-between values) smallest shared network, since 2 nodes hold three equality skills.
4. Put the rethink rule and the one-pass pull into the strategy language and let `search` compare them with freeze-and-read on cost and nodes together.
5. A proposal for `core/`: none needed. A proposal for the verdict calculator: none new.

## Files

`ma2.py` (fixed trainer), `share.py` (all arms: plain, freeze, graded, pull, keep-apart, prune, merge, cap, rethink, rethink-first, decay), `share2.py` (pairs), `share4.py` (four-input tasks), `gr011_slip.py` to `gr019_saturation.py` (registered), `probe*.py`, `pilot*.py`, `dbg*.py` (unregistered pilots and probes; numbers quoted from them above are marked "probe"). Reading is in `swarm/agents/growth/reading-round2.md` (all from memory).
