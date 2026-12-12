# Handoff, round three: `tasks` (started 10:28 UTC, written about 12:10 UTC; core 14; nothing is running)

## Headline

**One network climbed all 16 rungs with every earlier rung kept: copy, not, and, or, same, different, three-term true-or-false, equal, less, one more, add, calc (operator in the question), and the bracket bridge B1, B2, B3, B4. 3 of 3 seeds, in each of three ways of showing numbers.** (t014, seeds 10, 11, 12; each rung mastered exactly, every earlier rung re-scored after each rung.) The rule: grow when stalled with a lined-up new node; freeze everything taught before while the new rung's answer nodes read all existing hidden nodes; Adam (a step size per connection); a separate set of answer nodes per rung. It did not stop. I could not find the rung where it stops; the one unprotected climb does stop (below).

It is **not cheap in work**: the one network costs 4 to 6 times the connection uses of 16 separate networks, because every training pass pays for all frozen connections.

| Rung | One node per value (onehot) | One node carrying the size (magnitude) | Binary digits |
|---|---|---|---|
| copy, not, and, or | 0 nodes, mastered, kept | same | same |
| same, different | 1 node (different: 0 new) | same | same |
| three-term expression | 0 new nodes | 0 | 0 |
| equal / less / one more | new nodes 3 / 0 / 2 | 2 / 0 / 1 | 2 / 0 / 3 |
| add | 1 new | **6** | 1 |
| calc | 9 new (13 to 19 alone) | 13 | 13 |
| B1 | **0 new, 153 steps** (alone: 6 nodes, 2,816 steps) | 0 new, 2,224 steps (alone 4,114) | **0 new, 113 steps** (alone 2,427) |
| B2 / B3 / B4 | 42 / 94 / 63 | 63 / **205 / 205** | 42 / 94 / 63 |
| Total hidden nodes, one network | **216** (separate: 301) | **497** (separate: 433) | **220** (separate: 285) |
| Total connections | 10,591 | 18,273 | 9,861 |
| Total work, climb / separate | 6.3e10 / 1.1e10 | 1.1e11 / 1.7e10 | 5.1e10 / 9.1e9 |
| Rungs kept | 16 of 16 | 16 of 16 | 16 of 16 |

Medians of three seeds; full per-rung table (new nodes, steps, work, climb against separate) in `growing_networks/work/tasks/t014_table.txt`; which representation was best per rung in `t014_best_by_rung.txt`. Work = connection uses; every training pass of every question costs every connection the network has then. The stability checks of frozen rungs are verification only and are NOT in the work figure (nothing can change a frozen rung; they were all 1.0).

## Representation against results (the table the person asked for)

- **Cheapest in work, per rung from `equal` upward:** binary on equal, add, calc, B1, B2, B3, B4; the size node on less and one more (a single input node makes an order question linear). One node per value is never cheapest in work but is **smallest in nodes** from add upward (B3 94 nodes against 205 for the size node, B4 63 against 205).
- **Smallest network:** one node per value and binary tie (216 and 220 hidden nodes against 497 for the size node). The size node is the *largest* network on the brackets and on add (6 new nodes against 1): a quantity on one node makes "which operator, which brackets" harder to read off.
- **Most carried over (steps in the climb against steps alone):** only B1 shows a large carry-over: 0.05 of the steps for onehot and binary (153 against 2,816; 113 against 2,427), 0.54 for the size node. Everywhere else the ratio is 0.8 to 1.1: no saving. B2 to B4 after earlier bracket rungs: ratio 0.8 to 1.1, the same as t009 found with a plain network. **Reading earlier nodes does not make the next bracket rung cheaper; what it saves is where the new rung's questions are a smaller case of an old rung's (B1 inside calc).**
- On the stones game (below), the same split shows up much harder: one node per pile size or binary digits learn from game results in 20 to 80 updates; one node holding the pile size does not in 6,000 updates, yet it is learned with right-move labels in 700 to 1,300 updates.

## Where the climb stops (step 3)

With freezing it does not stop in 16 rungs. Without freezing (nothing frozen; go back only to a rung that slips) it stops, and where it stops depends on the seed:
- t016 (rungs copy to less; 5 seeds; 3 representations): the plain climb fails at `less` on 2 of 5 (onehot), 0 of 5 (size node), 1 of 5 (binary): `less` is learned, `equal` falls to 0.95 to 0.97 (two or three of 64 questions wrong) and is not restored in 6,000 steps; the growth rule keeps adding nodes (up to 208) in the restore. That is the "one question wrong" wall inside a climb. Not room (208 nodes), not representation (size node never fails), it is forgetting plus a restore rule that does not converge. Slower steps (0.003) fixed all but 1 of 15 (my board post said 13 of 15; the right count is 14 of 15). Freezing: 15 of 15. No growth while restoring: no better (it fails on the same seeds). My prediction that plain fails on every seed was refuted.
- t017 (whole ladder, onehot, seeds 20, 21, 22): plain kept 10, 8 and 11 rungs (stopped at add, less, calc), ending with 642 to 953 hidden nodes and 6 to 15 times the work of the freeze arm. **The freeze arm, run with a cap of 3,000 steps on rungs under 100 questions, also failed `calc` on 2 of 3 seeds** (calc needs 2,500 to 4,600 steps; t014's cap was 6,000). So t017's "freeze keeps all 16" prediction was refuted by my own step cap, not by the rule. Verdict recorded: refuted.
So the answer to "room, rule, forgetting or representation": for the climb as I built it the stop is forgetting plus the restoring rule; the change that passes the rung is freezing (or, on this evidence, a smaller step). I did not test which of the two is cheaper in work on the full ladder.

## The first rung with state and actions (step 4)

**Stones game.** A pile of 1 to 12 stones; two players take turns, each takes 1 or 2 (1 only when one is left); whoever takes the last stone wins. The agent starts; the opponent plays perfectly where it can (leaves a multiple of three, takes all if it can) and picks at random when everything loses. From a pile that is a multiple of three the agent loses whatever it does; from any other it wins exactly when it takes (pile mod 3) at every one of its turns, up to four decisions in a game from 10, and an early mistake cannot be repaired. The agent sees only the win or the loss at the end. **Exact yardstick:** the chance of winning from every start is computed by dynamic programming for the network's greedy move; mastery = chance 1 from every start that is not a multiple of three. Learned by REINFORCE (batch of 64 games, Adam 0.02, 8 hidden nodes, direct links also). Work counts every decision and every 12-pile check.
- Pile shown as one node per size, or as 4 binary digits: mastered 5 of 5 seeds in 20 to 80 updates (1,280 to 5,120 games), with the move shown as two answer nodes or as one number (sigmoid = chance of taking 2). One node per size: 20 to 40 updates; binary: 40 to 80.
- Pile shown as ONE node holding the size: 0 of 5 in 6,000 updates (384,000 games), moves as nodes or as a number. With the right move told at every pile (control) the same network masters it in 700 to 1,300 updates (pilot seeds 100, 101, 8 and 32 hidden nodes; the registered control `sup_magnitude` also passed on its 5 seeds).
- t015, seeds 10 to 14, verdict supported (all seven predictions held). Files: `r3_stones.py`, `r3_stones_sup.py`, `t015_stones.py`, `t015_results.json`. Not done: reading the `bridge` agent's tic-tac-toe board posts to match the interface (I did not get to it); growing the network from the stones game to anything else.

## What I verified and what I assumed

Verified by running: every mastery is exact (every question's every answer node has the right sign) and each rung of the finished network was re-scored by a separate pass after the climb (`all_kept`). Not verified: I did **not** convert these networks to a core `Network` and score them with the protected evaluator this round (my own numpy check only; in earlier rounds the converter `fastnet.to_core` matched the core to 9e-16 but this new class is a different file, `r3_climb.py`). The stones-game win probability is my dynamic program, not a core evaluator. Work counts every existing connection (including frozen ones and the answer nodes of other rungs) per question per training pass; backward passes are not counted extra. Assumed: three seeds per climb (t014, t017) and five per t015/t016 are enough for the pattern but not for fine rankings (the round-two lesson). The rungs' answer sets: bridge rungs use all 486 or 432 questions for training (no held-back set this round). Pruning each rung's own connections after mastery (tried on one pilot seed, not registered) cut only about 20% of connections (B2 2,837 to 2,225) at the cost of tests; not worth more.

## Registered this round

t014 refuted (supported: all rungs kept in all three; the one network is smaller for onehot and binary; refuted: size-node network smaller; B1 work under 0.2 of separate network: only 0.33 for onehot, 0.30 binary, 3.2 for size node; work total not smaller), t015 supported, t016 refuted, t017 refuted. All in `growing_networks/records/experiments.jsonl`.

## What should happen next

1. Make the climb cheap in work (idea i071): the new rung's answer nodes should read only the few old nodes that matter (pull-size selection), and nodes no later rung reads should be dropped; then re-measure the 4 to 6 times. Work is the incentive the person ruled in; this is where the climb loses.
2. Score the climb networks with the core evaluator (convert like `fastnet.to_core`).
3. B5 (2,160 questions): one pilot with a 60,000-step cap ran 25 minutes on one seed without finishing and was stopped; needs a faster trainer or a longer budget.
4. Smallest bracket network (step 5): not started. Ideas filed: mixed number code (i072), a periodic helper node for the stones pile (i073), mod-3 to mod-4 carry-over in games (i074).
5. Match the pile/move interface to `bridge`'s tic-tac-toe, then grow the stones network into it.

## Files

Everything is in `growing_networks/work/tasks/`: `r3_climb.py` (the climbing network: ladder with 17 rungs, three representations, growth, freezing, plain revisit, pruning), `r3_variants.py`, `r3_stones.py`, `r3_stones_sup.py`, `t014_one_network_ladder.py` (+ `.log`, `_results.json`, `_table.txt`, `_best_by_rung.txt`), `t015_stones.py`, `t016_where_the_climb_stops.py`, `t017_plain_full_climb.py` (each with `.log` or `_results.json`), pilot logs `r3_pilot*.log`. Nothing outside my two folders was changed.
