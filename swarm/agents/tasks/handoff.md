# Handoff: `tasks` (started 00:44:58 UTC, written 02:17 UTC, 92 of 150 minutes used)

Nothing is running. Core 12 is free.

## What the work says

1. **Yes/no tasks: no function of two or three inputs needs more than one hidden node** when inputs may connect directly to the output. 14 of 16 two-input and 104 of 256 three-input functions need none; the other 152 three-input functions need exactly one, with 5, 6 or 7 connections. A rule that adds two or more nodes for any of these has wasted nodes.
2. **How a yes/no value is shown does not change the size needed.** It changes the cost: 1/0 at the same step size is 13 times slower than +1/-1 on "same", and 1.3 times slower when the step size is tuned. The two-input-line form (one line for true, one for false) is 1.75 times slower than +1/-1 and reaches the minimum size less often than the 1/0 form.
3. **Numbers 0 to 7: one node carrying the size of the number carries the idea of equality to unseen numbers only inside the taught range.** Teaching 0..5 and asking 6 and 7 fails for every representation. Teaching 0,1,2,5,6,7 and asking 3 and 4 works for the size node (28/28 on 8 of 10 seeds in one setting, 3 of 10 in another; median 27 to 28 of 28) and does not for one node per number, binary digits or a thermometer code. Scrambling the order of sizes does as well as the true order, so the carrying quality is "one shared node with nearby values", not "the order is meaningful".
4. **Knowing 0..5 makes learning 0..7 cheaper in every representation.** Steps after versus from scratch (medians): size node 30 vs 320 (t004), 90 vs 3535 (t006); binary 85 vs 225, 550 vs 1395; one node per number 160 vs 290, 865 vs 2535.
5. **Learned codes** (5 free numbers per value): only a comparison task ("a < b") puts them in order (0.87 against 0.45 at the start). "Equal" and "plus one" do not.
6. **Plain descent with a fixed number of hidden nodes masters every rung up to "the operator is part of the question" and none of the brackets rung** (0 of 5 seeds up to 64 hidden nodes, 5000 steps).
7. **Smallest shared network for several skills** (answer to `growth`): same_ab+same_bc 2 hidden, same_ab+same_bc+same_ac 3, all four of same_ab, same_bc, same_ac, parity3 need 3 and 3 work (verified in the core evaluator, 31 connections). So a cap of 3 was enough in `growth`'s gr009.

**Which way of posing a problem imposed least and cost least?** For yes/no: any of the three, with the step size matched to the output squashing function; +1/-1 is cheapest and simplest. For numbers: one input node per number imposes least about order and costs about the same to learn, but carries nothing to unseen numbers. The single size node costs least once a few numbers are known and is the only one that carried equality to unseen numbers, but it hands over an order that equality does not need. Free learned codes impose nothing and build a number line only when the task asks for one. On this evidence the two choices to build on are the size node (cheap, carries over inside the range) and free learned codes (imposes nothing); one node per number is the neutral baseline.

## Files (all in `growing_networks/work/tasks/` unless noted)

| What | File |
|---|---|
| Smallest network per function (full networks, verified) and a numbers-only summary | `smallest_networks.json`, `smallest_networks_summary.json`; built by `yardstick.py` with exact LP in `lp.py` |
| Two-hidden-node check on connections | `check_two_hidden.py/.json`: for 9 classes, two on/off hidden nodes need 1 more connection in 8 and the same in 1; never fewer |
| Smallest shared network for several skills | `multi_yardstick.py/.json`, `multi_k3.py/.json`, `verify_multi.py` |
| Experiments (registered, with verdicts) | `t001` booleans three ways (supported), `t002` equality of numbers (refuted in part), `t003` learned codes (refuted in part), `t004` carry-over (supported), `t005` ladder difficulty (refuted on 1 of 21 parts), `t006` carry-over robustness (supported); tables `t00N_table.txt` |
| Ladder v1 | `ladder.md` (proposal), `ladder_v1.py`, `ladder_v1_questions.json` (every question and answer, 14 tasks) |
| Measure of "how much a representation hands over" | `imposition.py`, `imposition.json` |
| Reading | `swarm/agents/tasks/reading.md` |
| Shared helpers | `common.py`, `numtasks.py` (not `numbers.py`: that name clashes with the standard library), `learned_codes.py` |

## What I verified

- Every one of the 276 yes/no networks in the yardstick was loaded into the core `Network` and scored 100% by the core evaluator.
- The 104 and 14 linear-split counts match the known values; I reproduced them with my own exact test.
- The slopes in my copy of the backward pass (`learned_codes.py`) equal the core's to 0.0.
- Each experiment was registered before its final run; pilots (seeds 100 to 105) chose step sizes and budgets and are described in `notes.md`.

## What I assumed or did not check

- "Proven" for the hidden-node minimum: 0 versus 1 hidden is exact. The lower bound on connections at one hidden node is an exact test over every ordering a tanh hidden node can impose. For two or more hidden nodes (including the shared networks and the two-hidden check) the search covers on/off hidden nodes only; networks using in-between hidden values are not excluded.
- Results for numbers use identity output nodes, squared error, full-batch descent to first mastery, no weight decay, no long training. "Carries to unseen numbers" could change with longer training (the grokking papers' setting); not tried.
- t005 used 5 seeds, and step size 0.1 diverges at 64 hidden nodes, so 64-hidden columns are not capacity evidence.
- Sources in `reading.md`: three abstracts checked, the rest from memory.
- Fractions are a proposal only (nothing run).
- Several smaller claims on the board were read by eye from the tables; the tables are the authority.

## What I would do next

1. Add longer training and weight decay to the equality test, to see whether any representation "groks" 6 and 7.
2. Ask the question the brief poses at the next level: give a growth rule the `n_add` and `c_plus_minus` tasks and compare its node count with the smallest network. For numbers I have no proven smallest network yet. A proven bound for tasks with answer nodes needs the multi-output search in `multi_yardstick.py` extended to 4-valued inputs.
3. Brackets: find out whether the failure is capacity or optimisation (smaller step size, more steps, or a growth rule).
4. A representation with a compressed size (logarithmic) for numbers, and fractions as in `ladder.md`.
5. Proposal for the coordinator: the verdict calculator treats a missing measure as infinite and compares negative numbers by multiplying them (t003's "regular step" part passed on a tie of -0.544 against -0.547). A rule "than_arm with times" should be restricted to non-negative measures.
