# Handoff, round five: `core`

Started 23:18 UTC, written about 00:05 UTC by the clock of this machine (which ran slower than the 150 minutes allowed; I stopped because the brief's six items are done and checked, not because time ran out). Nothing is running. I used logical core 12 only. I did not touch `evaluator.py`, `tasks.py`, `protocol.py`, `ideas.py`, `components.json`, the wiki or another agent's folder, and I ran no git command that changes anything.

## What to run before accepting the new network

```
cd /local/home/cmcol/projects/adaptive-intelligence
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 12 .venv/bin/python -m pytest growing_networks/tests growing_networks/work/language -q -p no:cacheprovider
```

162 tests pass (the tests of `growing_networks/tests`, including 18 new network tests appended to `test_core.py`, and the language folder's tests, including 5 new interpreter tests in `test_core06.py`). It takes about four minutes. The round-four copy of the core network is kept as `growing_networks/work/core_next/network_v02.py`; the test file as it was before is `growing_networks/work/core_next/test_core_before_round5.py`. The coordinator should also bump `components.json`: component `network` to 0.3 (text for the history line: "0.3 (2026-12-12): per-neuron activation function (operation 11), delays on connections, the signed gate as a second kind of connection, cross-entropy, compute and memory counts, a matrix path; behaviour of 0.2 networks unchanged to rounding of 1e-16") and the teaching strategy component to language 0.6.

## 1. What the shared network can now express (`growing_networks/core/network.py`, version 0.3)

- **A per-neuron activation function** (operation 11, `net.set_activation(node, name)`; tanh, relu, sigmoid, identity). `hidden_squash` and `output_squash` are still the defaults for neurons not given one, so old code that changes them after construction still works.
- **A delay on a connection** (`add_connection(src, dst, w, delay=d)`). A connection with delay 0 must still go from an earlier node to a later one; one with a delay of 1 or more may go between any two nodes (a node to itself, an output back to a hidden node). So a loop exists only through a delay. `run_stream(xs)` runs a whole stream (steps x questions x inputs), `loss_and_gradients(xs, ys, mask, loss)` gives the exact gradient by backpropagation through time (checked against finite differences to 1e-6).
- **The signed gate**, a second kind of connection (`add_connection(src, dst, w, kind="gate")`). Definition (also in `docs/formal-language.md` section 5.9): for a neuron v with gates arriving, s_v = sum of h_uv times a_u, multiplier m_v = psi_v(s_v), output a_v = m_v times phi_v(z_v), where z_v is the usual total and phi_v the neuron's activation function. psi_v is tanh (signed, from -1 to +1), sigmoid (0 to 1), `hard_signed` (-1, 0 or +1) or `hard_unsigned` (0 or 1); the hard forms pass the soft form's gradient straight through. The weight h_uv is one stored number per gate, with its own plasticity. Gradient: dl/dz_v = d_a m_v phi'(z_v); dl/ds_v = d_a phi_v(z_v) psi'(s_v); dl/dh_uv = a_u dl/ds_v; the gate also passes error back to its source. A neuron whose multiplier is exactly 0 is not computed, so it costs nothing. The gate is not a new numbered operation but a kind of connection: operations 3, 4, 5, 6, 9 and 10 take `kind="gate"`, operation 11 takes `gate=True`.
- **Cross-entropy** (`error_and_slopes(x, y, loss="cross_entropy")`, and in `loss_and_gradients`): the output's value is read as a score a and the sign of the target as the answer, loss log(1 + exp(-y a)), averaged over questions. With a tanh output the score is bounded by 1 and cross-entropy cannot reach zero; use an identity output (this mattered in the mixed-lessons strategy, see 6).
- **Compute and memory** (`net.track_work = True`, then `net.work`, `net.compute()`, `net.memory()`), as in section 4 of the definitions page: compute counts the multiplications and additions actually performed in the forward pass, the backward pass and the update (a zero source or a switched-off neuron costs nothing); memory counts weights, biases, gate weights, node vectors and rule state, with plasticities and delays reported beside it.
- **A matrix path.** `net.run(x)` and `error_and_slopes` group neurons into levels (a neuron's level is one more than the highest level of anything it reads) and do one matrix product per level. `net.run(x, fast=False)` is the neuron-by-neuron form; a test checks that both agree to 1e-12, and that 0.3 agrees with the 0.2 file on a network with hidden neurons reading hidden neurons to 1e-14 for the run and the slopes.
- Old names, the three-value return of `error_and_slopes`, `change_all(w, b)` and saved 0.2 networks (`from_dict`) all work (a test loads a 0.2 save).
- `growing_networks/work/language/extnet.py` is now a thin layer over the core that keeps its old names (the round-four file is `extnet_v05_backup.py`).

## 2. The three round-four headlines on the shared network (each registered before it ran; the prediction was the original number)

| Record | Round four | On the shared network | Command (then `report`) |
|---|---|---|---|
| `c001-optimisers-vs-torch-on-the-shared-network`, supported | `l020`: at most 9.1e-15 from `torch.optim`, 10 runs per optimiser | at most 1.0e-14 on the same two tasks (squared loss) and 2.5e-14 on a harder family (cross-entropy, mixed activation functions, hidden neurons reading hidden neurons, three gates, three delays on a stream), 10 runs per optimiser and family; sign descent exactly equal; weights moved at least 0.26 | `OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/core_next/c001_optimisers_vs_torch_on_core.py run` (about 25 minutes) |
| `c002b-signed-gate-on-the-shared-network`, supported | `s001`: signed gate 10 of 10, 0-to-1 gate 0 of 10 (inputs 4 of 10) | signed gate 10 of 10 (median 32 steps; `s001` 37), 0-to-1 gate 0 of 10 (5 to 7 of 8 tasks), task as additive inputs 4 of 10 | `.../c002_signed_gate_on_core.py run` (about 10 seconds) |
| `c003-delay-memory-on-the-shared-network`, supported | `l022`: 10 of 10, control at most 0.5 | 9 of 10 (the miss, seed 502, stuck at exactly 0.5, a local minimum); control 0 of 10 and exactly 0.5 on all ten | `.../c003_delay_memory_on_core.py run` (about 3 minutes) |

Where my number differs from the original: only c003 (9 against 10). I checked it. On `l022`'s own seeds (400 to 409) the shared network learns 10 of 10, so the arithmetic is the same; seed 502 is a seed that gets stuck (the same kind of local minimum that made `l021` learn 4 of 10 at three middle nodes). Expect 8 to 10 of 10 on other seeds. For c001 the original numbers differ by a few units in the last digit (1.0e-14 against 9.1e-15, both rounding). The `c001` torch reference is an independent re-implementation of the forward pass (`growing_networks/work/core_next/torchref.py`), so it checks the new gradients, not only the optimisers. One registration was lost: `c002-signed-gate-on-the-shared-network` asked for a statistic (`sum`) that the verdict calculator does not have, so it cannot be reported; `c002b` is the same hypothesis re-registered before any report (it says so in its notes).

## 3. The speed-up (`growing_networks/work/core_next/bench_speed.txt`; reproduce: `OMP_NUM_THREADS=1 PYTHONPATH=.:growing_networks/work/core_next taskset -c 12 .venv/bin/python growing_networks/work/core_next/bench_speed.py`)

One thread, milliseconds per call, 0.2 against 0.3, one hidden layer unless stated. The forward pass was already one matrix-vector product per neuron, so it gains little; the backward pass gains where a level holds many neurons.

| Hidden neurons, batch | forward 0.2 / 0.3 | backward 0.2 / 0.3 | backward speed-up |
|---|---|---|---|
| 8, 16 | 0.08 / 0.11 | 0.40 / 0.35 | 1.1 |
| 32, 64 | 0.30 / 0.16 | 1.40 / 0.51 | 2.8 |
| 128, 256 | 1.97 / 2.22 | 16.5 / 5.0 | 3.3 |
| 512, 256 | 15.8 / 13.0 | 182 / 31.6 | 5.8 |
| 128 reading the 8 before them, 256 | 1.88 / 2.08 | 16.3 / 17.0 | 1.0 |
| 200 each reading all earlier, 256 | 3.34 / 3.93 | 33.6 / 34.4 | 1.0 |

So the matrix path is 3 to 6 times faster on a wide network and no faster on a long chain of hidden neurons that read hidden neurons (every level is one neuron wide, so there is nothing to batch; for those the code falls back to the neuron-by-neuron form). That chain case is what `ladder` uses; a sparse backward pass would be the next step (idea i162). The machine was shared, so timings move by 10 to 20 percent between runs.

## 4. The language, version 0.6 (`docs/formal-language.md`, interpreter `growing_networks/work/language/gnlang.py`, `LANGUAGE_VERSION = "0.6"`)

Every 0.5 strategy file still runs (the 0.5 file is `gnlang_v05_backup.py`; the 0.5 document `growing_networks/work/core_next/formal-language_v05.md`). What was added: `StreamTask` (a task whose questions are streams, learned when every answered step is right); `network.loss_function` ("squared" or "cross_entropy") and `network.output_activation`; the set form `{"gates": "existing"}` and `{"gates": {"pairs": {...}}}` with a `GatePair` item type so rule state does not mix a gate with an ordinary connection between the same two neurons; `set_activation` with `"gate": true`; `"delay"` on `add_node`; the task reference `{"lowest_old": {"k": 2, "every": 10}}` (the k older tasks with the lowest accuracy at the most recent test, tests every n steps). New sections: 5.9 (the gate, exact definition, gradient, compute, wording for the definitions page), 5.10 (stream tasks, cross-entropy, the three reproductions), 5.11 (open weights with mixed lessons as a strategy and what the language still cannot say about it), items 13 to 16 of section 16, and section 17 regenerated by `consistency_scan.py` (the new constructs are exercised by `core06-*.json` and tested in `test_core06.py`). The wording for `wiki/Formal definitions.md` section 9 is on the board as a proposal.

## 5. Item 6: `ow007` as a strategy

`strategies/core06-mixed-lessons-open-weights.json` (made by `make_core06_strategies.mixed_lessons_strategy`): a fixed network of 6 hidden neurons, tasks introduced one at a time, each step trains the newest task plus the 2 older tasks with the lowest accuracy at the last test (tests every 10 steps), nothing frozen. On the first six ladder tasks it learns and keeps all six on seeds 0 and 1 in 128 and 164 steps, no neuron added (a test). With a tanh output it did not learn the last three tasks in 3,000 steps; identity outputs fixed that. **This shows the rule can be written; it does not reproduce `ow007`'s numbers** (not run against freezing, on `ow007`'s families, or at 16 and 32 tasks: idea i159). What the language still cannot say: mastery on held-back tasks as an observation; a ranking by loss or by a rolling average; a size derived from another run (the 6 is typed in); freezing as the control inside the same file; a shared output with a gate per task as a strategy (the pieces exist, the file was not written: idea i160).

## What I am unsure of

- The compute count for a hard gate that is off during **training**: the backward cost of the gate is charged but the forward computation of the off neuron (needed for its gate gradient) is not; inference is charged exactly. A stricter count would raise training compute (section 16 item 14, idea i163).
- The compute count was checked by hand on small cases (`test_work_counts_compute_and_memory`, `test_a_switched_off_gate_costs_nothing`) and against `work2.py` on ungated networks with exact zeros: the forward and backward counts are identical (`test_the_networks_own_count_equals_the_interpreters_count_on_an_ungated_network`, also `growing_networks/work/core_next/check_work_counts.py`). With gates the count has no second implementation to compare against. The interpreter still uses `work2.py` for its own counts.
- Attribution, ablation effect and the interpreter's compute count still use squared error and single steps; they ignore cross-entropy, per-neuron activation functions and gates.
- The 5.11 strategy has seen only two seeds.
- Replacing the shared file changed no result that I know of, but other agents' running experiments imported the old file at their start and will differ from a rerun by rounding of about 1e-16 (the matrix path sums in another order).

## Terms I introduced (for the glossary)

**Gate**: a connection of a second kind whose source multiplies its target neuron's output instead of adding to its total. **Signed gate**: its multiplier can be negative (tanh). **Hard gate**: its multiplier is exactly -1, 0, +1 or 0, 1 in the forward pass, so a neuron that is off costs nothing. **Stream task**: a task whose question is a sequence of inputs shown one step after another. **Matrix path**: running a whole batch with one matrix product per level of neurons. **Level**: one more than the highest level of what a neuron reads.

## What I would do next

1. Run `ow007` (idea i159) and the shared-output gate task (i160) from strategy files, so both come from the interpreter and the shared network.
2. Give an existing pair of neurons a delay as an action (i161) and let a growth rule add it when a stream task stalls.
3. A sparse backward pass for chains of hidden neurons reading hidden neurons (i162).
