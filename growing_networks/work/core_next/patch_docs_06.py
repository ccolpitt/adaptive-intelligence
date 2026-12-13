"""Turn docs/formal-language.md from version 0.5 into 0.6. Run once from the repository root."""
from pathlib import Path

path = Path("docs/formal-language.md")
s = path.read_text()
Path("growing_networks/work/core_next/formal-language_v05.md").write_text(s)


def sub(a, b):
    global s
    assert s.count(a) >= 1, a[:80]
    s = s.replace(a, b, 1)


sub("*Version 0.5, 2026-12-12 (round four:", "*Version 0.6, 2026-12-12 (round five: the shared network, version 0.3, now has everything the language needed from an extension: a per-neuron activation function, connections with a delay, cross-entropy, the count of compute and memory, a matrix path for whole batches, and a new basic operation, the signed gate (section 5.9). The interpreter is language 0.6: stream tasks, cross-entropy (`loss_function`), gates and delays are written in strategy files, and three round-four results were reproduced on the shared network (section 5.10). The consistency page (section 17) is regenerated. Every 0.5 strategy file still runs unchanged. Written by the agent `core`. Version 0.5 was: round four:")

sub("## 1. A network\n", '''- **0.6 (round five):**
  - **The gate (5.9).** A second kind of connection, whose source multiplies the target neuron's output instead of adding to its total. It is part of operation 3 to 6, 9, 10 (`kind: "gate"`) and operation 11 (`gate: true`), not a new operation number. The exact definition, its gradient and its compute are in 5.9. A signed gate (multiplier from -1 to +1) lets one answer neuron serve eight logic tasks with four hidden neurons on 10 of 10 runs; a multiplier from 0 to 1 does on 0 of 10 (record `c002b`, reproducing `s001`).
  - **The core network is version 0.3 (5.8, 5.9).** Per-neuron activation function, delays, gates, cross-entropy, compute and memory counts and a matrix path are in `growing_networks/core/network.py`; `extnet.py` is now a thin layer over it.
  - **The interpreter (5.10).** `StreamTask` (a task whose questions are streams, learned when every answered step is right), `loss_function` (squared or cross_entropy) and `output_activation` in `network`, the set form `{"gates": ...}`, the `delay` of the connections into a new node, `set_activation` with `gate`. Strategies: `core06-gate-adam-cross-entropy.json`, `core06-memory-with-a-delay.json`.
  - **Reproduced on the shared network (5.10).** The six optimisers against `torch.optim` (`c001`, at most 2.5e-14, including cross-entropy, gates and delays), the signed gate (`c002b`), the delayed connection (`c003`, 9 of 10).

## 1. A network
''')

sub("| Node | an id that never changes; a kind (input, hidden, output); a bias $b_v$; a bias plasticity from 0 to 1; since 0.5 on the extended network, an **activation function** $\\varphi_v$ of its own, chosen from tanh, ReLU, sigmoid, identity (section 5.8) |",
    "| Node | an id that never changes; a kind (input, hidden, output); a bias $b_v$; a bias plasticity from 0 to 1; an **activation function** $\\varphi_v$ of its own, chosen from tanh, ReLU, sigmoid, identity (section 5.8; in the core network since 0.6); if a gate arrives, the gate's function $\\psi_v$ (section 5.9) |")
sub("a plasticity $p_{uv}$ from 0 to 1; since 0.5 on the extended network, a **delay** $d_{uv}$ (a whole number of steps; 0 means \"arrives in the same step\") |",
    "a plasticity $p_{uv}$ from 0 to 1; a **delay** $d_{uv}$ (a whole number of steps; 0 means \"arrives in the same step\"; in the core network since 0.6). A connection is of one of two kinds: ordinary (its source adds to the target's total) or a **gate** (its source multiplies the target's output; section 5.9) |")

sub("| 3 | Add a connection | `add_connection(from, to, strength)` | `from` comes before `to`; `to` is not an input; no such connection yet |",
    "| 3 | Add a connection | `add_connection(from, to, strength, delay=0, kind=\"add\")` | with delay 0, `from` comes before `to`; with a delay of 1 or more it may go between any two nodes; `to` is not an input; no such connection of that kind yet; `kind=\"gate\"` makes a gate (5.9; delay 0, `from` before `to`, not an output) |")
sub("| 11 | Set a node's activation function (0.5) | `set_activation(node, name)`; in a strategy `{\"set_activation\": {\"on\": nodes, \"to\": \"relu\"}}` | the node is not an input; the name is tanh, relu, sigmoid or identity; needs `\"extended\": true` in the strategy's `network` |",
    "| 11 | Set a node's activation function (0.5; in the core since 0.6) | `set_activation(node, name, gate=False)`; in a strategy `{\"set_activation\": {\"on\": nodes, \"to\": \"relu\"}}`, and with `\"gate\": true` the gate's function: tanh, sigmoid, hard_signed or hard_unsigned | the node is not an input; the name is tanh, relu, sigmoid or identity (for a gate: tanh, sigmoid, hard_signed, hard_unsigned) |")
sub("Operations 1 to 10 are in `growing_networks/core/network.py`. Operation 11 and the delay of a connection (an optional argument of operation 3) are in\n`growing_networks/work/language/extnet.py`, a subclass of the core network in this agent's folder; the proposal to move them into the core is on the board.",
    "Operations 1 to 11, the delay and the gate are in `growing_networks/core/network.py` (version 0.3). Operations 4, 5, 6, 9 and 10 take `kind=\"gate\"` for a gate. Until 0.5 operation 11 and the delay were in `growing_networks/work/language/extnet.py`; that file is now a thin layer over the core that keeps its old names.")

new_section = '''### 5.9 The signed gate (0.6)

**What it is.** The brief of round four's `shared-io` agent found that one shared answer neuron serves many tasks when the task can *multiply* a hidden neuron's output by a number that may be negative. The network now has that as a second kind of connection. A **gate connection** $(u \\rightsquigarrow v)$ carries a weight $h_{uv}$ and a plasticity, like an ordinary connection, but its source scales the target's output instead of adding to its total.

**Forward.** For a hidden or output node $v$ with at least one gate arriving:

$$ s_v = \\sum_{(u \\rightsquigarrow v)} h_{uv}\\, a_u, \\qquad m_v = \\psi_v(s_v), \\qquad a_v = m_v \\cdot \\varphi_v(z_v), $$

with $z_v$ the ordinary pre-activation of section 1. A node with no gate arriving has $m_v = 1$, so a network without gates computes exactly what it did in 0.5. $\\psi_v$ is chosen per node by operation 11 with `gate: true`: **tanh** (the signed gate, $m \\in (-1, 1)$, the default), **sigmoid** ($m \\in (0, 1)$, cannot flip a neuron's sign), **hard_signed** ($m \\in \\{-1, 0, +1\\}$: $\\mathrm{sign}(s)$ when $|\\tanh s| > 0.5$, else 0) and **hard_unsigned** ($m \\in \\{0, 1\\}$: 1 when $s > 0$). The two hard forms are exactly 0 for a neuron that is off, so that neuron costs nothing (below); their gradient is that of the soft form (tanh or sigmoid) passed straight through. A gate source is any earlier node that is not an output, so the usual source is an input that names the task (a one-hot instruction). A gate has no delay in this version. A pair of nodes can carry one ordinary connection and one gate.

**Backward.** With $d_a$ the error signal that arrives at $a_v$ and $\\varphi'$ the slope of the activation function:

$$ \\frac{\\partial \\ell}{\\partial z_v} = d_a\\, m_v\\, \\varphi'(z_v), \\qquad \\frac{\\partial \\ell}{\\partial s_v} = d_a\\, \\varphi_v(z_v)\\, \\psi'_v(s_v), \\qquad \\frac{\\partial \\ell}{\\partial h_{uv}} = a_u \\frac{\\partial \\ell}{\\partial s_v}, $$

and the gate also passes error back to its source, $d_{a_u} \\mathrel{+}= h_{uv}\\, \\partial \\ell / \\partial s_v$. This gradient equals a finite-difference estimate to 1e-6 for both losses, with delays, and with per-neuron activation functions (`test_core.py`, `test_gradients_are_exact_*`).

**What carries the weight.** $h_{uv}$ is one stored number per gate connection; it counts in memory $M$ (`net.memory()["gate_weights"]`) and has its own plasticity (in `plasticity_numbers`). A task is named by which gate weights it uses: with a one-hot task input $u_k$, the multiplier of neuron $v$ for task $k$ is $\\psi(h_{u_k v})$, so the gate weights of one task form that task's row of "which neuron to use, and with what sign".

**Compute.** (`net.track_work = True`, then `net.work`.) Forward: 1 multiplication and 1 addition per gate connection whose source is not zero on a question (the gate is computed before the neuron, for every question), and 1 multiplication to scale the output of a gated neuron on a question where $m_v \\ne 0$. A neuron with $m_v = 0$ exactly (a hard gate that is off) is not computed on that question: its ordinary connections and its bias cost nothing. Backward: per gated neuron with a non-zero error, 1 multiplication for $\\partial \\ell / \\partial s_v$ and 1 for $d_a\\,\\varphi_v$, and for each gate with a non-zero source 1 multiplication and 1 addition for $\\partial \\ell / \\partial h_{uv}$ and, if the source is not an input, 1 of each to pass the error back. Update: 1 multiplication and 1 addition per gate weight changed. *Convention:* the gradient of a hard gate needs $\\varphi_v(z_v)$ even for a neuron that is off; training charges the backward cost of the gate but not the forward computation of an off neuron, which is what inference costs. A training run that had to compute the off neurons would cost more.

**Operations.** Add and remove a gate are operations 3 and 4 with `kind="gate"`; strengthen and weaken, 5 and 6; plasticity, 9 and 10; the function $\\psi_v$, operation 11 with `gate=True`. Gradient descent adds the gate weights to the weights it moves (`change_all(..., gate_delta)`), and never changes the shape.

**In a strategy.** The set `{"gates": "existing"}` is the gate connections; `{"gates": {"pairs": {"from": S, "to": T}}}` is the gates that could be added between two node sets. Actions on a set of gates (`add_connection`, `remove_connection`, `change_weight`, `change_plasticity`) act on gates, and the quantities `slope`, `weight`, `plasticity`, `age` read the gate's own numbers. A gate and an ordinary connection between the same two nodes are different items (`gnlang.GatePair`), so rule state kept per connection does not mix them. Example: `strategies/core06-gate-adam-cross-entropy.json` (Adam on weights, biases and gate weights, cross-entropy, two logic tasks on one network).

**Proposed wording for `wiki/Formal definitions.md` section 9** (posted to the board as a proposal): replace the bullet "A multiplicative connection ..." with "**The gate** (in use since 2026-12-12, network 0.3): a connection of a second kind whose source multiplies the output of its target, $a_v = \\psi_v\\big(\\sum_u h_{uv} a_u\\big)\\,\\varphi_v(z_v)$ with $\\psi_v$ tanh (signed), sigmoid (0 to 1) or a hard form; see `docs/formal-language.md` section 5.9. Attention, where one node scales the signal on a connection between two others, is still not built."

### 5.10 Stream tasks, cross-entropy and the three reproductions (0.6)

**Cross-entropy.** The `network` of a strategy may say `"loss_function": "cross_entropy"` (default `"squared"`). The loss is then $\\log(1 + e^{-y\\,a})$ for each output $a$ read as a score and the sign $y \\in \\{-1, +1\\}$ of its target, averaged over the questions and summed over the outputs; the slopes, the `error` and every rule that reads them use it. Not yet changed: attribution and ablation effect (still squared), and the counting of compute for cross-entropy inside the interpreter.

**Stream tasks.** `gnlang.StreamTask(name, xs, ys, mask)`: `xs` steps $\\times$ questions $\\times$ inputs, `ys` steps $\\times$ questions $\\times$ outputs, `mask` steps $\\times$ questions (true where the step carries an answer). A question is a whole stream; the task is learned when every answered step of every stream has the right sign. Its loss and slopes come from `Network.stream_error_and_slopes` (backpropagation through time). Works with the layout `single`; the network's `output_activation` may be set (identity for a logit). A delay is written as `"delay": d` on `add_node` (the connections into the new node carry it, trace entry `"delay"`). Example: `strategies/core06-memory-with-a-delay.json`, the task `same_as_last` of 5.8: 3 of 4 or more runs learn it (`test_core06.py`).

**Reproduced on the shared network** (registered before they ran; the original number was the prediction; code in `growing_networks/work/core_next/`; the record ids are in `growing_networks/records/experiments.jsonl`):

| Record | Round-four result | On the shared network 0.3 |
|---|---|---|
| `c001` | `l020`: six optimisers within 9.1e-15 of `torch.optim` through the interpreter (10 runs each) | at most 1.0e-14 on the same two tasks and 2.5e-14 on a harder family (cross-entropy, mixed activations, gates, delays), 10 runs each per optimiser, written as rules over the network's own gradients against an independent torch forward pass; sign descent exact |
| `c002b` | `s001`: signed gate 10 of 10, 0-to-1 gate 0 of 10, task as extra inputs 4 of 10 | signed gate 10 of 10 (median 32 steps; `s001`: 37), 0-to-1 gate 0 of 10, task as extra inputs 4 of 10 |
| `c003` | `l022`: delayed connection learns "same as the one before" on 10 of 10 runs; control at most 0.5 | 9 of 10 (the miss, seed 502, stuck at 0.5, a local minimum); control 0 of 10, exactly 0.5 on all 10 |

'''

sub("## 6. The two arms of the first experiment, whole", new_section + "## 6. The two arms of the first experiment, whole")

sub("### 5.8 A per-node activation function and connections with a delay (0.5)\n", "### 5.8 A per-node activation function and connections with a delay (0.5; in the core network since 0.6)\n\n*From 0.6 these are in the core network; the paragraphs below describe them as they were first built (in `extnet.py`), and everything said about `extnet.ExtNetwork` is true of `core.network.Network` now. In the interpreter a delay is the `delay` of `add_node`, and a strategy no longer needs `\"extended\": true`.*\n")

sub("**Still not sayable (0.5):** (a)", "**Now sayable (0.6):** the signed gate and its training (5.9); cross-entropy as the loss of a strategy (5.10); stream tasks and a delay on a new node's connections (5.10); all of 5.8 in the core network, with no extension.\n\n**Still not sayable (0.6):** (a) a **delay as an action on an existing pair** (only `add_node` with `delay` writes one; a pair of nodes cannot be given a delay by `add_connection`); (b) a **gate's delay** (gates have none); (c) **attribution, ablation and compute counting under cross-entropy and for streams** in the interpreter (they still use squared error and single steps); (d) **mastery of a skill** as an observation, and **mixed lessons** (ow007: each step trains the new task and the two worst old tasks, tests every 5 to 10 steps) as one strategy: the schedule rules can pick the two worst tasks, but a step that trains on a weighted mix of three tasks with a test interval is written with `mix` and the schedule rules of section 13.7 only approximately (see 5.11); (e) **node vectors** (operation 12) and clusters and modules as regions; (f) attention, a node scaling a connection between two others.\n\n**Still not sayable (0.5, now mostly closed):** (a)")

sub("9. **Cross-entropy is the default but the interpreter's loss is squared error.**", "9. *(Closed in 0.6: the interpreter's loss is the network's `loss_function`.)* **Cross-entropy is the default but the interpreter's loss is squared error.**")

sub("## 17. Consistency page (0.5): what is exercised, and by what", '''13. **The gate needs a definition of its cost, its gradient and what carries its weight** (0.6). The page listed a multiplying connection as missing. Section 5.9 defines it: the weight sits on the connection; the source multiplies the target's output through a function $\\psi$; the backward pass has two terms; a hard gate is exactly zero when off and costs nothing at inference. One thing the page should say: a gate is not a new numbered operation, it is a *kind* of connection, so operations 3 to 6, 9 and 10 apply to it.
14. **Compute for an unused gate in training.** A hard gate that is off still needs the neuron's value for its own gradient. The count charges inference cost only for the neuron and the gate's backward arithmetic (5.9); a stricter count would add the forward computation of off neurons during training.
15. **Memory counts the gate weights** (`gate_weights` in `net.memory()`); their plasticities go with the other plasticities in `plasticity_numbers`.
16. **Cross-entropy of a tanh or sigmoid output.** The page says "cross-entropy" without saying what is read. Implemented: the output node's value is the score $a$ and the target's sign the answer, $\\log(1+e^{-ya})$; with an identity output $a$ is the logit. With a tanh output the score is bounded by 1, so the loss cannot reach 0; use an identity output for cross-entropy when accuracy matters.

## 17. Consistency page (0.6): what is exercised, and by what''')

# splice the regenerated consistency page
head, _ = s.split("### 17.1 Operations", 1)
s = head + Path("growing_networks/work/language/consistency.md").read_text()
sub("the additions of 0.4 and 0.5 have tests of their own", "the additions of 0.4, 0.5 and 0.6 have tests of their own")
path.write_text(s)
print("patched", len(s))
