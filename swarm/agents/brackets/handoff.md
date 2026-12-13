# Handoff: brackets, round five

Written 2026-12-13 about 00:55 UTC. Start was 2026-12-12 23:18:46 UTC. Nothing is still running.

## The one table and the verdict

Smallest number of hidden neurons at which at least 8 of 10 runs (seeds 100 to 109) learn every question, and the
connections used to answer one question at that size (compute; every connection counts, the definition of round three).
Network: two hidden layers, the second reading the inputs and every first-layer neuron; tanh; cross-entropy per answer
node; Adam at step size 0.03; at most 8000 full-batch steps. Sizes tried: 1,2,3,4,5,6,8,10,12,16,20,24,32,... so each
answer is only known to the nearest step of that list.

| Task (questions) | Adding only: neurons (connections) | With signed gate on each neuron's output: neurons (connections) | Gate on each neuron's sum before the activation function: neurons |
|---|---|---|---|
| Calculator a op b, a and b 0 to 3 (48) | 10 (288) | 10 (338) | not run |
| B1, two terms (27) | 6 (214) | 6 (244) | 8 |
| B2, three terms, brackets left (243) | 16 (684) | 20 (1032) | 20 |
| B3, either bracketing (486) | 24 (1068) | 20 (1072) | 32 |
| B4, four terms (432) | not run (time) | not run | not run |

**Verdict: the multiplying connection, in these two forms, does not pay for itself.** It needed as many neurons on
three of four tasks, more on B2, and one grid step fewer (20 against 24) on B3 at the same number of connections. This is
the result the brief said would count against the idea. How sure: fairly sure of the direction (it held on every task
and on both gate forms); not sure of one-step differences, because the size grid is coarse and I used one step size.
The most direct command to show me wrong:
`taskset -c 0 .venv/bin/python growing_networks/work/brackets/b001_smallest.py` (resumable; reads
`b001_results.json`; delete that file to repeat from scratch; about 60 minutes).

A side finding that matters more than the gate: with hidden neurons reading hidden neurons and cross-entropy, B3 needs
24 neurons, against the 128 in earlier rounds that used a different set-up. I did not test why (the likeliest causes
are the second layer reading the first, cross-entropy, and a higher step size); the older figures may be an artifact of
the older training.

## What each step of the brief gave

1. **Baseline** (above, "adding only"). Registered as `b001-multiplying-connection-size`, verdict refuted (set by hand,
   because the judge needs three values per arm and I have one summary per arm). Registered about 8 minutes after the
   sweep began; nothing was changed afterwards.
2. **Gate on the operator inputs** (above). Operator inputs for the calculator and B1; both operators for B2; both
   operators and the bracket-shape input for B3.
3. **Which inputs should gate?** `b002_which_inputs.py`, 10 runs (seeds 200 to 209), B2 at 12 neurons and B3 at 20
   neurons, any input may gate any neuron, L1 penalty 0.0003 or 0.001 on the gate weights, 4000 steps. The share of
   total gate weight that fell on the operator inputs stayed near the share chance gives them (B2: 0.17 and 0.21 against
   0.20; B3: shape input 0.07 against 0.25). With the larger penalty only 4 of 10 B2 runs and 6 of 10 B3 runs learned
   everything. Cutting small gate weights afterwards broke most runs. The network does not find the operators by
   itself with this penalty. A different penalty or a hard limit on the number of gate inputs might; untested.
4. **Reuse of the inner part** (`b003_reuse.py 24 B2`, `b003_reuse.py 28 B3`, 10 runs, seeds 300 to 309, fixed size).
   Teach B1, then B1 and B2 together, then (for B3) B1, B2 and B3 together. Median steps of the last stage against steps
   when alone: B2 adding-only 362 against 688, gated 288 against 850; B3 adding-only 362 against 1300, gated 212
   against 788. Summed steps times questions over all stages: 0.39 to 0.60 of alone. Ablation: zeroing the neurons B1
   depends on hurts the target more than zeroing the same number of random neurons (B3 adding-only accuracy drop 0.80
   against 0.61; gated 0.68 against 0.45). Control (`b003c_control.py`: first lesson is B1 with answers shuffled): the
   last stage was 525 (B2) and 788 (B3) steps adding-only, 413 and 363 gated. So the real inner task helps more than the
   control, but roughly half of the speed-up comes from having trained at all. This is the first time a later bracket
   task learned faster after an earlier one in this project, and it happened without the gate. Not asked to test
   whether it holds with growth rather than fixed size.
5. **Tasks not seen** (`b004_held_back.py`, seeds 400 to 409, B2 at 24 and B3 at 28 neurons). Hold back every question
   whose operator pair is times-then-minus (and, separately, minus-then-times); train the rest to full accuracy (all 10
   runs did); score the held-back ones. B3 times-then-minus: adding-only 0.44, gated 0.24, floor (always give the most
   common training answer) 0.43. Other cases are at or below their floors too (`b004.log`). No generalisation, and the
   gate was worse.
6. **Not done:** B4; pruning a learned B3 down to the smallest network. The smallest I know of for B3 is 20 to 24 neurons.

## Proposal for the multiplying connection (also posted to `core`)

A gate is a signed number per neuron, g = tanh(sum of weights times the chosen gate inputs + bias), in the range -1 to +1,
multiplied into the neuron's output (or into its sum before the activation function). Needed: a declared list of which
input nodes may gate (counting is per connection), a starting bias near 0.7 so it begins nearly ungated, an optional
penalty on gate weights, a neuron mask for ablations. Compute: one multiply-add per gate input per neuron plus one
product per neuron per question. Make it optional: it did not help here.

## Words I defined

- **Gate:** a number between -1 and +1, computed from some inputs, that multiplies one neuron's output.
- **Last stage:** the final training phase of a teaching order (for B3: the phase on B1, B2 and B3 together).
- **Floor:** held-back accuracy of always giving the most common answer seen in training.

## Doubts

One step size (0.03) was used for every arm; the gated network may prefer another. The two-layer split (half and half) is
my choice. Held-back accuracy treats a question as right only when every answer node is right.

## Next

Test a true product of inputs (idea i177), and a real-task control for the reuse speed-up (i178). Files: code in
`growing_networks/work/brackets/` (`bnet.py`, `data.py`, `b001` to `b004`, `b003c`), logs and `*.json` results beside them.
