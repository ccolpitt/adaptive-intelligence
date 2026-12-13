# Handoff: `parts`, round nine

Started 19:50 UTC, written about 20:50 UTC on 13 December 2026, on logical core 2. Nothing is running. Code, logs and raw rows (small, no weight files) are in `growing_networks/work/parts/`; notes in `swarm/agents/parts/notes.md`. Six experiments are registered (`parts001` to `parts006`), each with a prediction written before its main run and a verdict computed from it.

## The plain answer to the box

**Only for two of the five kinds of task, and the scoring on held-back questions did not rescue the third.** With no hint of which part a task wants, one growth rule chose the softmax group on the pointer task on 10 of 10 runs (it answered 0.98 of held-back pairings, against 0.00 for adding neurons only; with a third of the training questions held out as a checking slice of a second pairing, the work score alone slipped to product neurons on 8 of 10 runs and 0.11, and the slice score restored the group on 10 of 10 and 0.89) and chose product neurons on the calculator on 10 of 10 runs. On sums and comparisons it chose product neurons and gated neurons that answered about as many held-back questions as the adding neurons a person would pick (0.54 against 0.50 on sums, 0.90 against 0.94 on comparisons) with fewer neurons on sums. On the shape-and-colour task it chose product neurons on 10 of 10 runs and answered 0.53 of held-back pairs, against 0.93 for the hard gate a person would pick and 0.91 for plain adding neurons; scoring a trial partly on a checking slice raised that to only 0.64 on the same seeds (the person's gate at the same number of training questions: 0.77), and the gain was smaller on seeds I had not used (0.45 against 0.79). On the calculator every arm, including the person's choice, stays at the level of the commonest answer, so nothing here answers the held-back calculator questions.

## What was designed and what was found

**Designed by me** (so none of this was found by the network): the menu of four parts; the rule (below); the five tasks and their held-back sets; the layout that tells the softmax group which inputs are items and which are the query (the task declares it: the two digit slots and the operator slot on the language tasks, the two numbers and the operator on the calculator, the four items and the pointer on the pointer task; the group is not on the menu for shape-and-colour, which has no such layout). The group's reuse across slots is therefore handed over, as in rounds six and seven. The rule also started from no part at all, not from one neuron, so the first choice among the four kinds was made by a trial too.

**Found**: which part the rule picks on each task, what it costs, and what the held-back accuracy is (tables below). The surprises: on sums and comparisons the product neuron is chosen mostly, and it generalises as well as adding neurons; on shape-and-colour a trial of 150 steps, and also of 600 steps, prefers the product neuron that uses the colour shortcut.

## The rule, in plain words, and in the terms of `wiki/Formal definitions.md`

Start with no part. Train all weights by Adam (learning rate 0.03) on cross-entropy over the training questions, with weight decay 0.01 on first-layer weights and on the symbol vectors. Stop at the first network that gets every training question right. Whenever the training loss has not fallen by 1 percent over the last 200 steps and some training question is wrong (the plateau test `stalled(T; W=200, δ=0.01)` of section 3), run a trial of every kind on the menu: copy the network, add one part with small output weights, train the copy for 150 steps, and score it. Keep the best copy and go on with a fresh Adam. At most 12 parts, at most 9,000 steps (14,000 for the bracket task).

- **Menu.** An *adding neuron* tanh(w·z+b), where z is the inputs (language tasks: three symbol vectors of 4 numbers, one shared vector per symbol, learned). A *product neuron* (u·z+c)(v·z+e). A *gated neuron*: an adding neuron whose inputs are multiplied by a gate that is exactly 0 or exactly 1 (straight-through gradient from a sigmoid of a stored number per input), with a cost of 0.01 per open gate in the loss; it uses only the open inputs, so a closed input costs nothing. A *softmax group*: shares = softmax over the item slots of (query map applied to the query) · (a stored 2-number key per slot), content = shares-weighted sum of the item slots; it adds as many hidden outputs as one slot is wide. With the layers option a part may read the inputs and the outputs of the layer-1 parts that existed when it was made (layer 2).
- **Score of a trial, way one ("work")**: the fall in training loss (loss before the trial minus loss after, each a mean over training questions) divided by the work of the trial, where the work of a trial is 150 steps times the number of training questions times the connections of the candidate network. **Way two ("slice")**: the fall in training loss plus the fall in loss on the slice, divided by the same work. The slice is a random quarter (or tenth, or twentieth) of the training questions, taken out of training. It is never a held-back test question. I used the loss fall on the slice rather than its accuracy, because loss is smooth on a handful of questions; the brief said accuracy.
- **Observations read** (section 3): the training loss (per-question cross-entropy), the plateau test, whether every training question is right (`learned`), the loss on the slice, and the connection count of a candidate. No test question is ever read by the rule.
- **Rule state kept between steps** (section 6, counted in memory): the last nine training-loss readings (one per 25 steps), the number of steps since the last addition, Adam's two running averages for every weight (reset when a part is added), the gate logits of gated neurons, the running bill.
- **What it changes** (section 5): add a node (a part; a group adds several outputs) with small output weights; change weights and biases by Adam steps with weight decay; open or close a connection (the hard gate). New to the list: a product node and a softmax group, which need entries in the table of nodes and activation functions (a product of two sums; a group activation); and a layer placement for a new part. No weight is ever removed or frozen.
- **Bill.** Every training step of the kept network, and every step of every trial copy (kept or not), counted as steps times training questions times connections used for one question. So the bill includes all trials.

## Tasks (what each number counts)

All tasks use one hidden layer unless the layers option says otherwise, softmax over the possible answers, cross-entropy, Adam full batch. A question is right when the largest answer is the right one. "Learned" means every question in the fit set is right (checked every 10 steps).

- **Sums and differences**: the 64 sums a+b and the 36 differences a-b (a at least b) on digits 0 to 7, 100 questions; a random third (33) held back, a different third per seed. **Comparisons**: the 64 pairs of digits, answer less / equal / greater, 21 held back. **Calculator**: a op b, a and b from 0 to 3, three operators (48 questions); the 16 questions whose operator equals (b + shift) mod 3 are held back, a different shift per seed. **Pointer**: four items with three values and a one-hot pointer (324 questions); the 108 whose answer equals (pointer + shift) mod 3 are held back. These four are `squeeze`'s tasks, imported unchanged (`growing_networks/work/squeeze/sq.py`).
- **Shape and colour** (mine, from numbers): eight shapes written as three inputs of +1 or -1, eight colours the same way; colour c is shown only with the four shapes c to c+3 (mod 8), 32 questions. The answer is the shape (8 answers). A random third (11 pairs) is held back for testing, each shape and colour still appears in training. The shortcut: in training each colour rules out four shapes, so a network that reads the colour inputs can use them; it answers an unseen pair correctly only if it ignores colour.
- **B3**: the three-term bracket task of rounds six to eight, 486 questions, 12 possible answers, no held-back set.
- **Baselines** (`swarm/ROUND6.md`), mean over the ten seeds of the held-back set: the commonest trained answer and the nearest trained question. Sums 0.04 and 0.01; comparisons 0.39 and 0.50; calculator 0.24 and 0.12; pointer 0.25 and 0.20; shape-colour 0.02 and 0.53. (On shape-colour the nearest trained question is a hard baseline, 0.53, because pairs next to a held-back pair share its shape bits.)
- **Seeds**: 9100 to 9109 for the registered runs (a different held-back split per seed); 9000 to 9002 for a pilot, used only to find bugs and to write predictions; 9200 to 9209 (9200 to 9204 for B3) for a repeat on seeds not used before.

## Results: which parts, how big, how accurate (seeds 9100 to 9109, ten runs per cell, every one of the 500 runs learned every training question)

"Hidden" is hidden units. "Connections" is connections used to answer one question. "Billed work" is the whole bill (median), in multiply-adds. "Held-back" is the mean over runs of the share of held-back questions answered correctly. Arms: **work rule** = four parts, work score, all training questions. **Slice rule** = four parts, slice score, a quarter of the training questions taken out of training. **Work rule, quarter out** = the work rule with the same quarter taken out and unused (the fair comparison for the slice rule, which has fewer training questions). **Person** = only the part a person would pick (adding for sums and comparisons, product for the calculator, softmax group for the pointer task, gate for shape-colour), all training questions. **Person, quarter out**. **Adding only** = the squeeze recipe.

| Task (commonest / nearest) | Arm | Parts chosen (runs) | Hidden | Connections | Billed work | Held-back |
|---|---|---|---|---|---|---|
| sums (0.04 / 0.01) | work rule | product+gate 5, 2 products 2, other 3 | 2 | 81 | 1.1e7 | 0.54 |
| | slice rule | adding+group, adding+gate ... (9 of 10 contain adding or gate) | 3 | 92 | 1.7e7 | 0.38 |
| | work rule, quarter out | products (10 of 10) | 2 | 99 | 7.2e6 | 0.41 |
| | person (adding) = adding only | 3 adding (7), 2 adding (3) | 3 | 99 | 2.1e7 | 0.50 |
| | person, quarter out | 3 adding 7 | 3 | 99 | 1.8e7 | 0.28 |
| comparisons (0.39 / 0.50) | work rule | product 7, gate 2, adding 1 | 1 | 33 | 5.7e5 | 0.90 |
| | slice rule | product 4, gate 3, adding 3 | 1 | 19 | 4.0e5 | 0.76 |
| | work rule, quarter out | product 5, gate 3, adding 2 | 1 | 26 | 4.0e5 | 0.73 |
| | person (adding) | adding 10 | 1 | 19 | 1.3e5 | 0.94 |
| | person, quarter out | adding 10 | 1 | 19 | 8.5e4 | 0.85 |
| calculator (0.24 / 0.12) | work rule | products 10 (two products 6, product+gate 4) | 2 | 89 | 4.9e6 | 0.21 |
| | slice rule | product with a group, gate or adding | 4 | 93 | 4.2e6 | 0.21 |
| | work rule, quarter out | product 8 of 10 (one product) | 1 | 51 | 1.4e6 | 0.11 |
| | person (product) | products 10 | 2 | 89 | 4.3e6 | 0.26 |
| | adding only | 2 or 3 adding | 2 | 63 | 5.2e6 | 0.17 |
| pointer (0.25 / 0.20) | work rule | softmax group 10 of 10 | 3 | 44 | 3.0e6 | 0.98 |
| | slice rule | softmax group 10 of 10 | 3 | 44 | 2.3e6 | 0.99 |
| | person (group) | softmax group 10 | 3 | 44 | 4.8e5 | 1.00 |
| | adding only | 4 adding | 4 | 83 | 2.2e7 | 0.00 |
| shape-colour (0.02 / 0.53) | work rule | product 10 of 10 | 1 | 31 | 2.9e5 | 0.53 |
| | slice rule | product+gate 4, product 3, adding 2, adding+gate 1 | 2 | 32 | 4.2e5 | 0.64 |
| | work rule, quarter out | product 10 of 10 | 1 | 31 | 2.1e5 | 0.43 |
| | person (gate) | 2 gated 6, 3 gated 4 | 2 | 34 | 4.6e5 | 0.93 |
| | person, quarter out | gated neurons 10 | 2 | 34 | 3.4e5 | 0.77 |
| | adding only | adding 10 | 1 | 23 | 8.4e5 | 0.91 |

Reading it, task by task. (1) **Pointer**: the work score alone was enough; the group has the smallest cost per training step (44 connections) and the largest loss fall per unit of trial work, so it wins the first trial on 10 of 10 runs and the slice adds nothing. The rule costs 6 times the bill of the person's pick (3.0e6 against 4.8e5) because it pays for the trials of the three other kinds. (2) **Calculator**: it chose a product on 10 of 10 runs, as `pointer` and `products` found by hand. Held-back stays at the commonest-answer level with every part, the person's pick included (0.26), as in `squeeze`. (3) **Sums**: the rule's bill is about half the adding network's (1.1e7 against 2.1e7) with 2 hidden units against 3; held-back 0.54 against 0.50 (paired by seed: 6 seeds better, 4 worse, mean +0.04, not a difference I can call real). (4) **Comparisons**: the rule chose a product on 7 of 10 runs (answering 0.90, adding gets 0.94: worse on 7 seeds of 10 by 0.04 on average) at 4.5 times the bill because of the trials. (5) **Shape-colour**: the work rule's choice is wrong (0.53 against 0.93 for the gate and 0.91 for adding). The product neuron has the cheapest connection count (31) and fits fastest, and it reads the colour.

## Step 3, the two ways of scoring, and the cost of the slice

The slice has a price: it takes training questions away. Taking a quarter out of training lowered held-back accuracy on every task but the pointer task, paired by seed: sums -0.13 (7 of 10 seeds worse), comparisons -0.16 (6 worse, 4 tied), calculator -0.10 (8 worse), shape-colour -0.10 (5 worse). So the slice rule has to be compared with the work rule at the same number of training questions (`work rule, quarter out`), not with the full-data arms.

At the same number of training questions, the slice score against the work score (held-back, paired by seed, ten seeds; the repeat on seeds 9200 to 9209 in brackets): sums -0.03 [+0.12]; comparisons +0.02 [+0.09]; calculator +0.11 [0.00]; pointer 0.00 [0.00]; shape-colour +0.21 [+0.13] (6 seeds better, 3 tied, 1 worse; [5, 3, 2]). So the slice moves the rule toward gated and adding neurons on shape-colour and helps a little there (0.43 to 0.64); the other tasks show no reliable effect. Registered prediction (`parts001`): refuted, two of ten parts failed (the slice rule did not beat the work rule on sums by 1.2 times: 0.33 against 0.45 needed; and on shape-colour it answered 0.59 (median) of held-back pairs, below the 0.9 times the person's pick at the same training size, which was 0.65). The eight other parts held.

**Control (`parts006`, supported).** If the "slice" is a random quarter of the training questions that are also trained on, the rule chooses exactly the same parts as the work score on every seed of shape-colour, sums and comparisons, and held-back accuracy is identical (difference 0.00 on all 30 runs; calculator -0.01 on one run). So the gain on shape-colour comes from the slice being questions the network was not trained on, not from the extra loss term.

## Step 4, how big must the slice be (`parts002`)

Held-back accuracy of the slice rule minus the work rule at the same fraction taken out, paired by seed, mean difference (seeds better / tied / worse), seeds 9100 to 9109, then [9200 to 9209]:

| Task | quarter | tenth | twentieth |
|---|---|---|---|
| shape-colour | +0.21 (6/3/1) [+0.13 (5/3/2)] | +0.16 (4/6/0) | +0.18 (4/6/0) [+0.10 (3/7/0)] |
| sums | -0.03 (5/2/3) [+0.12 (5/3/2)] | +0.07 (4/4/2) | -0.03 (1/8/1) [+0.01 (4/4/2)] |
| calculator | +0.11 (7/3/0) [0.00] | +0.03 | -0.01 [-0.01] |
| comparisons, pointer | about 0.00 | 0.00 | 0.00 |

On shape-colour the slice helps at every size tried, down to a twentieth, which is one question out of 21. So the answer to "how big" on the one task where it matters is: not a quarter. One question was enough to push the rule away from some product choices (the runs ending with a lone product neuron fell from 10 of 10 to 6 of 10 at a twentieth), though the gain was always partial (0.69 at a twentieth against 0.93 for the person's gate on all questions). My prediction (`parts002`: the tenth and twentieth would give no gain beyond 1.2 times) was refuted on three of four parts. I do not know why one question is enough; it may be that the loss on a single unseen pair swings sharply for a part that uses the colour shortcut, and that is also why the effect is partial.

**A slice of a different kind helps where a random slice cannot (`parts004`, supported, seeds 9100 to 9109).** Here a second held-back pairing was the slice (calculator: operator equal to b + shift + 1 mod 3; pointer: answer equal to pointer + shift + 1 mod 3), so a third of the training questions are out of training. Without the slice the work rule, now with only 108 pointer questions to fit, chose a product neuron on 8 of 10 pointer runs (the group on 1, a gate on 1) and answered 0.11 of held-back pairings. With the slice score it chose the softmax group on 10 of 10 runs and answered 0.89. This is the one place in the round where the held-back part of the score changed a choice from wrong to right, and it is a slice that is held-back in kind, not a random sample. On the calculator it changed nothing that matters: 0.20 against 0.20, both at the commonest-answer level (0.24).

A longer trial (`parts005`, refuted, seeds 9100 to 9109): 600 steps instead of 150 did not stop the rule choosing a product neuron on shape-colour (10 of 10, held-back 0.41 with either score) and cost 2.5 times the billed work of the 150-step work rule (5.1e5 against 2.1e5). So the choice of part needs more than a short trial; I do not claim a longer one would work (I stopped at 600).

## Step 5, two layers (`parts003`, supported; B3, 486 questions, seeds 9100 to 9109, then 9200 to 9204)

Menu of adding and product neurons; the rule may place a new part in layer 1 or layer 2. With layer 1 only the rule learned B3 on 3 of 10 runs (8 or 9 hidden units when it did; the other seven hit the 12-part cap with a median of 99.7 percent of training questions right), and with layers 1 or 2 on 9 of 10 runs, with 7 to 11 hidden units (median 7) and 3 parts in layer 2 (median). 31 of the 35 layer-2 parts were product neurons and 4 were adding. On seeds not used: layer 1 only learned 4 of 5 (7 to 12 hidden units), two layers 4 of 5 (8 to 10 hidden). Pooled over the fifteen runs: 7 of 15 against 13 of 15 learned. A menu with only product neurons: 0 of 10 with one layer, 9 of 10 with two layers (6 to 8 hidden units, median billed work 6.9e8 against 1.0e9 for the mixed menu). So yes, the rule finds layer-2 products for a three-term task, but one layer sometimes gets there with up to 12 hidden units, so the claim is "fewer hidden units and more runs learned", not "only two layers work". Criterion note: B2 under my criterion (largest answer right) is learned by 4 one-layer product neurons, unlike the per-answer-node criterion of round six, so I used B3.

## How sure I am

- **Pointer: group on 10 of 10, held-back 0.98**, and **calculator: product on 10 of 10**: high; both repeated on seeds 9200 to 9209 and 9300 to 9304.
- **Shape-colour: the work score picks the wrong part**: high (10 of 10 on 9100 to 9109, 10 of 10 on 9200 to 9209, 5 of 5 on 9300 to 9304, held-back 0.42 to 0.53 against 0.83 to 0.93 for adding or gates). **The slice helps a little**: moderate; the effect is +0.21, +0.13 and (5 seeds) +0.11, always in the same direction but in each set with 2 or fewer seeds that go the other way; the trained-on control and the sign pattern make a chance result unlikely, the 600-step result shows it is fragile.
- **Sums and comparisons: the rule's choice is as good as adding**: moderate. Differences of 0.04 on ten seeds are inside the spread of the held-back accuracy over seeds (0.0 to 0.85 on sums).
- **Not tested**: whether a rule would find the group without being handed the slot layout; whether a rule that builds each kind to the end before scoring would pick the gate on shape-colour (my first idea in the idea log); the tasks are tiny and the five tasks were chosen by me, so "five kinds" is five examples, not five families. The pilot on seeds 9000 to 9002 was used to write the predictions, so the predictions were not blind to it. The weight decay (0.01), the wait (200), the trial length (150), the gate cost (0.01) and the group size (2 numbers) were fixed in advance and not tuned.
- Experiments: `parts001` refuted (2 of 10 parts failed), `parts002` refuted (3 of 4 parts failed), `parts003` supported, `parts004` supported, `parts005` refuted (2 of 3 parts failed), `parts006` supported.

## One command that would most quickly show me wrong (70 seconds, other seeds, writes only a new rows file)

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 2 .venv/bin/python growing_networks/work/parts/run_main.py --seeds 9400 9401 9402 9403 9404 --tag mycheck --tasks shapecolour pointer calc --arms full_work full_slice person_q addonly && .venv/bin/python growing_networks/work/parts/report.py mycheck
```
It shows me wrong if the work rule does not choose the softmax group on at least 4 of 5 pointer runs (and answer at least 0.9), or if on shape-colour the work rule is not clearly behind adding only (I claim 0.4 to 0.5 against 0.8 to 0.9), or if the slice rule on shape-colour matches the person's pick at the same training size (I claim it stays below). For a different check, `run_layers.py --seeds 9500 9501 9502 --tag mycheck --arms one_layer two_layers` (about 3 minutes) tests the two-layer claim. Delete `growing_networks/work/parts/results/rows_mycheck.jsonl` afterwards; the registered rows are `rows_main.jsonl`, `rows_pair_main.jsonl`, `rows_layers_main.jsonl`, `rows_trial_main.jsonl`, `rows_ctl_main.jsonl`.

## What I would do next

1. Score each kind after it has been built to the end (fit), by slice accuracy per unit of work (idea i270); it is the only scoring that sees the shortcut after training, and costs about four fits per task.
2. Give the product neuron a hard gate on each of its two sums with a cost on open gates, so the shortcut has a price inside the part the rule already likes.
3. Offer the softmax group without the task's slot layout, to test whether a rule can find the layout.
4. Run the rule on the whole task ladder, where every task is a different kind.

## Files

All in `growing_networks/work/parts/`: `parts.py` (the parts, the network, the rule), `run_main.py` (parts001, parts002), `run_layers.py` (parts003), `run_pair.py` (parts004), `run_trial.py` (parts005), `run_ctl.py` (parts006), `register*.py`, `report*.py`, `paired.py` (paired differences), `l2kinds.py`, `pilot*.py` (pilot, not registered), `results/rows_*.jsonl` (raw rows; the `check` files are the repeat on seeds 9200 to 9209), logs. Imports code from `work/squeeze/sq.py`, `work/brackets/data.py`, `work/pointer/` (unchanged; no bytecode written there). Nothing was committed; no weights or checkpoints exist.
