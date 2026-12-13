# Handoff: `products`, round seven

## The answer

Yes to the first half, partly to the second. Two layers of product neurons learned B2, B3 and B4 with about half as many hidden neurons as two layers of adding neurons (B2: 8 against 16, B3: 10 against 24, B4: 6 against 16) and with 8 to 40 percent fewer connections per question; training work was lower on B2 and B4 (4 times and 6 times lower) but higher on B3 (1.6 times). A growth rule can be made to choose product neurons by itself, but not with the test the earlier rule used: scoring a trial by the fall in loss per connection added kept choosing adding neurons, while scoring by fall in loss per unit of trial work (or by the fall alone) chose product neurons in 70 to 100 percent of additions and ended with the same small network as always adding products. A growth rule that was given a softmax group as one of three kinds, and whose score read pairings held back from training, chose the group on 10 of 10 runs and answered the held-back test pairings (median 1.00); what it found is which part to use, not the reuse, because the reuse was built into the part it was offered.

## What was done

All code is private and in `growing_networks/work/products/` (`pnet2.py` is the two-layer network of adding and product neurons; the one-layer network and the growth step are `growing_networks/work/pointer/pnet.py`, imported unchanged). Every network is trained full batch with Adam (learning rate 0.03) on cross-entropy, and "learned" means every question is right. "Neurons" always means hidden neurons. "Connections" means the connections used to answer one question (a product neuron with m inputs counts 2(m+1)+1, an adding neuron m+1, each answer node H+1). "Training work" means steps times questions times connections per question, as in round three. Nothing is running, no weights were written, nothing was committed.

| Experiment | Question | Seeds | Verdict |
|---|---|---|---|
| pr001 | two layers of products, B1 to B4 and the calculator | 100 to 109 | refuted (by a margin of exactly the prediction, see below) |
| pr002 | better growth-rule tests | 500 to 509 | refuted as predicted, but a different test works |
| pr003 | held-back pairings, calculator and B1 | 400 to 409 | refuted |
| pr004 | softmax circuit found, not built | 600 to 609 | supported |
| pr005 | why one layer fails: parity | 700 to 709 | supported |

## 1. Two layers of products (pr001)

Smallest total number of hidden neurons (split half and half between the layers) at which at least 8 of 10 runs learn every question. Training work is the median over runs that learned, at that size.

| Task (questions) | Adding, two layers: neurons / connections / training work | Product, two layers: neurons / connections / training work | Neurons ratio |
|---|---|---|---|
| calculator (48) | 10 / 288 / 1.1e7 | 4 / 173 / 1.0e7 | 0.40 |
| B1 (27) | 6 / 214 / 8.2e6 | 3 / 191 / 2.3e6 | 0.50 |
| B2 (243) | 16 / 684 / 3.4e8 | 8 / 564 / 8.1e7 | 0.50 |
| B3 (486) | 24 / 1068 / 8.1e8 | 10 / 712 / 1.3e9 | 0.42 |
| B4 (432) | 16 / 616 / 1.2e9 | 6 / 392 / 1.8e8 | 0.38 |

The pre-registered prediction said product needs fewer than half the adding neurons on B2, B3 and B4. On B2 it needs exactly half (8 against 16, the median per seed was 8 against 16), and on B3 10 against 20 per seed, so the strict "less than half" part failed and the verdict is refuted; the sizes are about half or better on every task. The other parts held: compute per question lower on B2, and one layer of products still fails on B2 at every size up to 64 (none of 10 runs).

Mixed layers on B2 only: product layer 1 with adding layer 2 needs 20 neurons, adding layer 1 with product layer 2 needs 10 (577 connections, work 1.3e8), a half-and-half mix in each layer needs 10 (594 connections). So the second layer is the product layer that matters; the first layer can be adding. Caveats: B3 training takes 3,675 steps median at 10 neurons with only 9 of 10 runs at that size, so it is the weakest cell; for adding-only B2 to B4 I did not test sizes below 12 / 16 / 16 (the b001 results of round five show those fail), so the adding sizes are upper bounds on the smallest; B4 adding-only learned at 16 on exactly 8 of 10 runs.

Why did one layer fail, and does the second layer fix it for the reason guessed? pr005 uses n-bit parity of +1/-1 inputs (the single term x1...xn, degree n) as the smallest three-term case. One layer of product neurons learns 2-bit parity with 1 neuron and learns neither 3-bit nor 4-bit parity at any size up to 24. Two layers of product neurons learn 3-bit and 4-bit parity with 2 neurons (10 of 10 runs). Adding-only networks need 4 and 6 neurons (two layers) or 4 and 8 (one layer). So the degree explanation holds on this case. It is the case where degree is the only difficulty; B2 also needs the operators to select the sum, product or difference, so it is evidence for the mechanism, not a proof that it is the whole reason.

## 2. The growth rule (pr002, plus a diagnosis)

Rule: start with no hidden neuron; when the loss has not fallen 1 percent in 200 steps and some question is wrong, add one neuron; at most 24 neurons; trial steps count in the work. Ten runs per cell, all learned every question. Share = product neurons as a fraction of all hidden neurons added (mean).

| Task | Rule | Share product | Neurons (median) | Connections | Work |
|---|---|---|---|---|---|
| B1 | always add | 0 | 5 | 172 | 1.5e7 |
| B1 | always product | 1.00 | 3 | 187 | 4.0e6 |
| B1 | s0: 150-step trial, fall per connection added (the old test) | 0.26 | 4 | 166 | 1.0e7 |
| B1 | s1: 600-step trial, same score | 0.35 | 4 | 163 | 1.4e7 |
| B1 | s2: 150-step trial, fall per unit of trial work | 0.76 | 3 | 187 | 5.6e6 |
| B1 | s3: 150-step trial, fall alone | 0.93 | 3 | 187 | 5.5e6 |
| calculator | always add | 0 | 7 | 188 | 4.0e7 |
| calculator | always product | 1.00 | 4 | 165 | 1.1e7 |
| calculator | s0 / s1 | 0.48 / 0.44 | 4 / 4 | 139 / 139 | 1.6e7 / 2.5e7 |
| calculator | s2 / s3 | 0.70 / 0.92 | 4 / 4 | 152 / 165 | 1.3e7 / 1.6e7 |
| pointer, 8 items, 2 values | always add | 0 | 8 | 218 | 1.9e9 |
| pointer, 8 items, 2 values | always product | 1.00 | 4 | 214 | 3.2e8 |
| pointer, 8 items, 2 values | s0 / s1 | 0.40 / 0.41 | 6 / 6 | 216 / 216 | 1.3e9 / 2.3e9 |
| pointer, 8 items, 2 values | s2 / s3 | 0.98 / 1.00 | 4 / 4 | 214 / 214 | 5.9e8 / 5.9e8 |

Why the old test chose badly (`pr002a_diagnose.py`, growing with adding neurons only and trying both kinds at each of 14 to 15 stalls, three seeds per task, trained 1,000 steps): a product neuron does not start slowly. At 25 steps its loss fall is 1.7 to 2.0 times that of an adding neuron, and at 150 steps 1.5 times on B1, 1.5 on the calculator and 2.7 on the pointer task. But it also costs more connections to add: 1.82 times on B1, 1.52 on the calculator and 1.96 on the pointer task. Dividing by the connections added cancels the advantage on B1 and the calculator (the product wins on that score at 150 steps in only 5 of 14 stalls on B1 and 7 of 15 on the calculator), so the old rule was close to a coin toss there and favoured adding. A 600-step trial does not change the ratio (the fall ratio stays 1.5 to 2.4), so a longer trial does not help; my prediction that it would was wrong. The test that works is the one that does not charge a candidate only for its own new connections: the fall per unit of trial work, where the work of a trial is the steps times questions times the connections of the whole candidate network, or the fall alone. Those two choose product neurons on 70 to 100 percent of additions and end with half the neurons of always adding on all three tasks, with work 0.37 to 0.45 times always-adding on B1 and the calculator and 0.31 times on the pointer task (1.9e9 down to 5.9e8), although still about 1.1 to 2 times the work of always adding products, because every trial is paid for. The reason the neuron count halves is mainly later, not local: a product neuron's gain over adding neurons shows up in how few are needed in total, which a per-step fall per connection cannot see.

Verdict refuted in the pre-registered form (the 600-step test did not raise the share 1.5 times; the share under s2 was not below that of s1). Caveat: the share under the old rule here (0.26 to 0.48) matches the one-third of p003, but its final sizes are better than p003's because this loop uses 10 runs and a different task seed set.

## 3. Held-back pairings with products (pr003)

Held back: every question whose operator number equals (b mod 3): 16 of 48 for the calculator, 9 of 27 for B1. Scored on held-back questions among runs that learned every trained one (10 of 10 did, in every arm). One hidden layer. Score = share of held-back questions with every answer node right, median of ten runs (range in brackets).

| Network | Calculator | B1 |
|---|---|---|
| always the commonest trained answer | 0.19 | 0.33 |
| copy the nearest trained question | 0.13 | 0.19 |
| adding, smallest size (8 / 6) | 0.25 (0.06 to 0.44) | 0.33 (0.22 to 0.78) |
| adding, twice that | 0.13 (0.12 to 0.31) | 0.22 (0.00 to 0.44) |
| product, smallest size (4 / 3) | 0.06 (0.00 to 0.19) | 0.11 (0.00 to 0.22) |
| product, twice that | 0.09 (0.00 to 0.19) | 0.22 (0.00 to 0.44) |

Products do not do better. They score at or below the commonest-answer baseline and below adding on both tasks (the prediction that products beat adding by 1.2 times failed on both). The pointer task without a softmax group scored 0.00, and the calculator and B1 here are the same story: a small flat network fits the trained pairings and says nothing reliable about the others. Even a product neuron that could form a times b does not use it for the held-back times pairings; with only 18 to 32 trained questions it fits them another way. Verdict refuted.

## 4. Can the softmax circuit be found, not built? (pr004)

Task: four items, each with four values, items and pointer one-hot (1,024 questions). The named item's value decides which group a question is in. Test-held (value equals the pointer index, 256 questions): never trained and never seen by the rule. Validation-held (value equals pointer+1 mod 4, 256): never trained, but the growth rule's score reads them. Train: 512 questions. Parts: adding neuron, product neuron, softmax group (two score numbers per position, outputs one per value). Growth rule: on a stall try a 600-step copy of each available kind and keep the one with the largest fall in loss over train plus validation-held questions per connection added. Test score = share of test-held questions right, median of runs that learned every trained question (10 of 10 runs learned in every growth arm).

| Arm | Test score (median, range) | Learned | Notes |
|---|---|---|---|
| commonest answer / nearest trained question | 0.25 / 0.13 | | baselines |
| 16 adding neurons / 8 product neurons | 0.00 / 0.00 | 10 / 10 | flat networks |
| one group, keys and pass-along map reused at every position (fixed, built) | 1.00 (1.00 to 1.00) | 10 | 94 connections |
| one group, keys reused, pass-along map per position | 0.25 (0.00 to 0.75) | 7 | |
| one group, free keys, pass-along map reused | 1.00 (1.00 to 1.00) | 10 | 80 connections |
| one group, nothing reused | 0.25 (0.00 to 0.50) | 9 | 128 connections |
| grown, three kinds, group with reuse, score reads validation-held | 1.00 (0.95 to 1.00) | 10 | group chosen on 10 of 10, one group, 94 connections |
| grown, three kinds, group without reuse | 0.16 (0.00 to 0.48) | 10 | group chosen on 10 of 10 |
| grown, adding and product only | 0.00 (0.00 to 0.04) | 10 | 3 parts, 101 connections |
| grown, as the first but score reads train loss only | 0.00 | 10 | never chose the group (adding, one product at times) |

Findings. (1) What produces the generalisation is sharing the pass-along map across positions: sharing it with free keys gives 1.00 (10 of 10), sharing the keys but not the map gives 0.25, and sharing nothing gives 0.25. The shared key circuit by itself is not needed at four positions (free keys have a k-by-d table, which will not scale to many positions, so I would not read this as "keys are never useful"). (2) A growth rule picks the group when its score reads held-back pairings (10 of 10 runs) and does not when it reads only the training loss (0 of 10 chose it), so the held-back pairings in the score are what pulls the group in. (3) What was not found: the reuse itself. The group kind I offered already contains the reuse, and giving the same rule a group without reuse gives 0.16. So the answer to "found, not built" is: the choice of the part can be found by a rule that has seen what generalises; the reuse of one circuit at several places is still built. Compute and memory: the shared-map group answers with 94 connections per question and a stored-number count that does not grow with the number of positions (2 x 2 x 3 + 16 + 4 numbers); the 16 adding neurons use 404 connections and answer 0.00 on the test pairings.

Caveats. The validation pairings are the same kind as the test pairings (value equals pointer index plus one against pointer index), so the rule has seen a close cousin of what it is tested on; I did not test a rule that sees a different kind of held-back set. Only one task, four positions, ten runs per arm. The `grow_ss_noval` arm trains until the train loss is zero and was slow (about 1.7e8 work against 2.8e7 for the arm that chose the group).

## 5. The definitions (posted on the board as a proposal)

In the terms of `wiki/Formal definitions.md`.

**Product neuron.** A neuron v that reads the values z of a set of source nodes (every input and every earlier hidden neuron it may read, m of them). Stored: two weight vectors u and v of length m, and two biases c and e, so 2(m+1) numbers (memory). Computed: p = u.z + c, q = v.z + e, output a_v = p q. There is no activation function (the identity). Gradient, with d the loss derivative with respect to a_v: dL/dp = d q, dL/dq = d p, dL/du = sum over the questions of z (d q), dL/dc = sum of d q, and the same for v, e with p. This was checked against finite differences by `pointer` (largest difference 1.7e-8). Compute per question: 2(m+1) multiply-adds for the two sums plus 1 for the product, which is 2(m+1)+1 "connections" as counted here (an adding neuron costs m+1 and also a tanh); backward about twice the forward. The product neuron is the existing gate of section 9 with three changes: the multiplier psi is the identity, the activation function phi is the identity, and the gate reads the same sources as the sum instead of a chosen set of gate inputs. So the smallest change to the formal language is to let the gate's psi and phi be identity and allow a bias on the gate sum (the code's gate already has one) and gate sources equal to all sources. Hidden-reads-hidden is already allowed (section 1), which is all two-layer products need.

**Softmax group.** A group of g neurons with ordinary sums z_1..z_g. Stored: nothing new (the members' weights and biases only). Computed: s_j = exp(z_j) / sum_l exp(z_l); outputs are positive and add up to one. The group has one output per member, so an activation function of a group instead of a single node, which means section 1's "phi_v per node" has to become "phi_G per group of nodes". Gradient: dL/dz_j = s_j (d_j - sum_l s_l d_l), where d_j is the loss derivative with respect to s_j. Compute: g exponentials, g-1 additions, g divisions per question, counted as about 3g operations (I counted g units in earlier rounds, which understates it); backward about 2g. Memory: 0 extra. A softmax group makes every member active (nothing is exactly zero), so it is not sparse. The pass-along step is a product connection summed over the group: c_v = sum_j s_j a_(j,v), a weight-1 multiplication of the share by an activity (not by a weighted sum), g multiplications per output, which can be written as a product neuron whose first sum is a single share and whose second is a single item value, with the sum over j done by the answer node's own weighted sum.

**The smallest form of "reuse one circuit at several places".** One idea only: **tied weights**. A tying map assigns every stored number of a set of connections a shared identifier, so that all connections with the same identifier hold one number. Memory counts distinct identifiers. The forward pass is unchanged. The gradient of a shared number is the sum of the gradients of all its uses. Compute is unchanged (it is paid at every place). A "place" then needs a way to give each copy its own input: the node vector of section 1 already can hold the position code, so no new component is needed there. In my measurement, tying the pass-along map across positions is what gave 1.00 on held-back pairings; tying the keys was not needed (four positions). A growth step "make this part a template and instantiate it k times with tied numbers" would be the rule that finds reuse; I did not build it.

## How sure I am

Sure of the size ratios in section 1 (ten runs per cell, but all on the tuning seeds 100 to 109, no re-check yet on other seeds), moderately sure about the compute and work comparisons (B3 is a weak cell, and the adding sizes are upper bounds). Sure of the growth-rule test result for the pointer task and B1 (clear margins on ten seeds), less so for the calculator, where all rules end with 4 neurons and differ by about 30 percent in work. Sure of the held-back result on the calculator and B1 (all arms low and similar), and sure that sharing the pass-along map matters in pr004 (1.00 on 10 of 10 against 0.25), but only on one four-position task. The parity result shows the degree mechanism on the smallest case, not on B2.

**One command that would most quickly show this wrong, other seeds, under ten minutes (about 3 minutes for B2 and B1):**
`TASKS=B2,B1 taskset -c 3 .venv/bin/python growing_networks/work/products/pr001_verify.py 900 901 902 903 904 905 906 907 908 909`
It is wrong if two layers of 8 product neurons learn B2 on fewer than 8 of 10 new seeds, or if two layers of 8 adding neurons learn it on 3 or more. I ran it on seeds 900 to 909 (3.7 minutes): product 8 learned B2 on 10 of 10, adding 8 on 0 of 10; product 3 learned B1 on 10 of 10, adding 3 on 0 of 10. (Adding at 16 neurons learned B2 on 9 of 10 of those seeds, as before.)

## Files

`growing_networks/work/products/`: `pnet2.py` (network), `pr001_two_layers.py`, `pr002_growth.py`, `pr002a_diagnose.py`, `pr003_held_back.py`, `pr004_found_softmax.py`, `pr005_parity.py`, `pr001_verify.py`, the `*_results.json` and `*.log` files, the `register_*.py` files, `run*.sh` queue scripts. Notes in `swarm/agents/products/notes.md`.

## What I would do next

Test the two-layer product networks on B5 and on the one-network milestone (does one network of product neurons teach B1 to B4 in turn for less compute?). Give the growth rule a tie-weights step so reuse is found rather than offered. Check the pr004 result on eight or more positions and with a validation set of a different kind.
