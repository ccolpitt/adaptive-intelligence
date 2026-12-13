# Handoff: `pointer`, round six

## The answer

Yes on the pointer task and the small calculator tasks, no on the three-term bracket task. A true product of two
weighted sums (a "product neuron") makes a network that is about half the size of an adding-only network on the pointer
task and on the calculator and B1, and a trained network that is allowed to keep either kind keeps product neurons.
But three limits matter: a growth rule scored on compute chose adding neurons more often, not product neurons; a product
neuron fails when the pointer is given as a binary code; and one layer of product neurons did not learn B2 at all up to
48 neurons in 8,000 steps. The softmax group (an activation function that turns a group of scores into shares adding up to
one) is what lets the size stay fixed as the number of items k grows, and it is the only arm that answered held-back
combinations.

## What was done, and what came from when

Private code (not network 0.3): `growing_networks/work/pointer/pnet.py` (adding, gate and product neurons, loss, fit) and
`attn.py` (the softmax group). The gradient of the product neuron and the gate matches finite differences (largest
difference 1.7e-8; autograd against the exact formula 7e-15). Every network is one hidden layer, trained full-batch with
Adam (learning rate 0.03) and cross-entropy, and "learned" means every question is right.

| Step | Experiment | Run | Verdict |
|---|---|---|---|
| 2 smallest network per kind | p001 | before restart | refuted (see below) |
| 4 softmax group | p004 | before restart | supported |
| 3 keeps | p002 | before restart; verdict computed after | supported |
| 3 growth rule | p003 | before restart; verdict computed after | refuted |
| 6 held-back | p006 | k=4 and k=8 softmax before; k=8 sigmoid seeds 405-409 after | supported |
| 3 control, no penalty | p007 | after restart | supported |
| 5 calculator and B1 | p005 | after restart | refuted (B2 half) |

Before restart, step 7 (the proposal) had not been written; it is below and was posted after. I re-ran one earlier headline
on seeds not used before (900 to 904, `verify.py`): a 4-neuron product network learned the k=8, two-value pointer task on
5 of 5 seeds, a 4-neuron adding network on 0 of 5, an 8-neuron adding network on 4 of 5 (p001 had 10 of 10), and the
softmax group with d=3 learned k=8 with three values on 5 of 5. These matched.

## Table: smallest network per kind (seeds 100 to 109, at least 8 of 10 runs learn every question)

Neurons = hidden neurons. Connections = connections used per question (what one answer costs). Training work = steps times
questions times connections, median of the runs that learned (multiply-adds, as in round three). Pointer given as one-hot
for the flat kinds; the softmax group gets a 3-bit position code and its size is d (the length of the query and key).

| Task (k items, V values) | Adding: neurons / connections / training work | Gate: same | Product: same | Softmax group: d / connections |
|---|---|---|---|---|
| k=2, V=2 | 2 / 20 / 1.2e4 | 2 / 28 / 1.1e4 | 1 / 19 / 7.6e3 | 1 / 19 |
| k=4, V=2 | 5 / 77 / 4.9e5 | 4 / 86 / 4.1e5 | 2 / 60 / 2.9e5 | 2 / 50 |
| k=8, V=2 | 8 / 218 / 1.6e8 | 8 / 298 / 6.9e7 | 4 / 214 / 3.3e7 | 3 / 125 |
| k=2, V=3 | 4 / 51 / 1.5e5 | 4 / 67 / 1.2e5 | 2 / 47 / 6.3e4 | 1 / 23 |
| k=4, V=3 | 8 / 163 / 3.0e7 | 7 / 185 / 3.1e7 | 4 / 155 / 5.0e6 | 2 / 56 |
| k=8, V=3 | not run (too slow) | not run | not run | 3 / 135 |

Reading it: adding grows 2, 5, 8 neurons for k = 2, 4, 8 (V=2), product 1, 2, 4, and the softmax group d = 1, 2, 3 (the
code gets one bit longer each time k doubles, so d is not fixed here; the number of stored numbers 2dT+1+V is nearly flat,
but d still rose). At k=8 the product network has the same connections per question as the adding network (214 against
218) but half the neurons and a fifth of the training work. The softmax group needs 40 percent fewer connections per
question. The gate has more connections than adding and saves only training work at k=8 (and at k=4, V=2). Compute per
question grows about with the square of k for the flat kinds and about with k for the softmax group.
A product neuron given the pointer as a binary code (p004) learned nothing at k=4 or 8 up to 32 neurons; it needs the
pointer as one input per item.

## Does the network choose it? (step 3)

- p002: starting with 8 adding and 8 product neurons, an L1 cost on every weight (0.001), 3,000 steps, then removing every
  neuron that is not needed: 10 of 10 runs kept product neurons only (median 7 of 8 at k=8 with two values; 0 adding
  neurons kept in all 40 runs at both penalties). Verdict supported.
- p007 (control, no penalty at all, seeds 200 to 209): the same, 7 product neurons kept and 0 adding. Supported, so the
  penalty is not the cause. Caveat: removal is greedy without retraining, and the product neurons kept (7) are more than
  p001's smallest needed (4), so this shows which kind survives, not the smallest network.
- p003, growth on a stall scored on work, six seeds (300 to 305): the rule that tried one adding and one product neuron for
  150 steps and kept the one with the larger loss fall per connection added chose product neurons in a third of its
  additions (median share 0.33, predicted 0.7), and ended no smaller and no cheaper than always adding product neurons
  (k=8, two values: 6 neurons and 1.2e9 work, against 4 neurons and 3.5e8 for always product, and 8 neurons and 2.1e9 for
  always adding). Verdict refuted. A 150-step trial favours the cheaper adding neuron. The rule that adds only product
  neurons was the best of the three. Six seeds, not ten.

## Held-back combinations (step 6, p006)

Every question whose named item has value (pointer mod 3) was left out of training (a third of all questions). Score =
share of held-back questions with every answer node right, among runs that learned all trained ones.

| Network | k=4 | k=8 |
|---|---|---|
| always the commonest trained answer | 0.25 | 0.25 |
| copy the nearest trained question | 0.20 | 0.26 |
| adding, gate, product (smallest and twice that) | 0.00 (product small: one run 0.009) | not run |
| softmax group, d=3 | 1.00 on 10 of 10 | 1.00 on 10 of 10 |
| sigmoid per score, d=3 | median 1.00 (range 0.93 to 1.00) | learned 0 of 10 |

The flat networks score below the floor because the held-back answer value is never the right answer in training for that
pointer, so they never say it. Caveat: the softmax group has the weight sharing across positions and the position codes
built in. That is the part a "selection circuit" is supposed to have found for itself, so this shows what the building block
can do, not that it arises unaided.

## Calculator and B1 (step 5, p005, seeds 100 to 109, one hidden layer, up to 8,000 steps)

| Task | Adding | Gate | Product (both sums read all inputs) | Product, second sum reads only operators |
|---|---|---|---|---|
| calculator (48 questions) | 8 neurons, 213 connections | 8, 253 | 4, 165 | none up to 48 |
| B1 (27 questions) | 6, 205 | 6, 235 | 3, 187 | none up to 20 |
| B2 (243 questions) | 20, 772 | 16, 748 | none up to 48 | none up to 48 |

The product pays on the calculator and B1: half the neurons, 9 to 23 percent fewer connections, and training work 0.59
(calculator) and 0.29 (B1) of adding. It fails on B2. One layer of product neurons forms a product of two sums, which is
degree two, and B2 has three terms; I did not test this explanation (a second layer of product neurons would). The
gate does not pay except on B1 training steps and B2 size. Not the two-layer networks of `brackets`, so sizes are not
comparable with b001.

## What an attention head would need, in the terms of Formal definitions section 9 (the proposal)

Present: the gate (multiplies a whole neuron by a number), activation functions per neuron, connections with delay, cost
per connection. Missing, smallest additions in order:
1. **Product connection**: a neuron whose output is (u.x + c)(v.x + e). Exact gradient, two stored numbers per input
   (the second sum is a second set of weights), compute 2(D+1)+1. Equivalent to a connection whose weight is set by another
   neuron. This was enough for the pointer, calculator and B1.
2. **Group activation (softmax)**: an activation function over a group of neurons, s_j = exp(z_j)/sum_l exp(z_l), outputs
   positive and adding up to one. Counts k units of compute.
3. **A shared module over positions**: the same small score circuit (query from the pointer, key from the position) applied
   at every item, so the stored numbers stop growing with k. The network did not find this itself; it is a building rule
   about reuse, which the project has no component for yet.
4. **A pass-along step**: the sum over items of share times content. It is a product connection summed over a group.
Whether a growth rule can reach 2 to 4 on its own is untested; p003 shows the growth rule does not even choose product
neurons well.

## How sure, and the check

Sure that the product beats adding on size for one-hot-pointer selection and on the calculator and B1 (ten seeds each, a
re-check on five new seeds matched). Moderately sure the softmax group is what gives the held-back result (k=4 and k=8, 10
of 10 each) but it has sharing built in. Not sure about B2 (one explanation, untested). The growth-rule result is six
seeds.

Command that would most quickly show this wrong, 35 seconds, other seeds accepted:
`taskset -c 4 .venv/bin/python growing_networks/work/pointer/verify.py 910 911 912 913 914`
It is wrong if the 4-neuron product network does not learn k=8 on at least 4 of 5 seeds, or the 4-neuron adding network
learns on more than 1.

## Files

All in `growing_networks/work/pointer/`: scripts p001 to p007, `*_results.json`, logs (`p00?_after.log` are post-restart),
`chain3.sh` (post-restart queue), `verify.py`. Nothing is running. No weights are written.
