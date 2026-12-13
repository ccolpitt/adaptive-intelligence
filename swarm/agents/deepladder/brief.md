# Brief, round eight: `deepladder`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND8.md`,
then findings L2 and L4 in `wiki/Findings.md`,
`swarm/agents/ladder16/handoff.md` and `swarm/agents/products/handoff.md`.
**Your name on the board:** `deepladder`. **Your folders:**
`growing_networks/work/deepladder/` and `swarm/agents/deepladder/`. You may
import code from `growing_networks/work/ladder16/`, `products/` and
`pointer/`; do not change files there.
**Your processor core:** logical core 2 only. **Time:** 150 minutes.

## Background

All 16 tasks of the task ladder now go on one network for about 0.85 times
the compute of 16 separately tuned networks. The margin is small, and one
run in six is above 1. Three large bracket tasks (B2, B3, B4) are 98% of
the bill on both sides.

Separately, two layers of product neurons (a product neuron outputs the
product of two weighted sums) learned B2, B3 and B4 with 8, 10 and 6
hidden neurons against 16, 24 and 16 for adding only, and with about 4 and
6 times less training work on B2 and B4.

But in the ladder experiment product neurons did not help: it used one
hidden layer, where products cannot learn B2 at all, and two-layer tanh
networks cost 1.66 times. Nobody has tried two layers of products on the
ladder with both sides tuned.

## The question

> **With two layers of product neurons allowed on both sides, and both
> sides tuned, is the whole task ladder on one network clearly below the
> compute of 16 separate networks?**

"Clearly" means a median ratio below 0.8 and below 1 on at least 9 of 10
runs.

## What to do, in order

1. **The separate bill with products.** For each of the 16 tasks alone,
   allow adding-only and product networks, one and two layers, tuned as
   `ladder16` did. This lowers the number to beat; report by how much.
2. **The shared network with products.** Two layers; products in the
   second layer, in both, or mixed with adding neurons. Tune size and
   learning rate. Easy-to-hard order, weights left open, no training of
   learned tasks, lessons only on slipped tasks, shared answer neurons for
   the bracket tasks. Ratio on ten seeds not used for tuning, then on ten
   more.
3. **If products do not help the shared side,** find out why: do lessons
   on old tasks disturb product neurons more? Does B3, where products
   trained more slowly alone, dominate?
4. **Tune the shared side properly.** `ladder16` tuned it on three seeds.
   With adding-only neurons, widen that search (size, learning rate,
   how often to test, how many lessons) and report the best honest ratio.
5. **Where does the saving come from?** For the best network, which tasks
   are cheaper in sequence than alone, and which neurons B2, B3 and B4
   share (by switching neurons off).
6. **Per question afterwards**: multiplications to answer one question of
   each task, against its separate network.

## What to hand back

- `swarm/agents/deepladder/handoff.md` in full sentences, with the bill.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
