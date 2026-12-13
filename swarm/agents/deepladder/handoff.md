# Handoff, round eight: `deepladder` (17:53 to about 19:45 UTC, 2026-12-13, logical core 2)

Nothing is running. Code, rows and logs: `growing_networks/work/deepladder/` (no weights saved).

## The answer

**No. With product neurons allowed on both sides and both sides tuned, the whole ladder on one network is not clearly below 16 separate networks.** Allowing products makes the separate bill about 0.85 times lower (1.65e9 to 1.31e9 multiply-adds, median over 10 seeds), and the best shared network, which is still adding-only and one layer, then costs a median of 0.95 times that bill over 30 seeds (below 1 on 22 of 30), against 0.68 (30 of 30 below 1) if the separate side is held to adding neurons. Every shared network with products or two layers costs 2 to 5 times the separate bill. "Clearly" (median below 0.8 and below 1 on 9 of 10) is met only against the weaker, adding-only separate bill.

## What was designed and what was found

The 16 tasks, the learner and the cost ledger are ladder16's (copied to `dl.py`, with product share chosen per layer). I chose the grids, the held-out seeds and the rule "best tuned product variant". Everything below is a measurement.

## Definitions

- **Compute** counts multiply-adds. A question costs the connections it uses (a product neuron with m inputs counts 2(m+1)+1, an adding neuron m+1); a training step costs 3 times that over the task's questions; tests, lessons on old tasks and failed attempts all count. Same ledger on both sides.
- **Separate bill** is the sum over the 16 tasks, each on its own network at its own tuned setting. **Ratio** is the shared network's compute divided by the separate bill of the same seed.
- **Tuning** used seeds 7100 to 7102 (three runs), the separate settings were then walked from cheapest up until one learned on 20 validation seeds (7200 to 7219). **Held-out seeds**: 9200 to 9209 (set A, registered), 9300 to 9309 (set B, replication), 9400 to 9409 (set C, the check command's rerun). None was used for tuning.
- Separate side: only B2, B3, B4 were retuned here (layers 1 or 2; product share per layer 0, half, all; rate 0.03, 0.1, 0.3; size 6 to 64). The other 13 tasks use ladder16's adding-only settings on both sides, because they cost under 1 percent of the bill; products could lower that by at most that much.

## 1. The separate bill with products (`dl-001`, supported)

| Task | Adding only (setting, median compute) | Products allowed (setting, median compute) |
|---|---|---|
| B2 | 1 layer, 40 neurons, rate 0.1: 1.55e8 | 2 layers (20 neurons, all of layer 2 products), rate 0.1: 1.20e8 |
| B3 | 1 layer, 48, rate 0.1: 7.4e8 | 2 layers (32, layer 2 products), rate 0.1: 6.2e8 |
| B4 | 1 layer, 64, rate 0.1: 7.2e8 | 2 layers (16, layer 2 products), rate 0.03: 5.1e8 |
| All 16 tasks, seeds 9200 to 9209 | **1.65e9** (all learned 10 of 10) | **1.31e9** (10 of 10); median per-seed ratio 0.85 |

The bill to beat falls by 15 percent (0.85 on set A, 0.74 on set B, 0.80 on set C). Products help B2, B3 and B4 alone; in the first tuning pass the three tuned medians summed to 1.0e9, but held-out seeds give 1.3e9, so tuning on three seeds flatters the cheapest setting (idea i257).

## 2. The shared network with products (`dl-002`, refuted)

All variants: easy-to-hard order, weights open, no training of learned tasks, lessons on slipped tasks only (worst 2), B1 to B4 share one answer group. Median over set A of compute and of the ratio to the products-allowed separate bill (the number the question asks about). Tuned size and rate on seeds 7100 to 7102, sizes 24 to 96 (and 12 to 20 for the products), rates 0.01 to 0.3.

| Shared network | Tuned compute (tuning seeds) | Set A compute | Ratio to separate with products, set A | Below 1 |
|---|---|---|---|---|
| One layer, adding, 80 neurons, rate 0.07, 3 lesson tasks (`shared_wide`) | 1.10e9 | 1.29e9 | **0.98** (0.63 to 1.33) | 7 of 10 |
| One layer, adding, ladder16's grid (64, rate 0.1) | 1.23e9 | 1.42e9 | 1.08 | 4 of 10 |
| Two layers, adding | 3.10e9 | 3.0e9 | 2.31 | 0 of 10 |
| Two layers, products in layer 2 (all) | 3.79e9 | 3.77e9 | 2.83 | 0 of 10 |
| Two layers, products in half of layer 2 (**best tuned product variant, the registered arm**) | 3.15e9 | 4.94e9 | 3.81 | 0 of 10 |
| Two layers, products in half of each layer | 3.46e9 | 3.92e9 | 3.10 | 0 of 10 |
| 48 adding then 8 product neurons (tuned only at 4 settings) | 4.55e9 | 5.8e9 | 4.66 | 0 of 10 |
| Products everywhere, two layers (tuned only; 24 neurons, rate 0.03) | 9.2e9 | not run | | |

Every network learned all 16 tasks on every question in every run (10 of 10). Registered prediction (median below 0.8, below 1 on 9 of 10, all right on 9 of 10) fails for the product arm by a factor of about 4.7.

## 3. Why products do not help the shared side (`dl-004`, refuted on its numbers, answer below)

I registered two readings: lessons disturb products more, or the cost is size. Measured on set B (not looked at before): lessons take 0.38 of compute in the two-layer product network and 0.345 in the two-layer adding network (higher, as predicted), but the B4 stage takes 350 steps against 265 (1.3 times, below the 1.5 predicted), so the registered test fails. What the numbers say:

- Lessons are not the cause: they are 35 to 42 percent of compute in every variant, including the one-layer adding network (0.35).
- **The cost is mainly the second layer, with products adding to it.** One layer of adding neurons costs 1.3e9, two layers of adding neurons 3.0e9, two layers with products 3.8e9 to 4.9e9 (set A). On B2 alone a 20-neuron product network learns in 1.2e8; in the shared network the same task costs 3.7e8 (the network is 32 to 56 neurons, since it must hold 16 tasks, and each training step is charged at that size).
- B3 is where products are slowest to learn in sequence (stage cost 1.0e9 shared against 6.2e8 alone with products), and B4 takes 350 to 500 steps in the shared product network against 120 to 175 in the one-layer adding network.
- Small shared product networks (12 to 20 neurons) learn the ladder but cost more (4e9 to 7e9), because steps grow faster than size shrinks.

## 4. Tuning the shared side harder with adding neurons (`dl-003`, refuted: median 0.83, not below 0.8)

Widened search: size 48 to 128, rate 0.04 to 0.2, test interval 5 to 40, lessons on 1 to 6 old tasks. Best on 3 seeds: 80 neurons, rate 0.07, test every 10 steps, 3 lesson tasks; on 10 tuning seeds the top 8 configurations were within 1.14e9 to 1.27e9, so test interval and lesson count change little. Ratio to the adding-only separate bill, median: **0.83 on set A (0.41 to 0.96, below 1 on 10 of 10), 0.67 on set B (0.58 to 0.93, 10 of 10), 0.63 on set C (0.42 to 0.94, 10 of 10); 0.68 over all 30, below 1 on 30 of 30**. This beats ladder16's 0.84 (17 of 20) and its tuned-on-three-seeds grid in this round (0.78 over A and B, 18 of 20). The registered prediction (below 0.8 on set A) failed narrowly; the two further seed sets are below 0.8. All tasks right in 30 of 30 runs.

## 5. Where the saving comes from (set A and B medians; analysis on seeds 9200 to 9202, `analysis_wide.log`)

Compute for each task's own stage in sequence against the same task alone (adding-only separate network):

| Task | Alone | In sequence | Sequence / alone |
|---|---|---|---|
| B2 | 1.55e8 | 1.32e8 | 0.85 |
| B3 | 7.4e8 | 2.9e8 | **0.40** |
| B4 | 7.2e8 | 7.7e8 | 1.07 |
| all the other 13 tasks together | 8e6 | 4e7 | about 2.5 to 28 times each |

So the whole saving is B3 (and a little of B2). The small tasks cost more in sequence because every training step and test is charged at 80 hidden neurons; they are 3 percent of the shared bill.

Which neurons B2, B3 and B4 share (switch one hidden neuron off at a time and see whether any question of the task goes wrong, three seeds): B2 needs 30 to 55 of 80 neurons, B3 66 to 77, B4 57 to 74. **Nearly all neurons B2 needs, B3 and B4 also need** (B2 and B3 overlap in 30 to 52, B3 and B4 in 53 to 65, all three in 30 to 51), and the three together use 71 to 78 of 80 neurons. Single switch-off undercounts need for the small tasks (copy, not, and, or, same, different show 0 to 8 needed neurons because they also use the direct input-to-answer connections and many neurons are interchangeable), so the bracket numbers are reliable and the small-task numbers are not.

## 6. Multiplications to answer one question (forward pass, seed 9200; shared network dense, 80 neurons)

| Task | Shared network (all neurons) | Separate network (adding, tuned) |
|---|---|---|
| copy, not | 242 | 26 |
| and, or, same, different | 323 | 35 |
| expr3 | 566 | 62 |
| equal, less, one_more | 647 | 71 to 103 |
| add | 995 | 147 |
| calc | 1784 | 608 |
| B1 | 1784 | 440 |
| B2 | 2249 | 1209 |
| B3 | 2435 | 1539 |
| B4 | 2342 | 1910 |

So the shared network answers a bracket question for 1.2 to 1.9 times, and a small-task question for about 7 to 9 times, the multiplications of the separate network. The saving is in training, not in answering. Counting only neurons a task needs would make B2 to B4 about equal to separate (B2 1495, B3 2351, B4 1937 in seed 9200), but that is an estimate (no network was trained to skip the others) and I have not run it.

## Experiments (registered before they ran)

- `dl-001-separate-bill-products`: **supported** (0.85 against prediction below 0.9).
- `dl-002-ladder-with-products`: **refuted** (product arm ratio 3.81; its all-right 10 of 10).
- `dl-003-tuned-adding-only-ladder`: **refuted**, narrowly (0.83 median against below 0.8; below 1 on 10 of 10; all right 10 of 10).
- `dl-004-why-products-lose-shared`: **refuted** (lessons share higher, B4 steps 1.3 times not 1.5 times). Registered after I had seen the set A numbers, tested on set B.
- Not registered: set B and set C for the headline (replication), the analysis in 5 and 6, the tuning sweeps.

## How sure I am

Fairly sure of the direction: (a) shared with products or two layers is 2 to 5 times separate, with 10 of 10 on three variants and the gap larger than any seed spread; (b) one-layer adding shared beats adding-only separate in 30 of 30 runs (median 0.68); (c) against the separate side with products the ratio is around 0.95 and below 1 in 22 of 30 runs, so "clearly below 0.8" is not met. Less sure of the exact figures: per-run ratios range from 0.41 to 1.51 and are driven by how many steps B2 to B4 happen to take. Caveats: only B2 to B4 (plus B1 and calc, ladder16's settings) were retuned on the separate side; the all-product two-layer shared network and the 48+8 split were tuned on a thin grid (and not run on held-out seeds for the all-product case); the shared product sweeps used one learning rate family and no initial-size changes; the separate side's min over noisy candidates is flattering, so the true ratio is, if anything, slightly lower than reported.

## Command that would most quickly show me wrong (other seeds, about 35 seconds, writes only `verify_<tag>.jsonl`, not the registered files)

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 taskset -c 2 .venv/bin/python growing_networks/work/deepladder/final.py seeds:9500,9501,9502,9503,9504,9505,9506,9507,9508,9509 verify_9500.jsonl sep_add,sep_any,shared_wide && .venv/bin/python growing_networks/work/deepladder/report_all.py verify_9500.jsonl
```

It prints both ratios. I am shown wrong if the median ratio to `sep_any` falls below 0.8 with below 1 on 9 of 10 (the answer "no" is wrong), or if the ratio to `sep_add` is at or above 0.9 (the headline 0.68 is wrong).

## Next

1. Train a shared network that computes only the neurons a task uses (gates, from round seven), so a large shared network costs per question what a small one does; products might pay there (idea i255).
2. Tune both sides on 10 seeds, not 3, and retune B1 and calc with products.
3. Test B3 before B2 and different bracket orders; the whole saving is B3 (idea i256).

## Files

`dl.py` (learner and ledger; product share per layer, uneven layer sizes), `sweep_sep.py`, `validate_sep.py`, `sweep_shared.py`, `sweep_wide.py`, `sweep_wide2.py`, `sweep_val_wide.py`, `sweep_asym.py`, `sweep_small.py`, `choose.py`, `final.py`, `report_all.py`, `both.py`, `pertask.py`, `diag.py`, `analysis.py`, `register.py`, `register4.py`; rows `sweep_*.jsonl`, `final_A.jsonl`, `final_B.jsonl`, `verify_9400.jsonl`, `chosen.json`, `sep_chosen.json`, logs. `sweep_asym` was stopped early (4 settings); `sweep_shared.py l2_11` was replaced by `sweep_small.py` (stopped before the learning rate 0.3 rows). The first run of `validate_sep.py` had a bug (all candidates counted as adding-only); it was killed and rerun, and `validate_sep.log` holds the rerun.
