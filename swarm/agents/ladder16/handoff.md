# Handoff, round seven: `ladder16` (15:37 to about 17:40 UTC, 2026-12-13, logical core 0)

Nothing is running. Code, rows and logs: `growing_networks/work/ladder16/` (no weights saved).

## The answer

**Yes, narrowly, and not with the learner the brief asked me to start from.** One network of 64 hidden neurons in ONE hidden layer, taught all 16 ladder tasks in easy-to-hard order with weights left open, one answer group shared by B1 to B4, no training of tasks already learned and lessons only on slipped tasks, used a median of 1.36e9 multiply-adds against 1.65e9 for 16 separately tuned networks: a median ratio of **0.79** (range 0.48 to 1.12), below 1 on 8 of 10 runs, every task right on every question in 10 of 10 runs (seeds 8000 to 8009, not used for tuning). On ten further seeds (9000 to 9009) the median ratio was **0.90** (0.76 to 1.10), below 1 on 9 of 10. Over all 20 seeds the median is 0.84, below 1 on 17 of 20. So the saving is real but about 10 to 20 percent, and "clearly below 0.9" holds on the first seed set and sits exactly on the line on the second.

## Definitions

- Compute counts multiply-adds. One forward pass of one question costs C, the connections it uses (only the inputs that task uses; constant inputs are folded into biases): hidden tanh neuron (inputs+1); answer group (answers) x (hidden + task inputs + 1). A training step on q questions costs 3 C q; a test costs C q. Training, lessons on old tasks, tests (every 10 steps, all tasks so far) and stage-start tests all count; failed attempts count. Same ledger on both sides. Ledger is mine (`l16.py`), private code, not network.py 0.3.
- Task data: the 16 ladder tasks, binary numbers, 31 inputs (`r3_climb.build_rung`). Right = every answer node has the right sign on every question. At most 8,000 steps per task or stage. Adam, full batch, cross-entropy.
- Separate side (`l16-001`): each task alone, one or two hidden layers, learning rate 0.01, 0.03, 0.1 and 0.3, sizes 128 down to 2, three tuning runs (seeds 7100 to 7102) all right, then the cheapest setting that also learned on 20 validation seeds (7200 to 7219). I added rate 0.3 because the cheapest rate was at the 0.1 edge of the brief's grid. For tasks other than B2 to B4 I excluded sizes below 8 and rate 0.3, because those cheapest settings failed on 4 of 160 evaluation runs (the bill is below 1e7 there, so this costs the separate side nothing visible). Settings chosen: B2 32 neurons, B3 96, B4 64, all one layer, rate 0.1. Tuned bill 1.65e9 (all 16 learned in 10 of 10 runs) against 2.26e9 for a fixed recipe of one layer of 40 neurons at rate 0.03 (0.73 times).
- Shared side: tuned the same way (sizes 24 to 128, rates 0.01 to 0.3, three tuning runs): one layer, 64 neurons, rate 0.1.

## The bill (medians over seeds 8000 to 8009; separate at tuned settings, shared in sequence)

| Task | Alone: steps, compute | In sequence: steps, compute | Running total alone | Running total in sequence |
|---|---|---|---|---|
| copy | 10, 1.6e3 | 10, 1.2e4 | 1.6e3 | 1.2e4 |
| not, and, or, same, different | 5 to 20, about 1e4 each | 5 to 10, about 3e4 each | 3.6e4 | 1.6e5 |
| expr3 | 10, 6.2e4 | 15, 7.0e5 | 9.7e4 | 8.5e5 |
| equal | 65, 9.2e5 | 20, 2.1e6 | 1.0e6 | 3.0e6 |
| less | 10, 1.4e5 | 20, 3.2e6 | 1.2e6 | 6.1e6 |
| one_more | 25, 5.1e5 | 20, 4.2e6 | 1.7e6 | 1.0e7 |
| add | 45, 3.3e5 | 25, 3.3e6 | 2.0e6 | 1.4e7 |
| calc | 45, 4.1e6 | 35, 1.1e7 | 6.1e6 | 2.5e7 |
| B1 | 50, 1.8e6 | 50, 1.4e7 | 7.9e6 | 3.8e7 |
| B2 | 185, 1.4e8 | 80, 1.2e8 | 1.5e8 | 1.6e8 |
| B3 | 150, 6.5e8 | 90, 3.4e8 | 8.0e8 | 5.0e8 |
| B4 | 325, 8.3e8 | 160, 8.6e8 | 1.6e9 | 1.4e9 |

(Running totals are sums of per-task medians, so they differ slightly from the medians of whole bills.) **The one network pulls ahead after B3** and stays ahead; the first twelve tasks cost it more than separate networks (3.8e7 against 7.9e6) because a 64-neuron network pays for its size on tiny tasks, but that is 0.1 percent of the bill. In the shared run 58 percent of compute is training the new task, 37 percent lessons on slipped old tasks, 5 percent tests. B2 to B4 are 98 percent of the bill on both sides.

## Which part matters (`l16-003`, same 10 seeds; each retuned on the tuning seeds; ratio against the tuned separate bill)

| Variant | Size, rate | Median ratio | Below 1 | All right |
|---|---|---|---|---|
| Headline (one layer, shared B answer group, lazy lessons, easy to hard) | 64, 0.1 | 0.79 | 8/10 | 10/10 |
| Two hidden layers | 64, 0.03 | 1.66 | 0/10 | 10/10 |
| Random order of the 16 tasks | 48, 0.1 | 2.24 | 0/10 | 10/10 |
| Half the neurons (32) | 32, 0.1 | 3.83 | 0/10 | 10/10 |
| Private answer group for each of B1 to B4 | 64, 0.1 | 0.94 | 6/10 | 10/10 |
| Lessons on the two worst old tasks at every step, slipped or not | 64, 0.1 | 0.80 | 10/10 | 10/10 |

Reading: **order, size and the shared answer group matter; lazy lessons do not, here** (0.79 against 0.80; lazy is not cheaper than always lessoning, and the always-lessoning arm is below 1 in 10 of 10 where lazy is in 8 of 10; I would call them equal). **Two layers were the surprise**: round six's brackets learner used two layers, but in this learner at the ladder's 31-input layout two layers cost 2.1 times one layer, both tuned. The brief asked to start from two layers; the registered text of `l16-002` says two layers, but tuning chose one, so the headline arm is one layer and the two-layer network is reported as `shared_2layer`. Same-size alone is not run (milestone's `ms002d` showed size alone explains nothing for four tasks); the half-size arm shows that too small a network loses badly (3.8 times).

## Product neurons (`l16-004`)

Half of the hidden neurons products, one layer, both sides retuned: shared 2.44e9 (96 neurons, rate 0.03, all right 10/10); separate 6.3e9, with all 16 learned in only 8 of 10 runs (the product networks fail on some seeds at their cheapest sizes, and a failed run is charged its 8,000 steps). The ratio is 0.43, but that is **against a worse separate baseline**, not a better shared network: against the tanh separate bill (1.65e9), the product shared network is 1.5 times worse than tanh shared (2.44e9 against 1.36e9). All-product networks (every hidden neuron a product): none of calc, B2, B3, B4 was learned at 128 neurons at rates 0.03, 0.1 or 0.3 in the first, largest size tried (the sweep stops a task's chain at its first failing size), so no ratio. **Product neurons do not help on the ladder; the ratio moves from 0.79 to 0.43 only because the separate side gets worse.** This did not repeat the halving seen on the calculator and B1, and B2 to B4 dominate here. Verdict `refuted` (prediction was a ratio change below 0.1).

## Memory (the ratio is below 1)

Stored numbers (weights): shared 5,086; the 16 separate networks together 14,372 (0.35 times). Peak during training (weights plus Adam's two running averages, three times stored): shared 15,258; the largest single separate network 13,545 (if separate networks are trained one after another, 1.13 times). If all 16 separate networks are held at once the separate side is 43,000, so the shared network is cheaper in memory unless the separate networks are trained one at a time and thrown away.

## Experiments (registered before they ran)

- `l16-001-separate-bill-tuned`: **supported** (tuned 0.73 of the fixed recipe; prediction below 0.9).
- `l16-002-ladder-ratio`: **supported** (median ratio 0.79 below 0.9; below 1 on 8 of 10; all right 10 of 10). Deviation: headline arm is one layer, not two.
- `l16-003-which-part-matters`: **refuted**. My registration listed `one_layer` as an arm to be worse than the headline; the headline turned out to be one layer, so that arm is identical and that part fails by construction. The other three parts (random order, lessons at every step, half size) are worse or equal: random and half size clearly worse, lessons every step 0.80 against 0.79 (not worse by more than noise).
- `l16-004-product-neurons`: **refuted** (see above).
- Not registered: the check on seeds 9000 to 9009 (below).

## How sure I am

Moderately sure that a one-network ratio below 1 holds (17 of 20 runs below 1, median 0.84, all tasks right in 20 of 20). Not sure it is below 0.9: seeds 8000 to 8009 give 0.79, seeds 9000 to 9009 give 0.90, and the spread per run is 0.48 to 1.12. The separate side was tuned harder than any earlier bill (rate, depth, 20 validation seeds); the shared side was tuned on three seeds over 6 sizes x 4 rates, so a further gain from tuning lessons or the optimiser on the shared side is plausible and not tried. Caveats: the answer group is shared by B1 to B4 only (the same answer meaning); the ledger is mine and uses dense counts; tests every 10 steps on both sides; the separate side took the minimum over many noisy medians, which flatters it, so the ratio is, if anything, conservative.

**Command that would most quickly show me wrong, other seeds, about 20 seconds for ten seeds:**
`cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/ladder16/verify.py 9100 9101 9102 9103 9104 9105 9106 9107 9108 9109`
It prints the ratio per seed and the median; a median at or above 1, or any task wrong, shows me wrong.

## Next

1. Tune the shared side as hard as the separate side (lesson size, rate decay, test interval) and see whether 0.79 falls below 0.7.
2. Find why two layers cost 2.1 times one layer here but not in round six (likely the 31-input binary layout, the second layer reading raw inputs).
3. Share answer groups where answers share meaning for the other tasks (add, calc) and find the cheapest order among them.

## Files

`l16.py` (learner, ledger), `sweep_sep.py`, `sweep_shared.py`, `validate.py`, `final.py`, `final_prod.py`, `analyze.py`, `report.py`, `report_prod.py`, `verify.py`, rows `sweep_*.jsonl`, `final_rows.jsonl`, `final_prod_rows.jsonl`. `final_rows_unvalidated_sep.jsonl` holds the first separate run (before validation), in which 4 of 160 runs failed. `sweep_shared_privhead_partial.jsonl` is an aborted earlier sweep (before heads were shared) kept for reference. `l16-004` was registered with a script file that did not yet exist, so its script fingerprint is missing.
