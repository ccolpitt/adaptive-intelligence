
## Representation: binary (1 runs with seeds 200..200)

### 1. How much each task reuses (flat climb: hidden nodes read inputs only). Medians over runs.

'Earlier nodes read' = hidden nodes built for earlier tasks that the task's answer nodes are connected to. 'Depended on' = removing that one node (setting its output to zero) makes at least one question wrong (ablation effect above zero). 'Share of computation' = of the multiply-adds the task's own answer takes (forward, only sources that are not zero), the share spent in earlier-built nodes that are read / depended on. 'Accuracy with all earlier nodes cut' = share of the task's questions right when every earlier node outputs zero. 'Attribution agrees' = of the nodes with ablation effect above zero, the share also among the same number of highest-attribution earlier nodes.

| task | hidden nodes then | own new | earlier read | earlier depended on | % of nodes then depended on | % computation in earlier nodes read | % computation in earlier nodes depended on | accuracy, all earlier cut | attribution agrees |
|---|---|---|---|---|---|---|---|---|---|
| copy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | - |
| not | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | - |
| and | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | - |
| or | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | - |
| same | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | - |
| different | 1 | 0 | 1 | 1 | 100 | 60 | 60 | 0.25 | 1 |
| expr3 | 1 | 0 | 1 | 1 | 100 | 38 | 38 | 0.97 | 1 |
| equal | 3 | 2 | 1 | 1 | 33 | 5 | 5 | 0.97 | 1 |
| less | 3 | 0 | 3 | 3 | 100 | 71 | 71 | 0.83 | 1 |
| one_more | 5 | 2 | 3 | 1 | 20 | 43 | 20 | 0.89 | 1 |
| add | 7 | 2 | 5 | 5 | 71 | 54 | 54 | 0 | 1 |
| calc | 16 | 9 | 7 | 7 | 44 | 35 | 35 | 0.02 | 1 |
| B1 | 16 | 0 | 16 | 15 | 94 | 81 | 78 | 0.04 | 1 |
| B2 | 79 | 63 | 16 | 13 | 16 | 17 | 13 | 0.15 | 0.92 |
| B3 | 142 | 63 | 79 | 62 | 44 | 52 | 40 | 2.06e-03 | 0.82 |
| B4 | 205 | 63 | 142 | 107 | 52 | 69 | 52 | 0 | 0.8 |

### 2. Where the climb's work goes, and what the 5.7x is (flat rule). Sums over the 16 tasks, median over runs.

Old = round three's count (every connection, every question). A = a connection costs a multiply-add only when its source is not zero, forward plus backward passes, every task's answer nodes computed. B = A with only the asked task's answer nodes computed. C = B with earlier nodes the task does not depend on also switched off.

| measure | climb | 16 networks alone | ratio climb / alone (median of per-run ratios) | 90% range of ratio |
|---|---|---|---|---|
| old | 4.61e+10 | 9.25e+09 | 4.98 | 4.98 to 4.98 |
| A | 6.92e+10 | 2.13e+10 | 3.24 | 3.24 to 3.24 |
| B | 4.90e+10 | 2.13e+10 | 2.3 | 2.3 to 2.3 |
| C | 4.04e+10 | 2.13e+10 | 1.89 | 1.89 to 1.89 |

Memory (stored numbers): climb 9608, alone 8630, ratio 1.11.
Combined work against the 16-alone arm (0.6 x compute ratio B + 0.4 x memory ratio): 1.82.
Hidden nodes: climb 205, 16 alone 299.

Split of the climb's old-measure work by whose connections they are (median share, %):

- old: own 8.6, head inputs 3.1, earlier used 32.2, earlier unused 9.8, other heads 46.3
- A (forward + backward): own 13.8, head inputs 3.8, earlier used 40.8, earlier unused 12.4, other heads 29.2
  (own = the task's own new hidden nodes; head inputs = the task's answer nodes reading inputs; earlier used/unused = earlier hidden nodes the task does / does not depend on; other heads = other tasks' answer nodes computed needlessly)

Re-testing every earlier task after each task (not in the totals above, since nothing can change them in the frozen climb), forward only, B-style: median 7.31e+06 multiply-adds, against climb work B 4.90e+10.

### 3. Work per task, climb against alone (flat rule, measure B, median over runs), and the break-even

| task | steps climb | steps alone | new nodes climb | new nodes alone | work B climb | work B alone | per-task ratio | cumulative ratio (old measure) | cumulative ratio (B) | cumulative ratio (C) |
|---|---|---|---|---|---|---|---|---|---|---|
| copy | 0 | 0 | 0 | 0 | 6 | 6 | 1 | 1 | 1 | 1 |
| not | 8 | 4 | 0 | 0 | 54 | 30 | 1.8 | 3.17 | 1.67 | 1.67 |
| and | 6 | 8 | 0 | 0 | 168 | 216 | 0.78 | 1.79 | 0.9 | 0.9 |
| or | 31 | 8 | 0 | 0 | 768 | 216 | 3.56 | 5.88 | 2.13 | 2.13 |
| same | 207 | 206 | 1 | 1 | 5244 | 5184 | 1.01 | 4.06 | 1.1 | 1.1 |
| different | 8 | 205 | 0 | 1 | 396 | 5124 | 0.08 | 2.27 | 0.62 | 0.62 |
| expr3 | 49 | 46 | 0 | 0 | 3.20e+04 | 2.26e+04 | 1.42 | 3.61 | 1.16 | 1.16 |
| equal | 1126 | 1245 | 2 | 3 | 2.66e+06 | 3.23e+06 | 0.82 | 2.18 | 0.83 | 0.83 |
| less | 163 | 41 | 0 | 0 | 4.09e+05 | 4.84e+04 | 8.46 | 2.62 | 0.94 | 0.94 |
| one_more | 1284 | 2276 | 2 | 4 | 4.51e+06 | 8.68e+06 | 0.52 | 2.05 | 0.64 | 0.55 |
| add | 1043 | 1654 | 2 | 4 | 3.81e+06 | 3.61e+06 | 1.06 | 2.03 | 0.73 | 0.67 |
| calc | 3137 | 3259 | 9 | 13 | 1.09e+08 | 6.78e+07 | 1.61 | 2.23 | 1.45 | 1.43 |
| B1 | 160 | 2448 | 0 | 6 | 3.89e+06 | 2.09e+07 | 0.19 | 1.84 | 1.19 | 1.18 |
| B2 | 6258 | 6924 | 63 | 63 | 3.22e+09 | 2.40e+09 | 1.34 | 2.42 | 1.33 | 1.25 |
| B3 | 6761 | 8482 | 63 | 141 | 1.71e+10 | 1.21e+10 | 1.41 | 2.79 | 1.4 | 1.21 |
| B4 | 8204 | 8300 | 63 | 63 | 2.85e+10 | 6.73e+09 | 4.24 | 4.98 | 2.3 | 1.89 |

First task (after the first two) where the cumulative climb work is at or below the cumulative work of learning alone: {'old': None, 'A': 'equal', 'B': 'and', 'C': 'and'}. Per-task break-even (B): tasks where climb work per task is below alone: ['and', 'different', 'equal', 'one_more', 'B1'].

### 4. Letting a new hidden node read earlier hidden nodes (deep) against inputs only (flat). Medians over runs.

| task | new nodes flat climb | new nodes deep climb | new nodes flat alone | new nodes deep alone | steps flat climb | steps deep climb | steps flat alone | steps deep alone |
|---|---|---|---|---|---|---|---|---|
| equal | 2 | 2 | 3 | 2 | 1126 | 924 | 1245 | 849 |
| one_more | 2 | 2 | 4 | 3 | 1284 | 836 | 2276 | 1402 |
| add | 2 | 1 | 4 | 4 | 1043 | 415 | 1654 | 1845 |
| calc | 9 | 9 | 13 | 13 | 3137 | 3739 | 3259 | 3729 |
| B1 | 0 | 0 | 6 | 6 | 160 | 117 | 2448 | 2041 |
| B2 | 63 | 28 | 63 | 42 | 6258 | 5997 | 6924 | 6700 |
| B3 | 63 | 63 | 141 | 94 | 6761 | 7281 | 8482 | 8218 |
| B4 | 63 | 63 | 63 | 28 | 8204 | 1.12e+04 | 8300 | 8918 |

- flat climb: tasks kept 16 (min of 1 runs); hidden nodes 205; bracket-task new nodes (B2+B3+B4) 189; memory 9608; work old/A/B/C 4.61e+10 / 6.92e+10 / 4.90e+10 / 4.04e+10
- deep climb: tasks kept 16 (min of 1 runs); hidden nodes 169; bracket-task new nodes (B2+B3+B4) 154; memory 9660; work old/A/B/C 5.27e+10 / 7.76e+10 / 5.86e+10 / 4.04e+10
- flat alone: tasks kept 16 (min of 1 runs); hidden nodes 299; bracket-task new nodes (B2+B3+B4) 267; memory 8630; work old/A/B/C 9.25e+09 / 2.13e+10 / 2.13e+10 / 2.13e+10
- deep alone: tasks kept 16 (min of 1 runs); hidden nodes 194; bracket-task new nodes (B2+B3+B4) 164; memory 7603; work old/A/B/C 7.72e+09 / 1.85e+10 / 1.85e+10 / 1.85e+10
- Climb/alone ratio with the deep rule (old / A / B / C): 6.82 / 4.19 / 3.16 / 2.18
- Reuse in the deep climb, earlier nodes depended on (median): add 5, calc 6, B1 15, B2 15, B3 39, B4 46
- Reuse in the flat climb, earlier nodes depended on (median): add 5, calc 7, B1 15, B2 13, B3 62, B4 107