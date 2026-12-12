
## Representation: binary (10 runs with seeds 200..209)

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
| equal | 3 | 2 | 1 | 1 | 33 | 5 | 5 | 0.95 | 1 |
| less | 3 | 0 | 3 | 2 | 73 | 71 | 69 | 0.86 | 1 |
| one_more | 5 | 2 | 3 | 2 | 41 | 43 | 35 | 0.8 | 1 |
| add | 7 | 2 | 5 | 5 | 75 | 57 | 57 | 0 | 1 |
| calc | 19 | 13 | 7 | 7 | 38 | 35 | 32 | 0.02 | 1 |
| B1 | 19 | 0 | 19 | 16 | 80 | 84 | 69 | 0.11 | 0.9 |
| B2 | 62 | 42 | 19 | 16 | 26 | 26 | 22 | 0.09 | 0.91 |
| B3 | 155 | 94 | 62 | 47 | 30 | 36 | 27 | 7.20e-03 | 0.81 |
| B4 | 220 | 63 | 155 | 56 | 22 | 69 | 23 | 0 | 0.52 |

### 2. Where the climb's work goes, and what the 5.7x is (flat rule). Sums over the 16 tasks, median over runs.

Old = round three's count (every connection, every question). A = a connection costs a multiply-add only when its source is not zero, forward plus backward passes, every task's answer nodes computed. B = A with only the asked task's answer nodes computed. C = B with earlier nodes the task does not depend on also switched off.

| measure | climb | 16 networks alone | ratio climb / alone (median of per-run ratios) | 90% range of ratio |
|---|---|---|---|---|
| old | 5.16e+10 | 9.30e+09 | 5.63 | 4.5 to 6.79 |
| A | 7.79e+10 | 2.14e+10 | 3.71 | 2.92 to 4.49 |
| B | 5.59e+10 | 2.14e+10 | 2.67 | 2.07 to 3.21 |
| C | 3.37e+10 | 2.14e+10 | 1.57 | 1.08 to 1.91 |

Memory (stored numbers): climb 1.02e+04, alone 9253, ratio 1.14.
Combined work against the 16-alone arm (0.6 x compute ratio B + 0.4 x memory ratio): 2.07.
Hidden nodes: climb 220, 16 alone 322.

Split of the climb's old-measure work by whose connections they are (median share, %):

- old: own 9.4, head inputs 3, earlier used 18.2, earlier unused 23.1, other heads 45.7
- A (forward + backward): own 14.8, head inputs 3.6, earlier used 23.1, earlier unused 28.7, other heads 28.7
  (own = the task's own new hidden nodes; head inputs = the task's answer nodes reading inputs; earlier used/unused = earlier hidden nodes the task does / does not depend on; other heads = other tasks' answer nodes computed needlessly)

Re-testing every earlier task after each task (not in the totals above, since nothing can change them in the frozen climb), forward only, B-style: median 7.71e+06 multiply-adds, against climb work B 5.59e+10.

### 3. Work per task, climb against alone (flat rule, measure B, median over runs), and the break-even

| task | steps climb | steps alone | new nodes climb | new nodes alone | work B climb | work B alone | per-task ratio | cumulative ratio (old measure) | cumulative ratio (B) | cumulative ratio (C) |
|---|---|---|---|---|---|---|---|---|---|---|
| copy | 0 | 0 | 0 | 0 | 6 | 6 | 1 | 1 | 1 | 1 |
| not | 0 | 4 | 0 | 0 | 6 | 33 | 0.18 | 0.92 | 0.69 | 0.69 |
| and | 8 | 14 | 0 | 0 | 228 | 360 | 0.63 | 1.24 | 0.64 | 0.64 |
| or | 18 | 14 | 0 | 0 | 468 | 360 | 1.3 | 2.37 | 0.97 | 0.97 |
| same | 207 | 207 | 1 | 1 | 5244 | 5244 | 1 | 3.65 | 0.99 | 0.99 |
| different | 17 | 208 | 0 | 1 | 792 | 5274 | 0.15 | 2.24 | 0.6 | 0.6 |
| expr3 | 51 | 48 | 0 | 0 | 3.33e+04 | 2.38e+04 | 1.4 | 3.52 | 1.14 | 1.14 |
| equal | 933 | 1003 | 2 | 2 | 2.15e+06 | 2.11e+06 | 1.02 | 2.59 | 0.93 | 0.93 |
| less | 72 | 62 | 0 | 0 | 1.83e+05 | 7.20e+04 | 2.55 | 2.96 | 1.03 | 1.01 |
| one_more | 1274 | 1316 | 2 | 3 | 4.46e+06 | 3.36e+06 | 1.33 | 3.67 | 1.19 | 1.16 |
| add | 1088 | 1654 | 2 | 4 | 4.13e+06 | 3.60e+06 | 1.15 | 3.11 | 1.14 | 1.09 |
| calc | 3170 | 3705 | 13 | 19 | 1.11e+08 | 8.40e+07 | 1.32 | 2 | 1.27 | 1.24 |
| B1 | 108 | 2140 | 0 | 6 | 2.96e+06 | 1.80e+07 | 0.16 | 1.68 | 1.07 | 1.04 |
| B2 | 5662 | 6262 | 42 | 63 | 2.67e+09 | 2.11e+09 | 1.26 | 2.45 | 1.27 | 1.22 |
| B3 | 6996 | 8144 | 94 | 141 | 1.70e+10 | 1.17e+10 | 1.46 | 2.89 | 1.46 | 1.19 |
| B4 | 9430 | 9066 | 63 | 94 | 3.64e+10 | 7.21e+09 | 5.04 | 5.63 | 2.67 | 1.57 |

First task (after the first two) where the cumulative climb work is at or below the cumulative work of learning alone: {'old': None, 'A': 'and', 'B': 'and', 'C': 'and'}. Per-task break-even (B): tasks where climb work per task is below alone: ['not', 'and', 'different', 'B1'].

### 4. Letting a new hidden node read earlier hidden nodes (deep) against inputs only (flat). Medians over runs.

| task | new nodes flat climb | new nodes deep climb | new nodes flat alone | new nodes deep alone | steps flat climb | steps deep climb | steps flat alone | steps deep alone |
|---|---|---|---|---|---|---|---|---|
| equal | 2 | 2 | 2 | 3 | 933 | 910 | 1003 | 1222 |
| one_more | 2 | 2 | 3 | 3 | 1274 | 1040 | 1316 | 1254 |
| add | 2 | 2 | 4 | 4 | 1088 | 1094 | 1654 | 1844 |
| calc | 13 | 9 | 19 | 13 | 3170 | 3238 | 3705 | 3646 |
| B1 | 0 | 0 | 6 | 6 | 108 | 116 | 2140 | 2388 |
| B2 | 42 | 35 | 63 | 42 | 5662 | 6546 | 6262 | 7017 |
| B3 | 94 | 63 | 141 | 94 | 6996 | 7650 | 8144 | 9130 |
| B4 | 63 | 42 | 94 | 35 | 9430 | 1.00e+04 | 9066 | 8835 |

- flat climb: tasks kept 16 (min of 10 runs); hidden nodes 220; bracket-task new nodes (B2+B3+B4) 199; memory 1.02e+04; work old/A/B/C 5.16e+10 / 7.79e+10 / 5.59e+10 / 3.37e+10
- deep climb: tasks kept 16 (min of 10 runs); hidden nodes 166; bracket-task new nodes (B2+B3+B4) 150; memory 9790; work old/A/B/C 5.90e+10 / 8.57e+10 / 6.37e+10 / 4.54e+10
- flat alone: tasks kept 16 (min of 10 runs); hidden nodes 322; bracket-task new nodes (B2+B3+B4) 288; memory 9253; work old/A/B/C 9.30e+09 / 2.14e+10 / 2.14e+10 / 2.14e+10
- deep alone: tasks kept 16 (min of 10 runs); hidden nodes 204; bracket-task new nodes (B2+B3+B4) 171; memory 7975; work old/A/B/C 8.87e+09 / 2.16e+10 / 2.16e+10 / 2.16e+10
- Climb/alone ratio with the deep rule (old / A / B / C): 6.75 / 4.13 / 3.11 / 2.14
- Reuse in the deep climb, earlier nodes depended on (median): add 6, calc 8, B1 17, B2 17, B3 42, B4 63
- Reuse in the flat climb, earlier nodes depended on (median): add 5, calc 7, B1 16, B2 16, B3 47, B4 56