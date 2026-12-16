
### Task set `arith`: mean over 20 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 521 | 521 | 0.70 | 0.14 | 0.00 | 0.16 | -0.03 | -0.94 | -0.84 | -0.89 | -0.70 | 0.06 | 0.57 | 0.00 | 0.00 | 3.51e+08 | 32.0 |
| grown_alone | 2528 | 2528 | 0.93 | 0.14 | 0.00 | 0.10 | -0.06 | 0.45 | 0.29 | 0.37 | 0.37 | 0.02 | 0.24 | -0.04 | 0.00 | 9.46e+07 | 4.2 |
| fixedwd_alone | 803 | 803 | 0.81 | 0.14 | 0.00 | 0.10 | -0.04 | -0.90 | -0.82 | -0.86 | -0.69 | 0.01 | 0.16 | 0.00 | 0.00 | 5.40e+08 | 32.0 |
| small_alone | 6000 | 6000 | 0.94 | 0.14 | 0.00 | 0.06 | -0.02 | -3.10 | -6.29 | -4.69 | -0.95 | 0.03 | 0.08 | -0.20 | 0.00 | 1.01e+09 | 8.0 |
| scalar_alone | 1289 | 1289 | 0.94 | 0.14 | 0.00 | 0.12 | -0.04 | -0.96 | -0.75 | -0.85 | -0.70 | 0.05 | 0.58 | 0.00 | 0.00 | 6.98e+08 | 32.0 |
| onehot_alone | 537 | 537 | 0.58 | 0.14 | 0.00 | 0.18 | -0.00 | -0.68 | -0.43 | -0.56 | -0.51 | 0.03 | 0.46 | 0.00 | 0.00 | 3.97e+08 | 32.0 |
| related_first | 590 | 813 | 0.68 | 0.14 | 0.00 | 0.24 | -0.02 | -0.99 | -0.83 | -0.91 | -0.72 | 0.07 | 0.64 | -0.24 | 0.00 | 4.28e+08 | 32.0 |
| together | 576 | 576 | 0.71 | 0.14 | 0.00 | 0.19 | 0.05 | -0.80 | -0.60 | -0.70 | -0.58 | 0.15 | 0.71 | -0.15 | 0.00 | 5.10e+08 | 32.0 |
| aux_true | 730 | 730 | 0.73 | 0.14 | 0.00 | 0.73 | -0.02 | -1.28 | -0.91 | -1.10 | -0.79 | 0.12 | 0.64 | -0.48 | 0.00 | 4.91e+08 | 32.0 |
| grown_related | 2072 | 5493 | 0.94 | 0.14 | 0.00 | 0.10 | -0.06 | 0.44 | 0.47 | 0.45 | 0.45 | 0.01 | 0.09 | 0.15 | 0.00 | 1.52e+08 | 4.2 |
| control_shuffled_related | 475 | 735 | 0.52 | 0.14 | 0.00 | 0.13 | -0.03 | -0.61 | -0.42 | -0.51 | -0.47 | 0.08 | 0.49 | 0.03 | 0.00 | 3.56e+08 | 32.0 |

### Task set `count`: mean over 20 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 204 | 204 | 0.54 | 0.24 | 0.10 | 0.17 | 0.02 | 0.06 | -0.13 | -0.03 | -0.03 | 0.10 | 0.57 | 0.00 | 0.00 | 1.94e+07 | 32.0 |
| grown_alone | 1662 | 1662 | 0.90 | 0.24 | 0.00 | 0.17 | -0.03 | 0.25 | -0.13 | 0.06 | 0.15 | 0.08 | 0.62 | 0.02 | 0.04 | 6.26e+06 | 2.2 |
| fixedwd_alone | 262 | 262 | 0.64 | 0.24 | 0.00 | 0.18 | 0.02 | 0.13 | -0.44 | -0.16 | -0.15 | 0.08 | 0.32 | 0.00 | 0.00 | 2.49e+07 | 32.0 |
| small_alone | 1615 | 1615 | 0.86 | 0.24 | 0.00 | 0.14 | 0.03 | -0.69 | -2.53 | -1.61 | -0.32 | 0.09 | -1.41 | -0.01 | 0.05 | 3.83e+07 | 8.0 |
| related_first | 189 | 272 | 0.55 | 0.24 | 0.05 | 0.18 | 0.05 | 0.15 | -0.10 | 0.02 | 0.04 | 0.10 | 0.59 | 0.05 | 0.00 | 1.96e+07 | 32.0 |
| together | 222 | 222 | 0.58 | 0.24 | 0.05 | 0.17 | 0.15 | 0.29 | -0.18 | 0.06 | 0.06 | 0.10 | 0.69 | -0.13 | 0.00 | 2.89e+07 | 32.0 |
| aux_true | 229 | 229 | 0.57 | 0.24 | 0.00 | 0.53 | 0.02 | 0.09 | -0.06 | 0.02 | 0.02 | 0.10 | 0.61 | -0.15 | 0.00 | 2.18e+07 | 32.0 |
| grown_related | 1573 | 2558 | 0.94 | 0.24 | 0.00 | 0.19 | -0.03 | 0.42 | -0.24 | 0.09 | 0.16 | 0.09 | 0.58 | -0.02 | 0.00 | 7.36e+06 | 2.2 |
| control_shuffled_related | 192 | 273 | 0.51 | 0.24 | 0.05 | 0.15 | 0.03 | 0.12 | -0.14 | -0.01 | -0.01 | 0.10 | 0.53 | 0.04 | 0.00 | 1.98e+07 | 32.0 |

### Task set `grid`: mean over 20 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 53 | 53 | 0.87 | 0.65 | 0.15 | 0.02 | 0.25 | 0.08 | -0.03 | 0.02 | 0.03 | 0.66 | 0.32 | 0.00 | 0.11 | 6.17e+06 | 32.0 |
| grown_alone | 119 | 119 | 0.93 | 0.65 | 0.00 | 0.14 | 0.24 | 0.06 | -0.98 | -0.46 | 0.12 | 0.46 | 0.43 | 0.00 | 0.50 | 4.39e+05 | 1.1 |
| fixedwd_alone | 53 | 53 | 0.88 | 0.65 | 0.15 | 0.02 | 0.25 | 0.09 | -0.05 | 0.02 | 0.02 | 0.57 | 0.28 | 0.00 | 0.12 | 6.14e+06 | 32.0 |
| small_alone | 128 | 128 | 0.89 | 0.65 | 0.15 | 0.09 | 0.23 | 0.13 | -0.05 | 0.04 | 0.14 | 0.59 | 0.30 | 0.00 | 0.36 | 3.69e+06 | 8.0 |
| related_first | 58 | 117 | 0.89 | 0.65 | 0.05 | 0.05 | 0.23 | 0.05 | -0.03 | 0.01 | 0.02 | 0.68 | 0.37 | -0.13 | 0.00 | 7.47e+06 | 32.0 |
| together | 186 | 186 | 0.95 | 0.65 | 0.05 | 0.06 | 0.19 | 0.07 | -0.13 | -0.03 | 0.02 | 0.76 | 0.87 | -2.65 | 0.00 | 2.66e+07 | 32.0 |
| aux_true | 66 | 66 | 0.88 | 0.65 | 0.20 | 0.09 | 0.24 | 0.07 | 0.01 | 0.04 | 0.04 | 0.68 | 0.47 | -0.25 | 0.06 | 7.64e+06 | 32.0 |
| grown_related | 100 | 601 | 0.92 | 0.65 | 0.05 | 0.12 | 0.20 | 0.12 | -1.94 | -0.91 | 0.18 | 0.48 | 0.62 | -0.42 | 0.10 | 6.53e+05 | 1.6 |
| control_shuffled_related | 59 | 113 | 0.88 | 0.65 | 0.15 | 0.03 | 0.22 | 0.04 | -0.02 | 0.01 | 0.02 | 0.68 | 0.39 | -0.14 | 0.01 | 7.52e+06 | 32.0 |

### Task set `bracket`: mean over 20 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 500 | 500 | 0.44 | 0.32 | 0.45 | 0.02 | 0.37 | 0.54 | 0.31 | 0.43 | 0.43 | 0.65 | 0.89 | 0.00 | 0.00 | 3.19e+08 | 32.0 |
| grown_alone | 1715 | 1715 | 0.63 | 0.32 | 0.00 | 0.05 | 0.47 | 0.64 | 0.97 | 0.80 | 0.80 | 0.32 | 0.67 | -0.02 | 0.20 | 1.25e+08 | 7.0 |
| fixedwd_alone | 953 | 953 | 0.49 | 0.32 | 0.20 | 0.06 | 0.48 | 0.66 | 0.44 | 0.55 | 0.55 | 0.49 | 0.76 | 0.00 | 0.06 | 6.07e+08 | 32.0 |
| small_alone | 5892 | 5892 | 0.51 | 0.32 | 0.00 | 0.06 | 0.36 | 0.00 | -2.28 | -1.14 | -0.29 | 0.59 | 0.05 | -0.19 | 0.00 | 9.39e+08 | 8.0 |
| scalar_alone | 925 | 925 | 0.41 | 0.32 | 0.70 | 0.07 | 0.30 | 0.45 | 0.59 | 0.52 | 0.52 | 0.52 | 0.84 | 0.00 | 0.00 | 5.03e+08 | 32.0 |
| onehot_alone | 529 | 529 | 0.45 | 0.32 | 0.45 | 0.07 | 0.38 | 0.55 | 0.39 | 0.47 | 0.47 | 0.67 | 0.89 | 0.00 | 0.00 | 3.62e+08 | 32.0 |
| related_first | 450 | 552 | 0.45 | 0.32 | 0.30 | 0.06 | 0.40 | 0.55 | 0.34 | 0.44 | 0.44 | 0.69 | 0.89 | 0.09 | 0.00 | 2.94e+08 | 32.0 |
| together | 527 | 527 | 0.47 | 0.32 | 0.15 | 0.02 | 0.45 | 0.54 | 0.35 | 0.45 | 0.45 | 0.73 | 0.92 | -0.06 | 0.00 | 3.73e+08 | 32.0 |
| aux_true | 617 | 617 | 0.45 | 0.32 | 0.45 | 0.35 | 0.38 | 0.55 | 0.36 | 0.45 | 0.45 | 0.64 | 0.92 | -0.25 | 0.00 | 3.93e+08 | 32.0 |
| grown_related | 1894 | 3034 | 0.59 | 0.32 | 0.10 | 0.03 | 0.46 | 0.66 | 0.96 | 0.81 | 0.81 | 0.31 | 0.63 | -0.13 | 0.00 | 1.73e+08 | 7.9 |
| control_shuffled_related | 499 | 614 | 0.44 | 0.32 | 0.40 | 0.02 | 0.40 | 0.53 | 0.32 | 0.43 | 0.43 | 0.68 | 0.88 | -0.01 | 0.00 | 3.26e+08 | 32.0 |

### Does a higher world-model excess go with a better quality of learning? Spearman correlation (rank correlation, -1 to 1, 0 = no link)

Rows: the quantity paired with world-model excess Mx. Columns: inside each task set over every run (way x random start); all four sets pooled; across the way-means (one point per way and set).

| Paired with Mx | set arith | set count | set grid | set bracket | all runs pooled (95% interval from resampling runs) | across cell means |
|---|---|---|---|---|---|---|
| breadth | -0.11 | -0.00 | 0.07 | -0.11 | -0.31 (-0.38 to -0.25), n = 800 | -0.37, n = 40 |
| breadth floored at -1 | -0.15 | -0.00 | 0.10 | -0.11 | -0.33 (-0.39 to -0.26), n = 800 | -0.40, n = 40 |
| forward help, same skill | -0.15 | -0.03 | -0.03 | -0.09 | -0.28 (-0.35 to -0.22), n = 800 | -0.33, n = 40 |
| forward help, other skill | -0.04 | 0.04 | 0.14 | -0.10 | -0.30 (-0.36 to -0.24), n = 800 | -0.48, n = 40 |
| durability | 0.49 | -0.04 | -0.24 | 0.01 | -0.39 (-0.45 to -0.34), n = 800 | -0.57, n = 40 |
| relearning saving | 0.36 | 0.07 | 0.27 | -0.00 | 0.00 (-0.07 to 0.07), n = 800 | -0.00, n = 40 |
| head start | 0.13 | -0.03 | 0.14 | -0.22 | -0.40 (-0.46 to -0.34), n = 800 | -0.59, n = 40 |

The same, leaving out the `aux_true` way (the only one asked for the quantity as an output):

| Paired with Mx | all runs pooled (n = 720) |
|---|---|
| breadth | -0.34 (-0.40 to -0.28) |
| breadth floored at -1 | -0.36 (-0.42 to -0.30) |
| durability | -0.45 (-0.50 to -0.39) |
| relearning saving | -0.08 (-0.15 to -0.01) |

Within one way (differences between random starts only): mean over cells of the Spearman correlation of Mx with each outcome.

| Paired with Mx | mean within-cell correlation | cells used |
|---|---|---|
| breadth | -0.07 | 40 |
| breadth floored at -1 | -0.08 | 40 |
| durability | 0.02 | 40 |
| relearning saving | 0.02 | 40 |

### Early signals: Spearman correlation of a signal read when the target is learned (before any later task) with the later outcome, inside each task set

| Signal | with breadth: arith | count | grid | bracket | median of the four | with durability: median of the four | with relearning saving: median of the four |
|---|---|---|---|---|---|---|---|
| world-model excess when the target is learned | -0.11 | -0.00 | 0.07 | -0.11 | -0.06 | -0.01 | 0.17 |
| world-model excess when half the training questions are right | 0.06 | 0.18 | 0.04 | 0.06 | 0.06 | -0.00 | 0.03 |
| held-back accuracy of the target | -0.03 | -0.03 | -0.22 | 0.38 | -0.03 | -0.18 | -0.04 |
| minus exposures to learn the target | 0.08 | 0.03 | -0.05 | -0.21 | -0.01 | 0.20 | -0.11 |
| participation ratio of the hidden activity | 0.06 | 0.05 | -0.04 | -0.37 | 0.01 | 0.50 | 0.15 |
| minus first-layer weight size | 0.60 | -0.02 | 0.18 | 0.59 | 0.38 | -0.37 | -0.16 |

### Post hoc 1: the same correlations among the eight ways that all use 32 hidden neurons (so network size cannot explain them)

| Paired with Mx | inside each set: arith | count | grid | bracket | all these runs pooled |
|---|---|---|---|---|---|
| breadth | -0.20 | 0.05 | 0.00 | -0.02 | -0.39 (-0.46 to -0.32), n = 560 |
| breadth floored at -1 | -0.22 | 0.05 | 0.01 | -0.02 | -0.40 (-0.46 to -0.32), n = 560 |
| durability | 0.41 | 0.00 | 0.02 | -0.13 | -0.49 (-0.55 to -0.43), n = 560 |
| relearning saving | 0.25 | 0.09 | 0.24 | -0.07 | -0.08 (-0.18 to 0.01), n = 560 |

### Post hoc 2: what goes with breadth? Spearman correlation of breadth with other measures, inside each task set

| Paired with breadth | arith | count | grid | bracket | median |
|---|---|---|---|---|---|
| hidden neurons at the end (size of the network) | -0.36 | -0.01 | -0.26 | -0.30 | -0.28 |
| held-back accuracy of the target | -0.03 | -0.03 | -0.22 | 0.38 | -0.03 |
| world-model excess | -0.11 | -0.00 | 0.07 | -0.11 | -0.06 |
| durability | -0.22 | 0.06 | -0.03 | -0.46 | -0.13 |
| minus first-layer weight size | 0.60 | -0.02 | 0.18 | 0.59 | 0.38 |
| exposures to learn the target | -0.08 | -0.03 | 0.05 | 0.21 | 0.01 |

### Post hoc 3: held-back accuracy G against world-model excess Mx, and against durability (is a rule learned also a model of the world, and is it kept?)

| Pair | arith | count | grid | bracket |
|---|---|---|---|---|
| world-model excess with held-back accuracy | -0.44 | -0.13 | 0.21 | 0.06 |
| held-back accuracy with durability | -0.40 | -0.06 | 0.11 | -0.29 |
| held-back accuracy with breadth | -0.03 | -0.03 | -0.22 | 0.38 |

### The two-arm test (the owner's design): the target task taught after simpler related tasks (arm B) against taught alone (arm A), same network design, paired by random start

| Task set | Design | Exposures to learn the target: alone (median) | after related tasks (median) | Starts where the target needed fewer exposures after related tasks | Exposures in all, preparation included (median) | Durability alone | Durability after related | Held-back accuracy alone | after related | Relearning saving alone | after related |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arith | fixed 32 | 484 | 570 | 7 of 20 | 812 | 0.05 | 0.06 | 0.71 | 0.66 | 0.66 | 0.67 |
| arith | grown | 2528 | 1812 | 15 of 20 | 5328 | 0.01 | 0.01 | 0.93 | 0.95 | 0.48 | 0.39 |
| arith | fixed 32, control with shuffled related answers | 484 | 452 | 11 of 20 | 713 | 0.05 | 0.06 | 0.71 | 0.51 | 0.66 | 0.55 |
| count | fixed 32 | 194 | 196 | 13 of 20 | 268 | 0.09 | 0.09 | 0.55 | 0.57 | 0.66 | 0.67 |
| count | grown | 1714 | 1438 | 13 of 20 | 2352 | 0.08 | 0.09 | 0.90 | 0.95 | 0.69 | 0.77 |
| count | fixed 32, control with shuffled related answers | 194 | 187 | 11 of 20 | 266 | 0.09 | 0.09 | 0.55 | 0.52 | 0.66 | 0.57 |
| grid | fixed 32 | 52 | 56 | 6 of 20 | 115 | 0.66 | 0.70 | 0.90 | 0.90 | 0.35 | 0.46 |
| grid | grown | 128 | 101 | 11 of 20 | 514 | 0.47 | 0.51 | 0.95 | 0.95 | 0.67 | 0.76 |
| grid | fixed 32, control with shuffled related answers | 52 | 58 | 5 of 20 | 109 | 0.66 | 0.69 | 0.90 | 0.90 | 0.35 | 0.41 |
| bracket | fixed 32 | 497 | 459 | 14 of 20 | 568 | 0.66 | 0.69 | 0.43 | 0.46 | 0.89 | 0.90 |
| bracket | grown | 1618 | 1892 | 5 of 20 | 3057 | 0.33 | 0.32 | 0.64 | 0.57 | 0.71 | 0.71 |
| bracket | fixed 32, control with shuffled related answers | 497 | 479 | 9 of 20 | 592 | 0.66 | 0.68 | 0.43 | 0.42 | 0.89 | 0.90 |

### Early signals read inside one way only: mean over the cells (task set x way) of the Spearman correlation across random starts

| Signal | with breadth | with durability | with relearning saving | cells used |
|---|---|---|---|---|
| world-model excess when the target is learned | -0.07 | 0.02 | 0.02 | 40 |
| world-model excess when half the training questions are right | 0.02 | 0.01 | -0.04 | 36 |
| held-back accuracy of the target | -0.06 | 0.09 | 0.15 | 40 |
| minus exposures to learn the target | 0.10 | -0.12 | -0.42 | 39 |
| participation ratio of the hidden activity | 0.17 | 0.04 | 0.01 | 40 |
| minus first-layer weight size | -0.03 | -0.12 | -0.25 | 40 |
