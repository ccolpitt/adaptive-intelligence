
### Task set `arith`: mean over 30 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 550 | 550 | 0.72 | 0.15 | 0.00 | 0.16 | -0.04 | -0.98 | -0.93 | -0.96 | -0.72 | 0.06 | 0.61 | 0.00 | 0.00 | 3.70e+08 | 32.0 |
| grown_alone | 2485 | 2485 | 0.92 | 0.15 | 0.00 | 0.10 | -0.07 | 0.49 | 0.33 | 0.41 | 0.42 | 0.01 | 0.31 | -0.01 | 0.00 | 9.24e+07 | 4.2 |
| fixedwd_alone | 852 | 852 | 0.82 | 0.15 | 0.00 | 0.10 | -0.05 | -1.01 | -0.77 | -0.89 | -0.70 | 0.01 | 0.22 | 0.00 | 0.00 | 5.74e+08 | 32.0 |
| small_alone | 6000 | 6000 | 0.94 | 0.15 | 0.00 | 0.06 | -0.02 | -3.49 | -7.04 | -5.27 | -0.94 | 0.03 | 0.08 | -0.20 | 0.00 | 1.01e+09 | 8.0 |
| scalar_alone | 1294 | 1294 | 0.95 | 0.15 | 0.00 | 0.14 | -0.03 | -1.05 | -0.80 | -0.93 | -0.71 | 0.05 | 0.63 | 0.00 | 0.00 | 7.01e+08 | 32.0 |
| onehot_alone | 573 | 573 | 0.59 | 0.15 | 0.00 | 0.19 | -0.01 | -0.65 | -0.49 | -0.57 | -0.51 | 0.03 | 0.51 | 0.00 | 0.00 | 4.23e+08 | 32.0 |
| related_first | 621 | 849 | 0.68 | 0.15 | 0.00 | 0.24 | -0.03 | -1.00 | -0.84 | -0.92 | -0.72 | 0.08 | 0.67 | -0.22 | 0.00 | 4.50e+08 | 32.0 |
| together | 565 | 565 | 0.72 | 0.15 | 0.00 | 0.19 | 0.04 | -0.82 | -0.57 | -0.69 | -0.57 | 0.16 | 0.72 | -0.08 | 0.00 | 5.01e+08 | 32.0 |
| aux_true | 744 | 744 | 0.74 | 0.15 | 0.00 | 0.72 | -0.03 | -1.36 | -0.83 | -1.10 | -0.76 | 0.12 | 0.63 | -0.41 | 0.00 | 5.01e+08 | 32.0 |
| grown_related | 1997 | 5491 | 0.94 | 0.15 | 0.00 | 0.10 | -0.07 | 0.45 | 0.47 | 0.46 | 0.46 | 0.01 | 0.13 | 0.18 | 0.00 | 1.44e+08 | 4.2 |
| control_shuffled_related | 486 | 746 | 0.53 | 0.15 | 0.00 | 0.12 | -0.04 | -0.61 | -0.46 | -0.53 | -0.48 | 0.08 | 0.54 | 0.06 | 0.00 | 3.63e+08 | 32.0 |

### Task set `count`: mean over 30 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 215 | 215 | 0.52 | 0.25 | 0.13 | 0.18 | 0.03 | 0.10 | -0.12 | -0.01 | -0.01 | 0.10 | 0.60 | 0.00 | 0.00 | 2.04e+07 | 32.0 |
| grown_alone | 1650 | 1650 | 0.90 | 0.25 | 0.00 | 0.17 | -0.02 | 0.29 | -0.08 | 0.10 | 0.17 | 0.08 | 0.65 | 0.04 | 0.06 | 6.50e+06 | 2.4 |
| fixedwd_alone | 283 | 283 | 0.65 | 0.25 | 0.00 | 0.20 | 0.04 | 0.17 | -0.46 | -0.14 | -0.13 | 0.08 | 0.35 | 0.00 | 0.01 | 2.68e+07 | 32.0 |
| small_alone | 1647 | 1647 | 0.86 | 0.25 | 0.00 | 0.15 | 0.06 | -0.74 | -2.10 | -1.42 | -0.30 | 0.08 | -0.98 | -0.01 | 0.03 | 3.91e+07 | 8.0 |
| related_first | 186 | 270 | 0.53 | 0.25 | 0.13 | 0.20 | 0.07 | 0.17 | -0.11 | 0.03 | 0.05 | 0.10 | 0.56 | 0.10 | 0.00 | 1.93e+07 | 32.0 |
| together | 234 | 234 | 0.59 | 0.25 | 0.07 | 0.18 | 0.16 | 0.30 | -0.13 | 0.09 | 0.09 | 0.10 | 0.70 | -0.12 | 0.00 | 3.05e+07 | 32.0 |
| aux_true | 245 | 245 | 0.54 | 0.25 | 0.10 | 0.54 | 0.04 | 0.09 | -0.03 | 0.03 | 0.03 | 0.09 | 0.63 | -0.16 | 0.00 | 2.32e+07 | 32.0 |
| grown_related | 1730 | 2752 | 0.95 | 0.25 | 0.00 | 0.19 | -0.02 | 0.39 | -0.30 | 0.05 | 0.14 | 0.09 | 0.66 | -0.10 | 0.00 | 8.09e+06 | 2.2 |
| control_shuffled_related | 208 | 292 | 0.52 | 0.25 | 0.13 | 0.16 | 0.05 | 0.14 | -0.11 | 0.01 | 0.02 | 0.10 | 0.55 | 0.00 | 0.00 | 2.14e+07 | 32.0 |

### Task set `grid`: mean over 30 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 54 | 54 | 0.88 | 0.65 | 0.17 | 0.01 | 0.23 | 0.06 | -0.03 | 0.02 | 0.02 | 0.67 | 0.34 | 0.00 | 0.08 | 6.23e+06 | 32.0 |
| grown_alone | 139 | 139 | 0.91 | 0.65 | 0.03 | 0.14 | 0.24 | 0.09 | -0.58 | -0.24 | 0.14 | 0.49 | 0.56 | -0.00 | 0.44 | 5.13e+05 | 1.2 |
| fixedwd_alone | 54 | 54 | 0.88 | 0.65 | 0.13 | 0.01 | 0.24 | 0.07 | -0.03 | 0.02 | 0.02 | 0.59 | 0.30 | 0.00 | 0.10 | 6.20e+06 | 32.0 |
| small_alone | 129 | 129 | 0.88 | 0.65 | 0.10 | 0.08 | 0.24 | 0.07 | -0.01 | 0.03 | 0.13 | 0.60 | 0.28 | 0.00 | 0.34 | 3.72e+06 | 8.0 |
| related_first | 57 | 117 | 0.88 | 0.65 | 0.07 | 0.02 | 0.21 | 0.05 | -0.02 | 0.01 | 0.01 | 0.68 | 0.39 | -0.11 | 0.00 | 7.45e+06 | 32.0 |
| together | 190 | 190 | 0.96 | 0.65 | 0.03 | 0.05 | 0.18 | 0.05 | -0.10 | -0.02 | 0.01 | 0.77 | 0.88 | -2.66 | 0.00 | 2.70e+07 | 32.0 |
| aux_true | 65 | 65 | 0.88 | 0.65 | 0.17 | 0.08 | 0.23 | 0.06 | 0.02 | 0.04 | 0.04 | 0.68 | 0.49 | -0.22 | 0.05 | 7.53e+06 | 32.0 |
| grown_related | 106 | 572 | 0.93 | 0.65 | 0.03 | 0.12 | 0.21 | 0.20 | -1.19 | -0.50 | 0.23 | 0.51 | 0.65 | -0.19 | 0.12 | 6.89e+05 | 1.7 |
| control_shuffled_related | 56 | 110 | 0.87 | 0.65 | 0.13 | 0.02 | 0.21 | 0.04 | -0.02 | 0.01 | 0.02 | 0.68 | 0.38 | -0.08 | 0.01 | 7.24e+06 | 32.0 |

### Task set `bracket`: mean over 30 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 498 | 498 | 0.44 | 0.32 | 0.40 | 0.02 | 0.37 | 0.53 | 0.28 | 0.41 | 0.41 | 0.65 | 0.89 | 0.00 | 0.00 | 3.17e+08 | 32.0 |
| grown_alone | 1660 | 1660 | 0.63 | 0.32 | 0.00 | 0.06 | 0.48 | 0.64 | 0.97 | 0.80 | 0.80 | 0.33 | 0.66 | 0.00 | 0.20 | 1.20e+08 | 7.0 |
| fixedwd_alone | 962 | 962 | 0.48 | 0.32 | 0.20 | 0.06 | 0.47 | 0.64 | 0.41 | 0.53 | 0.53 | 0.48 | 0.75 | 0.00 | 0.07 | 6.13e+08 | 32.0 |
| small_alone | 5928 | 5928 | 0.48 | 0.32 | 0.00 | 0.07 | 0.35 | 0.00 | -2.16 | -1.08 | -0.30 | 0.57 | 0.03 | -0.19 | 0.00 | 9.45e+08 | 8.0 |
| scalar_alone | 916 | 916 | 0.40 | 0.32 | 0.67 | 0.07 | 0.30 | 0.45 | 0.56 | 0.51 | 0.51 | 0.52 | 0.84 | 0.00 | 0.00 | 4.99e+08 | 32.0 |
| onehot_alone | 531 | 531 | 0.45 | 0.32 | 0.43 | 0.08 | 0.37 | 0.56 | 0.38 | 0.47 | 0.47 | 0.67 | 0.90 | 0.00 | 0.00 | 3.64e+08 | 32.0 |
| related_first | 445 | 556 | 0.45 | 0.32 | 0.33 | 0.06 | 0.41 | 0.54 | 0.32 | 0.43 | 0.43 | 0.69 | 0.89 | 0.09 | 0.00 | 2.92e+08 | 32.0 |
| together | 526 | 526 | 0.47 | 0.32 | 0.17 | 0.02 | 0.45 | 0.55 | 0.32 | 0.43 | 0.43 | 0.73 | 0.92 | -0.06 | 0.00 | 3.73e+08 | 32.0 |
| aux_true | 627 | 627 | 0.46 | 0.32 | 0.37 | 0.35 | 0.38 | 0.53 | 0.31 | 0.42 | 0.42 | 0.63 | 0.91 | -0.27 | 0.00 | 3.99e+08 | 32.0 |
| grown_related | 1904 | 3033 | 0.59 | 0.32 | 0.07 | 0.05 | 0.47 | 0.66 | 0.96 | 0.81 | 0.81 | 0.32 | 0.66 | -0.15 | 0.00 | 1.70e+08 | 7.7 |
| control_shuffled_related | 510 | 632 | 0.44 | 0.32 | 0.37 | 0.02 | 0.40 | 0.52 | 0.32 | 0.42 | 0.42 | 0.69 | 0.89 | -0.04 | 0.00 | 3.34e+08 | 32.0 |

### Does a higher world-model excess go with a better quality of learning? Spearman correlation (rank correlation, -1 to 1, 0 = no link)

Rows: the quantity paired with world-model excess Mx. Columns: inside each task set over every run (way x random start); all four sets pooled; across the way-means (one point per way and set).

| Paired with Mx | set arith | set count | set grid | set bracket | all runs pooled (95% interval from resampling runs) | across cell means |
|---|---|---|---|---|---|---|
| breadth | -0.07 | 0.02 | 0.14 | -0.07 | -0.29 (-0.34 to -0.24), n = 1200 | -0.33, n = 40 |
| breadth floored at -1 | -0.10 | 0.02 | 0.16 | -0.07 | -0.29 (-0.34 to -0.25), n = 1200 | -0.36, n = 40 |
| forward help, same skill | -0.09 | -0.03 | 0.08 | -0.06 | -0.24 (-0.29 to -0.19), n = 1200 | -0.25, n = 40 |
| forward help, other skill | -0.03 | 0.08 | 0.15 | -0.06 | -0.28 (-0.33 to -0.24), n = 1200 | -0.46, n = 40 |
| durability | 0.50 | -0.06 | -0.20 | -0.03 | -0.41 (-0.45 to -0.36), n = 1200 | -0.56, n = 40 |
| relearning saving | 0.40 | 0.15 | 0.30 | 0.02 | 0.06 (-0.01 to 0.11), n = 1200 | 0.01, n = 40 |
| head start | 0.14 | -0.02 | 0.16 | -0.16 | -0.38 (-0.43 to -0.33), n = 1200 | -0.54, n = 40 |

The same, leaving out the `aux_true` way (the only one asked for the quantity as an output):

| Paired with Mx | all runs pooled (n = 1080) |
|---|---|
| breadth | -0.31 (-0.36 to -0.26) |
| breadth floored at -1 | -0.31 (-0.36 to -0.27) |
| durability | -0.46 (-0.50 to -0.42) |
| relearning saving | -0.01 (-0.06 to 0.05) |

Within one way (differences between random starts only): mean over cells of the Spearman correlation of Mx with each outcome.

| Paired with Mx | mean within-cell correlation | cells used |
|---|---|---|
| breadth | -0.03 | 40 |
| breadth floored at -1 | -0.03 | 40 |
| durability | 0.04 | 40 |
| relearning saving | 0.10 | 40 |

### Early signals: Spearman correlation of a signal read when the target is learned (before any later task) with the later outcome, inside each task set

| Signal | with breadth: arith | count | grid | bracket | median of the four | with durability: median of the four | with relearning saving: median of the four |
|---|---|---|---|---|---|---|---|
| world-model excess when the target is learned | -0.07 | 0.02 | 0.14 | -0.07 | -0.02 | -0.04 | 0.22 |
| world-model excess when half the training questions are right | 0.06 | 0.14 | -0.01 | 0.05 | 0.05 | 0.01 | 0.06 |
| held-back accuracy of the target | -0.04 | -0.07 | -0.09 | 0.36 | -0.05 | -0.19 | -0.02 |
| minus exposures to learn the target | 0.07 | 0.06 | -0.14 | -0.22 | -0.04 | 0.23 | -0.11 |
| participation ratio of the hidden activity | 0.06 | 0.09 | -0.13 | -0.35 | -0.03 | 0.49 | 0.13 |
| minus first-layer weight size | 0.59 | 0.00 | 0.24 | 0.56 | 0.40 | -0.35 | -0.14 |

### Post hoc 1: the same correlations among the eight ways that all use 32 hidden neurons (so network size cannot explain them)

| Paired with Mx | inside each set: arith | count | grid | bracket | all these runs pooled |
|---|---|---|---|---|---|
| breadth | -0.10 | 0.05 | -0.03 | -0.03 | -0.37 (-0.43 to -0.31), n = 840 |
| breadth floored at -1 | -0.10 | 0.04 | -0.02 | -0.03 | -0.37 (-0.43 to -0.31), n = 840 |
| durability | 0.42 | -0.02 | 0.12 | -0.13 | -0.50 (-0.55 to -0.46), n = 840 |
| relearning saving | 0.27 | 0.20 | 0.20 | -0.02 | -0.03 (-0.10 to 0.04), n = 840 |

### Post hoc 2: what goes with breadth? Spearman correlation of breadth with other measures, inside each task set

| Paired with breadth | arith | count | grid | bracket | median |
|---|---|---|---|---|---|
| hidden neurons at the end (size of the network) | -0.36 | 0.01 | -0.32 | -0.32 | -0.32 |
| held-back accuracy of the target | -0.04 | -0.07 | -0.09 | 0.36 | -0.05 |
| world-model excess | -0.07 | 0.02 | 0.14 | -0.07 | -0.02 |
| durability | -0.21 | 0.07 | -0.10 | -0.43 | -0.15 |
| minus first-layer weight size | 0.59 | 0.00 | 0.24 | 0.56 | 0.40 |
| exposures to learn the target | -0.07 | -0.06 | 0.14 | 0.22 | 0.04 |

### Post hoc 3: held-back accuracy G against world-model excess Mx, and against durability (is a rule learned also a model of the world, and is it kept?)

| Pair | arith | count | grid | bracket |
|---|---|---|---|---|
| world-model excess with held-back accuracy | -0.41 | -0.12 | 0.16 | 0.08 |
| held-back accuracy with durability | -0.41 | -0.07 | 0.07 | -0.32 |
| held-back accuracy with breadth | -0.04 | -0.07 | -0.09 | 0.36 |

### The two-arm test (the owner's design): the target task taught after simpler related tasks (arm B) against taught alone (arm A), same network design, paired by random start

| Task set | Design | Exposures to learn the target: alone (median) | after related tasks (median) | Starts where the target needed fewer exposures after related tasks | Exposures in all, preparation included (median) | Durability alone | Durability after related | Held-back accuracy alone | after related | Relearning saving alone | after related |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arith | fixed 32 | 541 | 590 | 10 of 30 | 824 | 0.05 | 0.07 | 0.72 | 0.66 | 0.68 | 0.69 |
| arith | grown | 2520 | 1728 | 24 of 30 | 5135 | 0.01 | 0.01 | 0.93 | 0.95 | 0.48 | 0.35 |
| arith | fixed 32, control with shuffled related answers | 541 | 467 | 18 of 30 | 736 | 0.05 | 0.06 | 0.72 | 0.52 | 0.68 | 0.59 |
| count | fixed 32 | 198 | 184 | 22 of 30 | 266 | 0.09 | 0.09 | 0.52 | 0.52 | 0.68 | 0.58 |
| count | grown | 1676 | 1542 | 18 of 30 | 2552 | 0.08 | 0.09 | 0.90 | 0.95 | 0.69 | 0.78 |
| count | fixed 32, control with shuffled related answers | 198 | 208 | 15 of 30 | 288 | 0.09 | 0.09 | 0.52 | 0.50 | 0.68 | 0.60 |
| grid | fixed 32 | 54 | 57 | 10 of 30 | 116 | 0.67 | 0.70 | 0.90 | 0.90 | 0.38 | 0.47 |
| grid | grown | 159 | 96 | 19 of 30 | 498 | 0.44 | 0.51 | 0.95 | 0.95 | 0.77 | 0.74 |
| grid | fixed 32, control with shuffled related answers | 54 | 56 | 10 of 30 | 107 | 0.67 | 0.67 | 0.90 | 0.88 | 0.38 | 0.41 |
| bracket | fixed 32 | 496 | 450 | 21 of 30 | 570 | 0.65 | 0.69 | 0.43 | 0.46 | 0.90 | 0.88 |
| bracket | grown | 1618 | 1892 | 5 of 30 | 3072 | 0.33 | 0.32 | 0.63 | 0.59 | 0.71 | 0.74 |
| bracket | fixed 32, control with shuffled related answers | 496 | 485 | 13 of 30 | 604 | 0.65 | 0.69 | 0.43 | 0.44 | 0.90 | 0.90 |

### Early signals read inside one way only: mean over the cells (task set x way) of the Spearman correlation across random starts

| Signal | with breadth | with durability | with relearning saving | cells used |
|---|---|---|---|---|
| world-model excess when the target is learned | -0.03 | 0.04 | 0.10 | 40 |
| world-model excess when half the training questions are right | 0.01 | 0.02 | -0.02 | 36 |
| held-back accuracy of the target | -0.07 | 0.05 | 0.14 | 40 |
| minus exposures to learn the target | 0.07 | -0.11 | -0.46 | 39 |
| participation ratio of the hidden activity | 0.17 | 0.04 | -0.01 | 40 |
| minus first-layer weight size | -0.02 | -0.14 | -0.21 | 40 |
