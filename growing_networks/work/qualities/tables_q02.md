
### Task set `arith`: mean over 10 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 606 | 606 | 0.74 | 0.15 | 0.00 | 0.15 | -0.05 | -1.06 | -1.13 | -1.09 | -0.76 | 0.08 | 0.68 | 0.00 | 0.00 | 4.08e+08 | 32.0 |
| grown_alone | 2400 | 2400 | 0.92 | 0.15 | 0.00 | 0.09 | -0.08 | 0.58 | 0.42 | 0.50 | 0.51 | 0.01 | 0.44 | 0.05 | 0.00 | 8.79e+07 | 4.2 |
| fixedwd_alone | 951 | 951 | 0.84 | 0.15 | 0.00 | 0.10 | -0.06 | -1.24 | -0.67 | -0.95 | -0.72 | 0.01 | 0.32 | 0.00 | 0.00 | 6.40e+08 | 32.0 |
| small_alone | 6000 | 6000 | 0.95 | 0.15 | 0.00 | 0.05 | -0.02 | -4.29 | -8.56 | -6.42 | -0.94 | 0.02 | 0.07 | -0.20 | 0.00 | 1.01e+09 | 8.0 |
| scalar_alone | 1305 | 1305 | 0.96 | 0.15 | 0.00 | 0.18 | -0.01 | -1.24 | -0.89 | -1.07 | -0.74 | 0.04 | 0.73 | 0.00 | 0.00 | 7.07e+08 | 32.0 |
| onehot_alone | 644 | 644 | 0.62 | 0.15 | 0.00 | 0.20 | -0.03 | -0.60 | -0.61 | -0.60 | -0.51 | 0.02 | 0.62 | 0.00 | 0.00 | 4.76e+08 | 32.0 |
| related_first | 684 | 923 | 0.68 | 0.15 | 0.00 | 0.24 | -0.04 | -1.03 | -0.84 | -0.93 | -0.72 | 0.10 | 0.72 | -0.17 | 0.00 | 4.93e+08 | 32.0 |
| together | 543 | 543 | 0.73 | 0.15 | 0.00 | 0.20 | 0.03 | -0.85 | -0.50 | -0.68 | -0.54 | 0.18 | 0.72 | 0.05 | 0.00 | 4.81e+08 | 32.0 |
| aux_true | 772 | 772 | 0.76 | 0.15 | 0.00 | 0.70 | -0.04 | -1.54 | -0.67 | -1.10 | -0.70 | 0.12 | 0.60 | -0.28 | 0.00 | 5.20e+08 | 32.0 |
| grown_related | 1848 | 5487 | 0.95 | 0.15 | 0.00 | 0.09 | -0.08 | 0.46 | 0.47 | 0.47 | 0.47 | 0.01 | 0.22 | 0.25 | 0.00 | 1.28e+08 | 4.2 |
| control_shuffled_related | 508 | 768 | 0.54 | 0.15 | 0.00 | 0.11 | -0.05 | -0.61 | -0.53 | -0.57 | -0.48 | 0.07 | 0.63 | 0.13 | 0.00 | 3.78e+08 | 32.0 |

### Task set `count`: mean over 10 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 237 | 237 | 0.50 | 0.27 | 0.20 | 0.21 | 0.06 | 0.19 | -0.10 | 0.05 | 0.05 | 0.09 | 0.68 | 0.00 | 0.00 | 2.25e+07 | 32.0 |
| grown_alone | 1625 | 1625 | 0.88 | 0.27 | 0.00 | 0.18 | -0.01 | 0.37 | 0.01 | 0.19 | 0.21 | 0.08 | 0.70 | 0.07 | 0.10 | 6.98e+06 | 2.7 |
| fixedwd_alone | 324 | 324 | 0.66 | 0.27 | 0.00 | 0.23 | 0.07 | 0.26 | -0.50 | -0.12 | -0.08 | 0.08 | 0.41 | 0.00 | 0.03 | 3.07e+07 | 32.0 |
| small_alone | 1712 | 1712 | 0.87 | 0.27 | 0.00 | 0.17 | 0.10 | -0.84 | -1.25 | -1.05 | -0.25 | 0.07 | -0.12 | 0.00 | 0.00 | 4.06e+07 | 8.0 |
| related_first | 179 | 265 | 0.49 | 0.27 | 0.30 | 0.22 | 0.09 | 0.23 | -0.13 | 0.05 | 0.06 | 0.08 | 0.50 | 0.21 | 0.00 | 1.86e+07 | 32.0 |
| together | 257 | 257 | 0.60 | 0.27 | 0.10 | 0.20 | 0.19 | 0.31 | -0.02 | 0.14 | 0.14 | 0.10 | 0.73 | -0.11 | 0.00 | 3.35e+07 | 32.0 |
| aux_true | 276 | 276 | 0.48 | 0.27 | 0.30 | 0.55 | 0.07 | 0.09 | 0.01 | 0.05 | 0.05 | 0.09 | 0.69 | -0.18 | 0.00 | 2.62e+07 | 32.0 |
| grown_related | 2045 | 3140 | 0.96 | 0.27 | 0.00 | 0.20 | 0.01 | 0.31 | -0.41 | -0.05 | 0.11 | 0.08 | 0.83 | -0.26 | 0.00 | 9.56e+06 | 2.1 |
| control_shuffled_related | 241 | 330 | 0.53 | 0.27 | 0.30 | 0.19 | 0.08 | 0.20 | -0.07 | 0.06 | 0.06 | 0.10 | 0.59 | -0.07 | 0.00 | 2.47e+07 | 32.0 |

### Task set `grid`: mean over 10 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 55 | 55 | 0.88 | 0.65 | 0.20 | -0.00 | 0.20 | 0.02 | -0.02 | 0.00 | 0.00 | 0.69 | 0.38 | 0.00 | 0.03 | 6.35e+06 | 32.0 |
| grown_alone | 178 | 178 | 0.87 | 0.65 | 0.10 | 0.15 | 0.25 | 0.17 | 0.21 | 0.19 | 0.20 | 0.53 | 0.82 | -0.00 | 0.33 | 6.60e+05 | 1.4 |
| fixedwd_alone | 55 | 55 | 0.89 | 0.65 | 0.10 | -0.00 | 0.22 | 0.04 | 0.01 | 0.02 | 0.02 | 0.61 | 0.33 | 0.00 | 0.05 | 6.32e+06 | 32.0 |
| small_alone | 131 | 131 | 0.88 | 0.65 | 0.00 | 0.05 | 0.26 | -0.05 | 0.09 | 0.02 | 0.10 | 0.62 | 0.25 | 0.00 | 0.30 | 3.78e+06 | 8.0 |
| related_first | 57 | 118 | 0.86 | 0.65 | 0.10 | -0.02 | 0.18 | 0.03 | -0.00 | 0.01 | 0.01 | 0.67 | 0.43 | -0.07 | 0.00 | 7.39e+06 | 32.0 |
| together | 196 | 196 | 0.96 | 0.65 | 0.00 | 0.03 | 0.15 | 0.02 | -0.03 | -0.00 | -0.00 | 0.80 | 0.90 | -2.67 | 0.00 | 2.79e+07 | 32.0 |
| aux_true | 63 | 63 | 0.88 | 0.65 | 0.10 | 0.06 | 0.20 | 0.03 | 0.05 | 0.04 | 0.04 | 0.69 | 0.53 | -0.17 | 0.03 | 7.30e+06 | 32.0 |
| grown_related | 119 | 516 | 0.95 | 0.65 | 0.00 | 0.13 | 0.24 | 0.37 | 0.31 | 0.34 | 0.34 | 0.58 | 0.73 | 0.27 | 0.15 | 7.61e+05 | 1.8 |
| control_shuffled_related | 52 | 104 | 0.86 | 0.65 | 0.10 | -0.01 | 0.18 | 0.05 | -0.03 | 0.01 | 0.01 | 0.67 | 0.36 | 0.04 | 0.00 | 6.67e+06 | 32.0 |

### Task set `bracket`: mean over 10 random starts

| Way of teaching | exposures to learn the target (steps) | exposures in all, preparation included | held-back accuracy G | commonest-answer share | share of runs that memorised | world-model excess | head start Z | forward help, same skill | forward help, other skill | breadth (mean forward help) | breadth, each help floored at -1 | durability D | relearning saving R | help to the target itself | share of new tasks where preparation paid for itself | compute to teach target (multiplications and additions) | hidden neurons at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_alone | 494 | 494 | 0.44 | 0.32 | 0.30 | 0.03 | 0.37 | 0.51 | 0.22 | 0.36 | 0.36 | 0.66 | 0.90 | 0.00 | 0.00 | 3.15e+08 | 32.0 |
| grown_alone | 1551 | 1551 | 0.62 | 0.32 | 0.00 | 0.07 | 0.50 | 0.63 | 0.97 | 0.80 | 0.80 | 0.34 | 0.65 | 0.05 | 0.20 | 1.10e+08 | 7.0 |
| fixedwd_alone | 979 | 979 | 0.46 | 0.32 | 0.20 | 0.05 | 0.45 | 0.61 | 0.35 | 0.48 | 0.48 | 0.47 | 0.72 | 0.00 | 0.07 | 6.24e+08 | 32.0 |
| small_alone | 6000 | 6000 | 0.42 | 0.32 | 0.00 | 0.07 | 0.33 | 0.00 | -1.93 | -0.96 | -0.32 | 0.52 | 0.00 | -0.20 | 0.00 | 9.56e+08 | 8.0 |
| scalar_alone | 899 | 899 | 0.38 | 0.32 | 0.60 | 0.08 | 0.30 | 0.46 | 0.51 | 0.48 | 0.48 | 0.53 | 0.84 | 0.00 | 0.00 | 4.89e+08 | 32.0 |
| onehot_alone | 536 | 536 | 0.45 | 0.32 | 0.40 | 0.11 | 0.35 | 0.57 | 0.34 | 0.46 | 0.46 | 0.69 | 0.92 | 0.00 | 0.00 | 3.67e+08 | 32.0 |
| related_first | 436 | 563 | 0.44 | 0.32 | 0.40 | 0.07 | 0.41 | 0.53 | 0.28 | 0.40 | 0.40 | 0.69 | 0.88 | 0.11 | 0.00 | 2.87e+08 | 32.0 |
| together | 525 | 525 | 0.47 | 0.32 | 0.20 | 0.02 | 0.44 | 0.56 | 0.25 | 0.40 | 0.40 | 0.74 | 0.91 | -0.07 | 0.00 | 3.72e+08 | 32.0 |
| aux_true | 646 | 646 | 0.48 | 0.32 | 0.20 | 0.35 | 0.37 | 0.50 | 0.20 | 0.35 | 0.35 | 0.62 | 0.91 | -0.32 | 0.00 | 4.12e+08 | 32.0 |
| grown_related | 1924 | 3031 | 0.60 | 0.32 | 0.00 | 0.08 | 0.47 | 0.66 | 0.96 | 0.81 | 0.81 | 0.33 | 0.73 | -0.18 | 0.00 | 1.63e+08 | 7.2 |
| control_shuffled_related | 532 | 668 | 0.44 | 0.32 | 0.30 | 0.03 | 0.40 | 0.51 | 0.31 | 0.41 | 0.41 | 0.71 | 0.90 | -0.09 | 0.00 | 3.49e+08 | 32.0 |

### Does a higher world-model excess go with a better quality of learning? Spearman correlation (rank correlation, -1 to 1, 0 = no link)

Rows: the quantity paired with world-model excess Mx. Columns: inside each task set over every run (way x random start); all four sets pooled; across the way-means (one point per way and set).

| Paired with Mx | set arith | set count | set grid | set bracket | all runs pooled (95% interval from resampling runs) | across cell means |
|---|---|---|---|---|---|---|
| breadth | -0.00 | 0.05 | 0.25 | 0.02 | -0.24 (-0.31 to -0.15), n = 400 | -0.24, n = 40 |
| breadth floored at -1 | -0.01 | 0.05 | 0.25 | 0.02 | -0.23 (-0.31 to -0.15), n = 400 | -0.23, n = 40 |
| forward help, same skill | -0.01 | -0.06 | 0.25 | -0.00 | -0.17 (-0.25 to -0.08), n = 400 | -0.18, n = 40 |
| forward help, other skill | -0.01 | 0.14 | 0.19 | 0.03 | -0.25 (-0.32 to -0.16), n = 400 | -0.37, n = 40 |
| durability | 0.50 | -0.08 | -0.09 | -0.13 | -0.44 (-0.51 to -0.35), n = 400 | -0.56, n = 40 |
| relearning saving | 0.48 | 0.29 | 0.39 | 0.05 | 0.16 (0.07 to 0.25), n = 400 | 0.10, n = 40 |
| head start | 0.14 | -0.05 | 0.13 | -0.04 | -0.33 (-0.41 to -0.24), n = 400 | -0.46, n = 40 |

The same, leaving out the `aux_true` way (the only one asked for the quantity as an output):

| Paired with Mx | all runs pooled (n = 360) |
|---|---|
| breadth | -0.24 (-0.31 to -0.15) |
| breadth floored at -1 | -0.23 (-0.31 to -0.15) |
| durability | -0.48 (-0.56 to -0.40) |
| relearning saving | 0.12 (0.02 to 0.23) |

Within one way (differences between random starts only): mean over cells of the Spearman correlation of Mx with each outcome.

| Paired with Mx | mean within-cell correlation | cells used |
|---|---|---|
| breadth | 0.05 | 40 |
| breadth floored at -1 | 0.04 | 40 |
| durability | 0.06 | 40 |
| relearning saving | 0.21 | 39 |

### Early signals: Spearman correlation of a signal read when the target is learned (before any later task) with the later outcome, inside each task set

| Signal | with breadth: arith | count | grid | bracket | median of the four | with durability: median of the four | with relearning saving: median of the four |
|---|---|---|---|---|---|---|---|
| world-model excess when the target is learned | -0.00 | 0.05 | 0.25 | 0.02 | 0.03 | -0.08 | 0.34 |
| world-model excess when half the training questions are right | 0.05 | 0.04 | -0.11 | 0.08 | 0.05 | 0.08 | 0.09 |
| held-back accuracy of the target | -0.03 | -0.14 | 0.18 | 0.28 | 0.07 | -0.23 | 0.03 |
| minus exposures to learn the target | 0.05 | 0.17 | -0.30 | -0.25 | -0.10 | 0.29 | -0.07 |
| participation ratio of the hidden activity | 0.06 | 0.16 | -0.32 | -0.33 | -0.13 | 0.46 | 0.10 |
| minus first-layer weight size | 0.58 | 0.07 | 0.34 | 0.49 | 0.42 | -0.33 | -0.08 |

### Post hoc 1: the same correlations among the eight ways that all use 32 hidden neurons (so network size cannot explain them)

| Paired with Mx | inside each set: arith | count | grid | bracket | all these runs pooled |
|---|---|---|---|---|---|
| breadth | 0.09 | -0.04 | -0.17 | -0.01 | -0.32 (-0.41 to -0.22), n = 280 |
| breadth floored at -1 | 0.13 | -0.06 | -0.17 | -0.01 | -0.32 (-0.41 to -0.22), n = 280 |
| durability | 0.44 | -0.06 | 0.36 | -0.13 | -0.53 (-0.60 to -0.45), n = 280 |
| relearning saving | 0.29 | 0.41 | 0.15 | 0.10 | 0.07 (-0.05 to 0.19), n = 280 |

### Post hoc 2: what goes with breadth? Spearman correlation of breadth with other measures, inside each task set

| Paired with breadth | arith | count | grid | bracket | median |
|---|---|---|---|---|---|
| hidden neurons at the end (size of the network) | -0.37 | 0.04 | -0.43 | -0.34 | -0.35 |
| held-back accuracy of the target | -0.03 | -0.14 | 0.18 | 0.28 | 0.07 |
| world-model excess | -0.00 | 0.05 | 0.25 | 0.02 | 0.03 |
| durability | -0.20 | 0.08 | -0.27 | -0.36 | -0.23 |
| minus first-layer weight size | 0.58 | 0.07 | 0.34 | 0.49 | 0.42 |
| exposures to learn the target | -0.05 | -0.17 | 0.30 | 0.25 | 0.10 |

### Post hoc 3: held-back accuracy G against world-model excess Mx, and against durability (is a rule learned also a model of the world, and is it kept?)

| Pair | arith | count | grid | bracket |
|---|---|---|---|---|
| world-model excess with held-back accuracy | -0.37 | -0.09 | 0.07 | 0.14 |
| held-back accuracy with durability | -0.44 | -0.08 | -0.04 | -0.37 |
| held-back accuracy with breadth | -0.03 | -0.14 | 0.18 | 0.28 |

### The two-arm test (the owner's design): the target task taught after simpler related tasks (arm B) against taught alone (arm A), same network design, paired by random start

| Task set | Design | Exposures to learn the target: alone (median) | after related tasks (median) | Starts where the target needed fewer exposures after related tasks | Exposures in all, preparation included (median) | Durability alone | Durability after related | Held-back accuracy alone | after related | Relearning saving alone | after related |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arith | fixed 32 | 610 | 640 | 3 of 10 | 848 | 0.07 | 0.12 | 0.74 | 0.66 | 0.73 | 0.76 |
| arith | grown | 2332 | 1554 | 9 of 10 | 4883 | 0.01 | 0.01 | 0.92 | 0.94 | 0.54 | 0.20 |
| arith | fixed 32, control with shuffled related answers | 610 | 479 | 7 of 10 | 745 | 0.07 | 0.06 | 0.74 | 0.56 | 0.73 | 0.68 |
| count | fixed 32 | 244 | 174 | 9 of 10 | 263 | 0.08 | 0.08 | 0.50 | 0.50 | 0.78 | 0.54 |
| count | grown | 1663 | 1857 | 5 of 10 | 3186 | 0.08 | 0.08 | 0.93 | 0.98 | 0.72 | 0.86 |
| count | fixed 32, control with shuffled related answers | 244 | 244 | 4 of 10 | 338 | 0.08 | 0.09 | 0.50 | 0.48 | 0.78 | 0.64 |
| grid | fixed 32 | 56 | 59 | 4 of 10 | 120 | 0.67 | 0.66 | 0.93 | 0.88 | 0.50 | 0.47 |
| grid | grown | 196 | 93 | 8 of 10 | 402 | 0.44 | 0.62 | 0.86 | 0.98 | 0.85 | 0.72 |
| grid | fixed 32, control with shuffled related answers | 56 | 54 | 5 of 10 | 104 | 0.67 | 0.66 | 0.93 | 0.86 | 0.50 | 0.41 |
| bracket | fixed 32 | 493 | 444 | 7 of 10 | 570 | 0.65 | 0.70 | 0.43 | 0.44 | 0.90 | 0.88 |
| bracket | grown | 1616 | 1886 | 0 of 10 | 3084 | 0.32 | 0.32 | 0.60 | 0.60 | 0.72 | 0.78 |
| bracket | fixed 32, control with shuffled related answers | 493 | 538 | 4 of 10 | 672 | 0.65 | 0.70 | 0.43 | 0.44 | 0.90 | 0.90 |

### Early signals read inside one way only: mean over the cells (task set x way) of the Spearman correlation across random starts

| Signal | with breadth | with durability | with relearning saving | cells used |
|---|---|---|---|---|
| world-model excess when the target is learned | 0.05 | 0.06 | 0.21 | 40 |
| world-model excess when half the training questions are right | 0.06 | 0.03 | -0.04 | 36 |
| held-back accuracy of the target | -0.04 | -0.04 | 0.08 | 40 |
| minus exposures to learn the target | 0.02 | -0.13 | -0.51 | 38 |
| participation ratio of the hidden activity | 0.11 | 0.02 | -0.07 | 40 |
| minus first-layer weight size | 0.02 | -0.15 | -0.08 | 40 |
