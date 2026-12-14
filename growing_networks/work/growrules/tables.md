### gr01 (smallest network)
| Task and neuron kind | Runs that learned (of 10) | Hidden neurons at the end (median) | Smallest known fixed network (hidden) | Connections at the end (median) | Connections of the fixed network of that size (median) | Compute while growing (median) | Compute while removing (median) | Steps to learn (median) |
|---|---|---|---|---|---|---|---|---|
| calc p | 10 of 10 | 4 | 4 (fixed network learned on 10 of 10; one smaller: 1 of 10) | 143 | 161 | 3.55e+07 | 2.49e+07 | 2355 |
| calc a | 6 of 10 | 8 (n=6/10) | 8 (fixed network learned on 7 of 10; one smaller: 4 of 10) | 148 (n=6/10) | 213 (n=7/10) | 1.21e+08 (n=6/10) | 6.16e+07 (n=6/10) | 6940 (n=6/10) |
| B1 p | 10 of 10 | 3 | 3 (fixed network learned on 10 of 10; one smaller: 0 of 10) | 80 | 184 | 1.53e+07 | 1.01e+07 | 1555 |
| B1 a | 10 of 10 | 5 | 6 (fixed network learned on 9 of 10; one smaller: 5 of 10) | 73 | 205 (n=9/10) | 3.76e+07 | 1.81e+07 | 3990 |
| B2 p | 10 of 10 | 8 | 8 (fixed network learned on 10 of 10; one smaller: 0 of 0) | 353 | 544 | 8.45e+08 | 1.12e+09 | 3305 |
| B2 a | 0 of 10 | - | 16 (fixed network learned on 5 of 10; one smaller: 0 of 0) | - | 656 (n=5/10) | - | - | - |

### gr03 (cheaper removal)
| Task | Removal policy | Runs where it was run | Hidden neurons at end (median) | Connections at end (median) | Compute spent removing (median) | Every training question still right |
|---|---|---|---|---|---|---|
| calc_p | R0 | 10 | 4 | 95 | 1.05e+09 | 10 of 10 |
| calc_p | R1 | 10 | 4 | 143 | 2.49e+07 | 10 of 10 |
| calc_p | R2 | 10 | 4 | 143 | 8.84e+07 | 10 of 10 |
| calc_p | R3 | 10 | 4 | 151 | 1.01e+08 | 10 of 10 |
| calc_a | R0 | 6 | 8 | 104 | 1.46e+09 | 6 of 6 |
| calc_a | R1 | 6 | 8 | 148 | 6.16e+07 | 6 of 6 |
| calc_a | R2 | 6 | 8 | 143 | 1.91e+08 | 6 of 6 |
| calc_a | R3 | 6 | 8 | 164 | 1.50e+08 | 6 of 6 |
| B1_p | R0 | 10 | 3 | 51 | 1.45e+08 | 10 of 10 |
| B1_p | R1 | 10 | 3 | 80 | 1.01e+07 | 10 of 10 |
| B1_p | R2 | 10 | 3 | 80 | 1.52e+07 | 10 of 10 |
| B1_p | R3 | 10 | 3 | 153 | 5.98e+07 | 10 of 10 |
| B1_a | R0 | 10 | 5 | 55 | 1.70e+08 | 10 of 10 |
| B1_a | R1 | 10 | 5 | 73 | 1.81e+07 | 10 of 10 |
| B1_a | R2 | 10 | 5 | 72 | 3.52e+07 | 10 of 10 |
| B1_a | R3 | 10 | 5 | 80 | 2.56e+07 | 10 of 10 |
| B2_p | R1 | 10 | 8 | 353 | 1.12e+09 | 10 of 10 |
| B2_p | R3 | 10 | 8 | 422 | 4.16e+09 | 10 of 10 |

### gr02 (choices of O2)
| Task | Variant | Runs that learned | Steps to learn (median) | Hidden neurons grown (median) | Hidden neurons after removal (median) | Compute growing (median) | Compute removing (median) |
|---|---|---|---|---|---|---|---|
| calc_p | aligned_1 | 8 of 8 | 2280 | 4 | 4 | 3.31e+07 | 2.48e+07 |
| calc_p | random_1 | 8 of 8 | 2420 | 4 | 4 | 2.97e+07 | 2.44e+07 |
| calc_p | aligned_3 | 8 of 8 | 1065 | 4 | 4 | 1.77e+07 | 2.41e+07 |
| calc_p | random_3 | 8 of 8 | 1145 | 4 | 4 | 1.22e+07 | 2.45e+07 |
| calc_p | removal order: importance (from a random-start network grown two at a time, wait 100: median 5 neurons) | 8 grown | - | - | 4 | - | 4.14e+07 |
| calc_p | removal order: creation (from a random-start network grown two at a time, wait 100: median 5 neurons) | 8 grown | - | - | 4 | - | 4.14e+07 |
| calc_p | removal order: outgoing (from a random-start network grown two at a time, wait 100: median 5 neurons) | 8 grown | - | - | 4 | - | 3.16e+07 |
| B1_p | aligned_1 | 8 of 8 | 1555 | 3 | 3 | 1.53e+07 | 1.02e+07 |
| B1_p | random_1 | 8 of 8 | 1710 | 3 | 3 | 1.40e+07 | 1.01e+07 |
| B1_p | aligned_3 | 8 of 8 | 990 | 4 | 3 | 1.14e+07 | 2.16e+07 |
| B1_p | random_3 | 8 of 8 | 930 | 4 | 3 | 5.62e+06 | 2.05e+07 |
| B1_p | removal order: importance (from a random-start network grown two at a time, wait 100: median 3 neurons) | 8 grown | - | - | 3 | - | 9.46e+06 |
| B1_p | removal order: creation (from a random-start network grown two at a time, wait 100: median 3 neurons) | 8 grown | - | - | 3 | - | 9.44e+06 |
| B1_p | removal order: outgoing (from a random-start network grown two at a time, wait 100: median 3 neurons) | 8 grown | - | - | 3 | - | 9.44e+06 |
| B1_a | aligned_1 | 8 of 8 | 4230 | 6 | 5 | 4.00e+07 | 2.25e+07 |
| B1_a | random_1 | 8 of 8 | 4785 | 5 | 5 | 4.14e+07 | 1.81e+07 |
| B1_a | aligned_3 | 8 of 8 | 3325 | 7 | 5 | 3.77e+07 | 5.66e+07 |
| B1_a | random_3 | 7 of 8 | 2700 (n=7/8) | 7 (n=7/8) | 5 (n=7/8) | 2.55e+07 (n=7/8) | 5.67e+07 (n=7/8) |
| B1_a | removal order: importance (from a random-start network grown two at a time, wait 100: median 5 neurons) | 8 grown | - | - | 5 | - | 1.75e+07 |
| B1_a | removal order: creation (from a random-start network grown two at a time, wait 100: median 5 neurons) | 8 grown | - | - | 5 | - | 1.75e+07 |
| B1_a | removal order: outgoing (from a random-start network grown two at a time, wait 100: median 5 neurons) | 8 grown | - | - | 5 | - | 1.75e+07 |

### gr04 share of held-back questions right: after growing → after removal (median over runs that learned)
| Task and kind | Commonest-answer floor | fixed20 | grow_w200 | grow_w1000 | decay_w200 | decay_w1000 | pull_w200 | pull_w1000 | post_w200 |
|---|---|---|---|---|---|---|---|---|---|
| sumdiff_a | 0.03 | 0.03 → - | 0.08 → 0.12 | 0.09 → 0.11 | 0.32 → 0.35 | 0.59 → 0.55 | 0.06 (n=5/6) → 0.06 (n=5/6) | 0.11 → 0.08 | 0.08 → 0.11 |
| compare_a | 0.36 | 0.81 → - | 0.88 → 0.90 | 0.88 → 0.90 | 0.88 → 0.88 | 0.88 → 0.88 | 0.88 → 0.81 | 0.88 → 0.81 | 0.88 → 0.81 |
| calc_a | 0.19 | 0.12 → - | 0.19 (n=3/6) → 0.19 (n=3/6) | 0.12 (n=5/6) → 0.12 (n=5/6) | 0.06 → 0.06 | 0.12 → 0.06 | 0.12 → 0.16 | 0.06 (n=5/6) → 0.06 (n=5/6) | 0.19 (n=3/6) → 0.06 (n=3/6) |
| calc_p | 0.19 | 0.09 → - | 0.06 → 0.06 | 0.06 → 0.06 | 0.06 → 0.06 | 0.03 → 0.03 | 0.00 → 0.00 | 0.00 → 0.00 | 0.06 → 0.06 |
| B1_a | 0.33 | 0.22 → - | 0.22 → 0.22 | 0.22 → 0.17 | 0.11 → 0.11 | 0.06 → 0.06 | 0.22 → 0.11 | 0.22 → 0.11 | 0.22 → 0.22 |
| B1_p | 0.33 | 0.11 → - | 0.11 → 0.17 | 0.06 → 0.06 | 0.06 → 0.06 | 0.11 → 0.06 | 0.06 → 0.11 | 0.00 → 0.11 | 0.11 → 0.11 |
| B2_a | 0.32 | 0.25 → - | 0.28 (n=2/6) → 0.27 (n=2/6) | 0.29 (n=2/6) → 0.28 (n=2/6) | - → - | - → - | 0.30 (n=3/6) → 0.23 (n=3/6) | 0.28 (n=1/6) → 0.27 (n=1/6) | 0.28 (n=2/6) → 0.23 (n=2/6) |
| B2_p | 0.32 | 0.23 → - | 0.22 → 0.21 | 0.20 → 0.18 | 0.20 (n=1/6) → 0.23 (n=1/6) | 0.20 (n=1/6) → 0.22 (n=1/6) | 0.16 → 0.14 | 0.17 → 0.17 | 0.22 → 0.21 |

### gr04 runs that learned every training question
| Task and kind | Runs that learned (all variants shown as learned/6) | fixed20 | grow_w200 | grow_w1000 | decay_w200 | decay_w1000 | pull_w200 | pull_w1000 | post_w200 |
|---|---|---|---|---|---|---|---|---|---|
| sumdiff_a | - | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 6/6 |
| compare_a | - | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| calc_a | - | 6/6 | 3/6 | 5/6 | 6/6 | 6/6 | 6/6 | 5/6 | 3/6 |
| calc_p | - | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| B1_a | - | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| B1_p | - | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| B2_a | - | 6/6 | 2/6 | 2/6 | 0/6 | 0/6 | 3/6 | 1/6 | 2/6 |
| B2_p | - | 6/6 | 6/6 | 6/6 | 1/6 | 1/6 | 6/6 | 6/6 | 6/6 |

### gr04 hidden neurons: grown → removed (median); connections after removal
| Task and kind | Commonest-answer floor | fixed20 | grow_w200 | grow_w1000 | decay_w200 | decay_w1000 | pull_w200 | pull_w1000 | post_w200 |
|---|---|---|---|---|---|---|---|---|---|
| sumdiff_a | - | 20 → -; conns - | 8 → 8; conns 164 | 8 → 8; conns 165 | 3 → 3; conns 75 | 2 → 2; conns 63 | 7 (n=5/6) → 7 (n=5/6); conns 158 (n=5/6) | 9 → 8; conns 160 | 8 → 8; conns 168 |
| compare_a | - | 20 → -; conns - | 2 → 1; conns 15 | 2 → 1; conns 15 | 1 → 1; conns 12 | 1 → 1; conns 12 | 2 → 1; conns 14 | 2 → 1; conns 15 | 2 → 1; conns 14 |
| calc_a | - | 20 → -; conns - | 6 (n=3/6) → 5 (n=3/6); conns 105 (n=3/6) | 5 (n=5/6) → 5 (n=5/6); conns 105 (n=5/6) | 6 → 6; conns 122 | 6 → 6; conns 122 | 6 → 6; conns 107 | 5 (n=5/6) → 5 (n=5/6); conns 101 (n=5/6) | 6 (n=3/6) → 6 (n=3/6); conns 107 (n=3/6) |
| calc_p | - | 20 → -; conns - | 3 → 3; conns 109 | 3 → 3; conns 110 | 4 → 4; conns 112 | 4 → 4; conns 109 | 4 → 4; conns 113 | 3 → 3; conns 104 | 3 → 3; conns 110 |
| B1_a | - | 20 → -; conns - | 4 → 4; conns 56 | 4 → 4; conns 56 | 4 → 4; conns 58 | 4 → 4; conns 57 | 4 → 4; conns 56 | 4 → 4; conns 57 | 4 → 4; conns 54 |
| B1_p | - | 20 → -; conns - | 2 → 2; conns 58 | 2 → 2; conns 56 | 3 → 3; conns 58 | 3 → 2; conns 57 | 2 → 2; conns 54 | 2 → 2; conns 55 | 2 → 2; conns 56 |
| B2_a | - | 20 → -; conns - | 10 (n=2/6) → 10 (n=2/6); conns 266 (n=2/6) | 9 (n=2/6) → 9 (n=2/6); conns 239 (n=2/6) | - → -; conns - | - → -; conns - | 11 (n=3/6) → 11 (n=3/6); conns 263 (n=3/6) | 10 (n=1/6) → 10 (n=1/6); conns 244 (n=1/6) | 10 (n=2/6) → 10 (n=2/6); conns 266 (n=2/6) |
| B2_p | - | 20 → -; conns - | 7 → 7; conns 306 | 6 → 6; conns 278 | 15 (n=1/6) → 6 (n=1/6); conns 260 (n=1/6) | 13 (n=1/6) → 7 (n=1/6); conns 279 (n=1/6) | 8 → 8; conns 286 | 7 → 7; conns 256 | 7 → 6; conns 288 |

### gr05 (pushing sums)
| Weight decay and wait | Runs that learned (of 6) | Held-back sums right, after growing (median) | after removal (median) | Hidden neurons after removal (median) | Steps to learn (median) |
|---|---|---|---|---|---|
| decay0.01_w1000 | 6 of 6 | 0.59 | 0.55 | 2 | 10800 |
| decay0.03_w1000 | 6 of 6 | 0.71 | 0.65 | 2 | 9885 |
| decay0.1_w1000 | 6 of 6 | 0.52 | 0.53 | 3 | 13935 |
| decay0.03_w3000 | 6 of 6 | 0.71 | 0.71 | 2 | 12015 |
| decay0.1_w3000 | 6 of 6 | 0.71 | 0.68 | 3 | 16700 |