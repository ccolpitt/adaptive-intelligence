
=== k1 (10 seeds) ===

| Arm | Every task learned (runs of 10) | Learning compute ratio by formula vs separate (median, range) | Learning compute ratio in seconds vs separate | Same vs separate given all inputs, formula / seconds | Exposure ratio vs separate | Memory ratio vs separate | Hidden neurons |
|---|---|---|---|---|---|---|---|
| full | 10 | 3.5 (3.0 to 5.6) | 1.47 (1.16 to 1.95) | 2.9 (2.6 to 3.2) / 1.42 (1.21 to 2.10) | 1.00 (0.79 to 1.25) | 2.35 (2.04 to 2.96) | 46 (42 to 48) |
| faithful | 10 | 6.7 (5.1 to 9.2) | 1.40 (1.13 to 1.75) | 5.8 (3.4 to 7.4) / 1.46 (1.03 to 1.62) | 1.57 (1.20 to 1.88) | 1.57 (1.35 to 2.10) | 30 (26 to 38) |
| faithful_open | 10 | 8.2 (5.5 to 13.4) | 1.28 (1.09 to 1.77) | 6.4 (4.5 to 9.0) / 1.30 (0.97 to 1.63) | 1.65 (1.35 to 2.25) | 1.80 (1.44 to 2.10) | 33 (30 to 38) |
| faithful_reversed | 10 | 9.5 (5.9 to 12.4) | 1.55 (1.20 to 1.77) | 7.1 (5.2 to 9.6) / 1.44 (1.24 to 1.79) | 1.93 (1.53 to 2.30) | 2.12 (1.73 to 2.68) | 42 (36 to 48) |
| sep (reference) | 10 | 372 (294 to 454) million multiply-adds | 1.47 (1.30 to 1.64) s | | | 925 (812 to 1028) numbers | 44 (38 to 50) |
| sep_all (reference) | 10 | 463 (384 to 514) million multiply-adds | 1.50 (1.31 to 1.68) s | | | 1276 (1218 to 1334) numbers | 44 (42 to 46) |
- full: ratio below 1 in seconds on 0 of 10 runs, by formula on 0.
- faithful: ratio below 1 in seconds on 0 of 10 runs, by formula on 0.
- faithful_open: ratio below 1 in seconds on 0 of 10 runs, by formula on 0.
- faithful_reversed: ratio below 1 in seconds on 0 of 10 runs, by formula on 0.

=== l4 (10 seeds) ===

| Arm | Every task learned (runs of 10) | Learning compute ratio by formula vs separate (median, range) | Learning compute ratio in seconds vs separate | Same vs separate given all inputs, formula / seconds | Exposure ratio vs separate | Memory ratio vs separate | Hidden neurons |
|---|---|---|---|---|---|---|---|
| full | 10 | 18.8 (15.2 to 30.6) | 2.62 (2.32 to 2.95) | 7.0 (5.6 to 11.1) / 2.28 (1.97 to 2.56) | 1.06 (0.84 to 1.24) | 6.00 (5.13 to 7.70) | 84 (74 to 104) |
| faithful | 10 | 22.8 (17.6 to 38.5) | 1.65 (1.39 to 2.07) | 8.4 (6.6 to 11.3) / 1.46 (1.25 to 1.61) | 1.27 (0.97 to 1.65) | 3.56 (3.30 to 5.06) | 52 (46 to 64) |
| faithful_open | 10 | 61.0 (30.4 to 117.6) | 2.20 (1.65 to 3.64) | 23.4 (11.8 to 43.6) / 2.13 (1.39 to 3.10) | 2.02 (1.35 to 2.95) | 5.98 (4.67 to 8.92) | 83 (68 to 130) |
| faithful_random | 10 | 37.0 (20.5 to 58.9) | 2.16 (1.59 to 2.50) | 13.6 (9.4 to 21.4) / 1.81 (1.49 to 2.28) | 1.68 (1.22 to 2.29) | 5.45 (4.26 to 6.60) | 77 (62 to 94) |
| sep (reference) | 10 | 381 (302 to 463) million multiply-adds | 2.02 (1.81 to 2.21) s | | | 1611 (1430 to 1658) numbers | 104 (94 to 112) |
| sep_all (reference) | 10 | 1059 (934 to 1155) million multiply-adds | 2.27 (2.16 to 2.44) s | | | 6760 (6370 to 7150) numbers | 104 (98 to 110) |
- full: ratio below 1 in seconds on 0 of 10 runs, by formula on 0.
- faithful: ratio below 1 in seconds on 0 of 10 runs, by formula on 0.
- faithful_open: ratio below 1 in seconds on 0 of 10 runs, by formula on 0.
- faithful_random: ratio below 1 in seconds on 0 of 10 runs, by formula on 0.

=== k3 (10 seeds) ===

| Order | Every task learned (runs) | Learning compute by formula, million multiply-adds (median, range) | Seconds | Tasks already right when their turn came | Times an old task was found wrong | Tasks given up |
|---|---|---|---|---|---|---|
| chosen | 10 | 7420 (5942 to 10414) | 4.79 (4.06 to 5.59) | 0 (0 to 0) | 180 (127 to 319) | 0 (0 to 0) |
| menu_order | 10 | 8979 (7597 to 11585) | 4.28 (3.83 to 4.58) | 0 (0 to 0) | 218 (160 to 286) | 0 (0 to 0) |
| random_order | 10 | 10761 (8041 to 21325) | 5.11 (4.44 to 6.72) | 0 (0 to 1) | 364 (220 to 505) | 0 (0 to 0) |
| hard_to_easy | 10 | 15470 (12769 to 24936) | 6.54 (5.16 to 8.42) | 0 (0 to 0) | 643 (528 to 871) | 0 (0 to 0) |
- chosen / menu_order by formula: 0.83 (0.53 to 1.21); chosen cheaper on 9 of 10 runs. By seconds: 1.16 (0.91 to 1.26).
- chosen / random_order by formula: 0.64 (0.35 to 1.04); chosen cheaper on 9 of 10 runs. By seconds: 0.90 (0.63 to 1.22).
- chosen / hard_to_easy by formula: 0.48 (0.30 to 0.82); chosen cheaper on 10 of 10 runs. By seconds: 0.74 (0.55 to 0.93).

=== e1 (30 seeds) ===

| Schedule | Share of the 6 tasks right at the end (mean, over 30 sequences) | Sequences with all 6 right | Learning compute by formula, million multiply-adds (median, range) | Seconds (median) | Old tasks found wrong (median) | Tasks given up (mean) |
|---|---|---|---|---|---|---|
| slipped_only | 0.850 | 11 | 230.2 (1.4 to 865.8) | 3.02 | 131 | 0.80 |
| slipped_only_look_every_test | 0.844 | 11 | 212.1 (1.7 to 867.2) | 3.10 | 294 | 0.80 |
| practise_everything | 0.844 | 11 | 471.3 (3.6 to 1773.7) | 3.06 | 101 | 0.80 |
| never_go_back | 0.200 | 0 | 0.9 (0.4 to 1.6) | 0.28 | 26 | 0.00 |
- slipped-only / practise-everything compute (median of the per-sequence ratio): 0.53

=== c2 (20 seeds) ===

| Task | Smallest hidden size any run reached | Grown network learned (runs of 20) | One fixed neuron learned | Fixed 2 / 3 / 4 learned | Grown size before / after removal (median) | Ended at smallest after removal | Training steps spent on removal vs on growing (ratio of formula compute, median) |
|---|---|---|---|---|---|---|---|
| and | 1 | 20 | 20 | 20/20/20 | 1 / 1 | 20 of 20 | 0.00 |
| or | 1 | 20 | 20 | 20/20/20 | 1 / 1 | 20 of 20 | 0.00 |
| same | 2 | 20 | 0 | 1/13/16 | 3 / 3 | 9 of 20 | 7.03 |
| different | 2 | 20 | 0 | 1/13/16 | 3 / 3 | 9 of 20 | 7.03 |
| same_ab | 2 | 20 | 0 | 3/14/18 | 3 / 3 | 9 of 20 | 8.17 |
| and_then_or | 1 | 20 | 20 | 20/20/20 | 1 / 1 | 20 of 20 | 0.00 |
| parity3 | 2 | 20 | 0 | 2/15/17 | 3 / 3 | 5 of 20 | 10.69 |

=== c2b (20 seeds) ===

| Task | Grown network learned (of 20) | Ended at 2 neurons with 300 retraining steps (rc05) | Ended at 2 neurons with 1000 retraining steps | Removal compute / growth compute, 1000 steps (median) |
|---|---|---|---|---|
| same | 20 | 9 | 9 | 22.6 |
| different | 20 | 9 | 9 | 22.6 |
| same_ab | 20 | 9 | 9 | 26.6 |
| parity3 | 20 | 5 | 5 | 35.6 |

=== m2 (20 seeds) ===

**add3** (43 questions trained on, 21 held back; the commonest training answer is right on 0.14 of the held-back questions)

| Network | Runs that fitted every training question (of 20) | Share of held-back questions right, fitted runs only (median, range) | Hidden neurons (median) |
|---|---|---|---|
| large20 | 20 | 0.21 (0.00 to 0.48) | 20 |
| large20_wd1e-3 | 20 | 0.24 (0.05 to 0.48) | 20 |
| grown | 20 | 0.33 (0.10 to 0.62) | 6 |
| grown_wd1e-3 | 20 | 0.43 (0.14 to 0.62) | 6 |
| grown_wd1e-2 | 20 | 0.26 (0.10 to 0.38) | 8 |

**addsub** (43 questions trained on, 21 held back; the commonest training answer is right on 0.12 of the held-back questions)

| Network | Runs that fitted every training question (of 20) | Share of held-back questions right, fitted runs only (median, range) | Hidden neurons (median) |
|---|---|---|---|
| large20 | 20 | 0.21 (0.10 to 0.48) | 20 |
| large20_wd1e-3 | 20 | 0.24 (0.14 to 0.67) | 20 |
| grown | 20 | 0.38 (0.14 to 0.67) | 5 |
| grown_wd1e-3 | 20 | 0.43 (0.10 to 0.67) | 6 |
| grown_wd1e-2 | 20 | 0.29 (0.05 to 0.57) | 8 |

**n_compare** (43 questions trained on, 21 held back; the commonest training answer is right on 0.38 of the held-back questions)

| Network | Runs that fitted every training question (of 20) | Share of held-back questions right, fitted runs only (median, range) | Hidden neurons (median) |
|---|---|---|---|
| large20 | 20 | 0.81 (0.71 to 1.00) | 20 |
| large20_wd1e-3 | 20 | 0.86 (0.67 to 1.00) | 20 |
| grown | 20 | 0.86 (0.67 to 0.95) | 2 |
| grown_wd1e-3 | 20 | 0.90 (0.67 to 0.95) | 2 |
| grown_wd1e-2 | 20 | 0.86 (0.76 to 0.95) | 2 |

**c_all_ops** (32 questions trained on, 16 held back; the commonest training answer is right on 0.19 of the held-back questions)

| Network | Runs that fitted every training question (of 20) | Share of held-back questions right, fitted runs only (median, range) | Hidden neurons (median) |
|---|---|---|---|
| large20 | 20 | 0.12 (0.00 to 0.25) | 20 |
| large20_wd1e-3 | 20 | 0.12 (0.06 to 0.19) | 20 |
| grown | 20 | 0.16 (0.00 to 0.31) | 5 |
| grown_wd1e-3 | 20 | 0.19 (0.00 to 0.44) | 5 |
| grown_wd1e-2 | 20 | 0.16 (0.06 to 0.31) | 6 |


=== tuned (10 seeds) ===

| Menu | One network of K1's design learned every task (runs of 10) | Tuned separate networks all learned | Learning compute ratio by formula, one network / tuned separate (median, range) | In measured seconds | Runs below 1 by formula / by seconds |
|---|---|---|---|---|---|
| brackets | 10 | 10 | 13.1 (10.5 to 16.1) | 9.38 (7.24 to 15.27) | 0 / 0 |
| ladder | 10 | 10 | 45.9 (30.5 to 56.1) | 8.06 (7.59 to 9.55) | 0 / 0 |

=== tuned1 (10 seeds) ===

| Menu | Old weights step | One network learned every task (runs of 10) | Fixed size picked (hidden neurons, median) | Learning compute ratio by formula, one network / tuned separate (median, range) | In measured seconds | Runs below 1 by formula / seconds |
|---|---|---|---|---|---|---|
| brackets | faithful | 10 | 64 | 14.91 (13.05 to 16.74) | 3.39 (1.96 to 5.01) | 0 / 0 |
| brackets | open | 10 | 56 | 9.17 (7.30 to 11.98) | 2.19 (1.20 to 2.89) | 0 / 0 |
| ladder | faithful | 10 | 64 | 46.71 (41.95 to 54.36) | 5.44 (4.70 to 6.84) | 0 / 0 |
| ladder | open | 10 | 56 | 66.21 (59.49 to 77.74) | 6.47 (5.65 to 7.93) | 0 / 0 |
