### B1..B4 (seeds 300-309)
| Arm | all right | B2 steps | B3 steps | B4 steps | compute (multiply-adds) | x separate | x S1 | memory x separate | combined (0.6 compute + 0.4 memory) |
|---|---|---|---|---|---|---|---|---|---|
| separate (fresh_w, every trick) | 10/10 | 325 | 475 | 400 | 8.52e+08 | 1.00 | 0.63 | 1.00 | 1.00 |
| separate tuned (S1) | 10/10 | - | - | - | 1.38e+09 | 1.60 | 1.00 | 1.95 | 1.74 |
| open weights with lessons | 10/10 | 90 | 80 | 105 | 1.88e+09 | 1.99 | 1.23 | 1.29 | 1.71 |
| frozen, read old neurons (+ warm head) | 10/10 | 348 | 235 | 372 | 2.26e+09 | 2.58 | 1.59 | 2.43 | 2.52 |
| copy all old neurons | 10/10 | 460 | 160 | 448 | 8.99e+09 | 10.03 | 6.26 | 7.35 | 8.96 |
| copy all hidden (same as last network here) | 10/10 | 435 | 185 | 398 | 5.82e+09 | 6.98 | 4.18 | 5.22 | 6.28 |
| copy all, merge back (eps 0.5) | 10/10 | 460 | 160 | 435 | 7.92e+09 | 9.27 | 5.74 | 4.10 | 7.20 |
| copy related neurons, read related network | 10/10 | 460 | 210 | 422 | 2.95e+09 | 3.51 | 2.05 | 2.99 | 3.30 |
| same, fresh neurons read own inputs only | 10/10 | 435 | 322 | 498 | 2.54e+09 | 3.04 | 1.73 | 1.95 | 2.60 |
| copy last layer only | 10/10 | 460 | 235 | 435 | 4.98e+09 | 5.14 | 3.57 | 4.31 | 4.80 |
| copy last network | 10/10 | 435 | 185 | 398 | 5.80e+09 | 6.95 | 4.16 | 5.22 | 6.26 |
| copy related neurons, read only them | 10/10 | 448 | 410 | 460 | 1.82e+09 | 2.16 | 1.24 | 1.62 | 1.94 |

### Ladder, 16 tasks (seeds 300-309; copy all hidden and copy last network on 300-302 only)
| Arm | all right | B2 steps | B3 steps | B4 steps | compute (multiply-adds) | x separate | x S1 | memory x separate | combined (0.6 compute + 0.4 memory) |
|---|---|---|---|---|---|---|---|---|---|
| separate (fresh_w) | 10/10 | 288 | 438 | 300 | 7.61e+08 | 1.00 | - | 1.00 | 1.00 |
| frozen, read all old neurons | 0/10 | - | - | - | 2.17e+10 | 28.85 | - | 12.86 | 22.45 |
| read related network frozen | 0/10 | 4010 | 4010 | - | 7.99e+10 | 107 | - | 12.95 | 69.20 |
| copy related neurons, read related network | 10/10 | 485 | 585 | 698 | 4.02e+10 | 54.28 | - | 21.69 | 41.25 |
| same, fresh neurons read own inputs only | 10/10 | 460 | 372 | 585 | 1.19e+10 | 15.25 | - | 7.72 | 12.24 |
| copy related neurons, read only them | 10/10 | 435 | 422 | 460 | 2.84e+09 | 3.89 | - | 2.00 | 3.13 |
| same, fresh neurons at step size 0.1 | 10/10 | 248 | 522 | 198 | 2.21e+09 | 2.84 | - | 1.85 | 2.45 |
| copy all hidden | 0/3 | - | - | - | 6.13e+10 | 78.11 | - | 48.59 | 66.31 |
| copy last network | 0/3 | - | - | - | 5.99e+10 | 76.34 | - | 48.59 | 65.24 |

### Unrelated operations, 4 tasks (seeds 300-304)
| Arm | all right | compute | x separate | memory x separate | combined | later-task steps / separate's |
|---|---|---|---|---|---|---|
| separate (fresh_w) | 5/5 | 2.31e+07 | 1.00 | 1.00 | 1.00 | - |
| read related network frozen | 5/5 | 1.03e+08 | 4.28 | 3.41 | 3.93 | 1.13 |
| copy related, read related network | 5/5 | 2.31e+08 | 9.85 | 4.18 | 7.59 | 1.80 |
| same, fresh read own only | 5/5 | 1.50e+08 | 6.50 | 2.89 | 5.05 | 1.80 |
| copy related, read only them | 5/5 | 1.46e+08 | 6.36 | 1.86 | 4.56 | 3.20 |
| same, fresh at step size 0.1 | 5/5 | 6.17e+07 | 2.74 | 1.86 | 2.39 | 1.13 |
| copy last layer | 5/5 | 2.25e+08 | 9.98 | 5.70 | 8.27 | 1.80 |
| copy all hidden | 5/5 | 2.15e+08 | 9.53 | 7.50 | 8.72 | 1.47 |

### Unrelated operations, 8 tasks (seeds 300-304)
| Arm | all right | compute | x separate | memory x separate | combined | later-task steps / separate's |
|---|---|---|---|---|---|---|
| separate (fresh_w) | 5/5 | 4.78e+07 | 1.00 | 1.00 | 1.00 | - |
| read related network frozen | 5/5 | 3.60e+08 | 7.22 | 6.73 | 7.02 | 1.13 |
| copy related, read related network | 5/5 | 9.88e+08 | 20.48 | 8.61 | 15.73 | 1.20 |
| same, fresh read own only | 5/5 | 6.82e+08 | 14.26 | 5.70 | 10.84 | 1.20 |
| copy related, read only them | 5/5 | 4.80e+08 | 10.57 | 2.02 | 7.15 | 3.13 |
| same, fresh at step size 0.1 | 5/5 | 2.93e+08 | 5.94 | 2.02 | 4.38 | 1.13 |
| copy last layer | 5/5 | 3.60e+09 | 87.09 | 51.62 | 72.90 | 1.13 |
| copy all hidden | 3/3 | 1.56e+10 | 362 | 100 | 257 | 0.80 |

### Unrelated operations, 16 tasks (seeds 300-304)
| Arm | all right | compute | x separate | memory x separate | combined | later-task steps / separate's |
|---|---|---|---|---|---|---|
| separate (fresh_w) | 5/5 | 7.00e+07 | 1.00 | 1.00 | 1.00 | - |
| read related network frozen | 5/5 | 1.76e+09 | 23.81 | 11.62 | 18.93 | 1.40 |
| copy related, read related network | 5/5 | 7.00e+09 | 99.59 | 13.89 | 65.31 | 1.70 |
| same, fresh read own only | 5/5 | 3.98e+09 | 56.98 | 8.49 | 37.59 | 1.70 |
| copy related, read only them | 5/5 | 1.65e+09 | 23.08 | 1.89 | 14.61 | 3.13 |
| same, fresh at step size 0.1 | 5/5 | 1.33e+09 | 18.80 | 1.87 | 12.03 | 1.40 |
