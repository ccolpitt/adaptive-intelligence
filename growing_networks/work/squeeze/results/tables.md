
## sq001

### sumdiff  (baselines, mean over seeds: commonest 0.03, nearest 0.01, swap_rule 0.38)
| neurons | method | fitted (of 10) | held-back, fitted runs (mean) | held-back, unfitted counted 0 | median work | median steps |
|---|---|---|---|---|---|---|
| 3 | add plain | 0 | - | 0.00 | - | - |
| 4 | add plain | 0 | - | 0.00 | - | - |
| 6 | add plain | 0 | - | 0.00 | - | - |
| 8 | add plain | 4 | 0.05 | 0.02 | 239 | 305 |
| 12 | add plain | 10 | 0.05 | 0.05 | 351 | 90 |
| 20 | add plain | 10 | 0.03 | 0.03 | 575 | 50 |
| 40 | add plain | 10 | 0.03 | 0.03 | 1135 | 40 |
| 3 | add wd | 2 | 0.36 | 0.07 | 99 | 5295 |
| 4 | add wd | 9 | 0.16 | 0.15 | 127 | 2660 |
| 6 | add wd | 10 | 0.08 | 0.08 | 183 | 620 |
| 8 | add wd | 10 | 0.04 | 0.04 | 239 | 225 |
| 12 | add wd | 10 | 0.05 | 0.05 | 351 | 90 |
| 20 | add wd | 10 | 0.04 | 0.04 | 575 | 60 |
| 40 | add wd | 10 | 0.04 | 0.04 | 1135 | 50 |

### compare  (baselines, mean over seeds: commonest 0.38, nearest 0.51, swap_rule 0.73)
| neurons | method | fitted (of 10) | held-back, fitted runs (mean) | held-back, unfitted counted 0 | median work | median steps |
|---|---|---|---|---|---|---|
| 1 | add plain | 9 | 0.86 | 0.78 | 19 | 120 |
| 2 | add plain | 10 | 0.82 | 0.82 | 35 | 65 |
| 4 | add plain | 10 | 0.80 | 0.80 | 67 | 50 |
| 8 | add plain | 10 | 0.80 | 0.80 | 131 | 40 |
| 20 | add plain | 10 | 0.79 | 0.79 | 323 | 30 |
| 40 | add plain | 10 | 0.72 | 0.72 | 643 | 20 |
| 1 | add wd | 10 | 0.90 | 0.90 | 19 | 140 |
| 2 | add wd | 10 | 0.83 | 0.83 | 35 | 60 |
| 4 | add wd | 10 | 0.85 | 0.85 | 67 | 40 |
| 8 | add wd | 10 | 0.84 | 0.84 | 131 | 40 |
| 20 | add wd | 10 | 0.82 | 0.82 | 323 | 30 |
| 40 | add wd | 10 | 0.75 | 0.75 | 643 | 30 |

### calc  (baselines, mean over seeds: commonest 0.24, nearest 0.12, swap_rule 0.60)
| neurons | method | fitted (of 10) | held-back, fitted runs (mean) | held-back, unfitted counted 0 | median work | median steps |
|---|---|---|---|---|---|---|
| 3 | add plain | 1 | 0.31 | 0.03 | 88 | 3430 |
| 4 | add plain | 4 | 0.20 | 0.08 | 113 | 1175 |
| 6 | add plain | 10 | 0.17 | 0.17 | 163 | 110 |
| 8 | add plain | 10 | 0.25 | 0.25 | 213 | 70 |
| 16 | add plain | 10 | 0.14 | 0.14 | 413 | 40 |
| 32 | add plain | 10 | 0.14 | 0.14 | 813 | 30 |
| 3 | add wd | 9 | 0.23 | 0.21 | 88 | 1450 |
| 4 | add wd | 10 | 0.28 | 0.28 | 113 | 325 |
| 6 | add wd | 10 | 0.20 | 0.20 | 163 | 130 |
| 8 | add wd | 10 | 0.24 | 0.24 | 213 | 70 |
| 16 | add wd | 10 | 0.15 | 0.15 | 413 | 40 |
| 32 | add wd | 10 | 0.13 | 0.13 | 813 | 30 |

### pointer  (baselines, mean over seeds: commonest 0.25, nearest 0.20)
| neurons | method | fitted (of 10) | held-back, fitted runs (mean) | held-back, unfitted counted 0 | median work | median steps |
|---|---|---|---|---|---|---|
| 4 | add plain | 10 | 0.00 | 0.00 | 83 | 105 |
| 6 | add plain | 10 | 0.01 | 0.01 | 123 | 60 |
| 8 | add plain | 10 | 0.00 | 0.00 | 163 | 50 |
| 16 | add plain | 10 | 0.00 | 0.00 | 323 | 40 |
| 32 | add plain | 10 | 0.00 | 0.00 | 643 | 30 |
| 4 | add wd | 10 | 0.00 | 0.00 | 83 | 120 |
| 6 | add wd | 10 | 0.00 | 0.00 | 123 | 75 |
| 8 | add wd | 10 | 0.00 | 0.00 | 163 | 60 |
| 16 | add wd | 10 | 0.00 | 0.00 | 323 | 50 |
| 32 | add wd | 10 | 0.00 | 0.00 | 643 | 40 |

## sq008

### sumdiff
| arm | fitted | held-back (fitted, mean) | held-back, unfitted 0 | median work | median stored |
|---|---|---|---|---|---|
| grow_wd0.0 | 5/10 | 0.08 | 0.04 | 267 | 307 |
| grow_wd0.003 | 10/10 | 0.32 | 0.32 | 113 | 153 |
| grow_wd0.01 | 10/10 | 0.46 | 0.46 | 99 | 139 |
| grow_wd0.03 | 10/10 | 0.43 | 0.43 | 99 | 139 |
| grow_wd0.1 | 8/10 | 0.33 | 0.26 | 99 | 139 |
| grow_wd0.01_patient | 5/10 | 0.58 | 0.29 | 99 | 139 |
| grow_wd0.01_prune | 10/10 | 0.44 | 0.44 | 80 | 120 |
| plain_L | 10/10 | 0.03 | 0.03 | 575 | 615 |
baselines: commonest 0.05, nearest 0.01, swap_rule 0.46

### compare
| arm | fitted | held-back (fitted, mean) | held-back, unfitted 0 | median work | median stored |
|---|---|---|---|---|---|
| grow_wd0.01 | 10/10 | 0.94 | 0.94 | 19 | 55 |
| plain_L | 10/10 | 0.75 | 0.75 | 323 | 359 |
baselines: commonest 0.38, nearest 0.50, swap_rule 0.75

### calc
| arm | fitted | held-back (fitted, mean) | held-back, unfitted 0 | median work | median stored |
|---|---|---|---|---|---|
| grow_wd0.01 | 7/10 | 0.15 | 0.11 | 63 | 63 |
| plain_L | 10/10 | 0.19 | 0.19 | 413 | 413 |
baselines: commonest 0.23, nearest 0.12, swap_rule 0.55
