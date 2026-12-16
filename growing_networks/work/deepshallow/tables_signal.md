**Discovery runs (ds01,ds03)** (1980 learned runs)

| signal (sign chosen so that a higher value should mean a better run) | rank correlation with held-back accuracy above commonest, all runs pooled | median over (rule, task) cells of the same, inside one rule and task | rank correlation with durability above commonest, all runs pooled | same, no-practice rules without lock/range (r01 to r17, r20, r23 to r26) |
|---|---|---|---|---|
| first-layer weight size | 0.48 | 0.09 (median absolute 0.27) | -0.20 | -0.36 |
| weight size per live neuron | -0.36 | -0.07 (median absolute 0.28) | -0.01 | 0.04 |
| number of live neurons | 0.44 | 0.10 (median absolute 0.30) | -0.09 | -0.20 |
| participation ratio | -0.48 | -0.18 (median absolute 0.26) | 0.31 | 0.47 |
| margin of right answer | 0.31 | -0.08 (median absolute 0.27) | 0.15 | 0.16 |
| training loss | 0.40 | -0.02 (median absolute 0.25) | 0.05 | 0.04 |
| exposures to learn | -0.56 | 0.02 (median absolute 0.25) | -0.10 | 0.00 |

**New starts (ds04)** (300 learned runs)

| signal (sign chosen so that a higher value should mean a better run) | rank correlation with held-back accuracy above commonest, all runs pooled | median over (rule, task) cells of the same, inside one rule and task | rank correlation with durability above commonest, all runs pooled | same, no-practice rules without lock/range (r01 to r17, r20, r23 to r26) |
|---|---|---|---|---|
| first-layer weight size | 0.51 | -0.04 (median absolute 0.34) | 0.00 | -0.35 |
| weight size per live neuron | -0.44 | -0.02 (median absolute 0.16) | -0.10 | 0.03 |
| number of live neurons | 0.47 | 0.14 (median absolute 0.31) | 0.02 | -0.21 |
| participation ratio | -0.51 | -0.12 (median absolute 0.25) | 0.00 | 0.43 |
| margin of right answer | 0.37 | 0.04 (median absolute 0.35) | 0.22 | 0.18 |
| training loss | 0.47 | 0.16 (median absolute 0.32) | 0.22 | 0.07 |
| exposures to learn | -0.68 | -0.06 (median absolute 0.34) | -0.37 | 0.04 |

**Threshold rule for 'rule learned' (held-back accuracy at least 0.25 above the commonest answer)**: the cut is chosen on the discovery runs (best accuracy), then scored on the new starts. Base rate: share of runs of that kind.

| signal | cut | accuracy on discovery runs | accuracy on new starts | always-guess-commonest accuracy on new starts |
|---|---|---|---|---|
| first-layer weight size | >= -6.66 | 0.76 | 0.76 | 0.65 |
| weight size per live neuron | < -0.346 | 0.73 | 0.81 | 0.65 |
| number of live neurons | >= -28 | 0.76 | 0.78 | 0.65 |
| participation ratio | < 2.96 | 0.72 | 0.74 | 0.65 |
| margin of right answer | >= 1.87 | 0.71 | 0.72 | 0.65 |
| training loss | >= -0.375 | 0.73 | 0.73 | 0.65 |
| exposures to learn | < -5.81 | 0.74 | 0.79 | 0.65 |
