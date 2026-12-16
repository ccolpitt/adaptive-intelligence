
### ch003: shared network (ch001 arm right) against 37 separate networks, one per task (medians over seeds [13400, 13401, 13402, 13403, 13404])

| Separate networks | learning compute ratio (shared / separate, by formula: showings x weights x 6) | memory ratio (weights, shared / separate total) | showings ratio (all questions shown, shared / separate total) | geometric mean over tasks of (rounds until the task is first right in the shared network / rounds in its own network) | separate tasks never learned (cap 3000 rounds) |
|---|---|---|---|---|---|
| width 128 | 8.74 | 0.045 | 5.32 | 1.81 | [2, 2, 2, 2, 2] |
| width 32 | 39.84 | 0.440 | 2.50 | 0.72 | [3, 3, 2, 2, 2] |
| width 16 | 56.35 | 1.152 | 1.43 | 0.47 | [3, 3, 4, 3, 3] |
