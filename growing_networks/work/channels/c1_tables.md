
### c1: median over seeds (n seeds in brackets); 'never' = share of runs that did not reach all tasks right at once

| Arm | runs | runs with all 37 tasks right at once | rounds until all right (median of those that did) | share of questions answered on an acceptable channel, taught | same with the instruction words set to zero | held-back accuracy (mean over tasks) | three-in-a-row held-back accuracy | untaught tasks: acceptable channel, with words | without words | untaught tasks: answered right |
|---|---|---|---|---|---|---|---|---|---|---|
| right | 10 | 9 | 1140 | 1.00 | 0.35 | 0.83 | 0.84 | 0.75 | 0.44 | 0.28 |
| form | 10 | 10 | 1729 | 1.00 | 0.34 | 0.81 | 0.83 | 0.75 | 0.40 | 0.29 |
| full | 10 | 9 | 2427 | 1.00 | 0.35 | 0.85 | 0.83 | 0.75 | 0.32 | 0.29 |
| fixed | 10 | 10 | 1978 | 1.00 | 0.35 | 0.83 | 0.83 | 0.75 | 0.44 | 0.28 |
| onech | 10 | 0 | - | - | - | 0.65 | 0.24 | - | - | 0.27 |

### c1: rounds until each task was first right on every taught question (median over runs; 'x never' = runs in which it never was, by the cap)

| Task | kind | right | form | full | fixed | onech |
|---|---|---|---|---|---|---|
| and | yes-or-no | 105 | 116 | 140 | 122 | 21 |
| or | yes-or-no | 103 | 120 | 142 | 124 | 45 |
| different | yes-or-no | 142 | 164 | 172 | 178 | 236 |
| and_then_or | yes-or-no | 114 | 107 | 146 | 118 | 250 |
| parity3 | yes-or-no | 234 | 276 | 346 | 279 | 782 |
| n_equal | yes-or-no | 144 | 142 | 159 | 145 | 764 |
| n_less | yes-or-no | 37 | 50 | 54 | 52 | 228 |
| n_plus_one_check | yes-or-no | 126 | 140 | 159 | 140 | 608 |
| majority3 | yes-or-no | 101 | 126 | 158 | 132 | 13 |
| majority5 | yes-or-no | 122 | 142 | 160 | 146 | 19 |
| exactly_two3 | yes-or-no | 244 | 253 | 266 | 258 | 404 |
| within_one | yes-or-no | 88 | 97 | 119 | 100 | 280 |
| largest_is_first | yes-or-no | 187 | 221 | 266 | 218 | 362 |
| between | yes-or-no | 150 | 172 | 232 | 185 | 790 |
| diff_at_least_2 | yes-or-no | 98 | 108 | 116 | 108 | 99 |
| n_add | number | 63 | 64 | 78 | 70 | 126 |
| n_max | number | 158 | 198 | 230 | 214 | 318 |
| n_mul | number | 206 | 194 | 249 | 207 | 323 |
| count4 | number | 117 | 108 | 114 | 100 | 192 |
| count5 | number | 139 | 128 | 129 | 120 | 270 |
| add3 | number | 227 | 242 | 268 | 232 | 328 |
| abs_diff | number | 142 | 194 | 280 | 239 | 474 |
| max3 | number | 197 | 222 | 301 | 236 | 410 |
| rank_of_first | number | 286 | 452 | 472 | 454 | 1024 |
| plus_two | number | 28 | 32 | 27 | 31 | 87 |
| minus_one | number | 36 | 34 | 42 | 40 | 91 |
| rem3 | number | 1056 (1 never) | 1654 | 2313 (1 never) | 1845 | 2664 (7 never) |
| stones_move3 | number | 1120 | 1583 | 2313 | 1738 | never (10) |
| mul_add | number | 260 | 266 | 316 | 284 | 435 |
| n_sub | number | 71 | 81 | 110 | 83 | 150 |
| n_compare | number | 132 | 185 | 210 | 205 | 432 |
| sub3 | number | 183 | 206 | 184 | 199 | 238 |
| c_plus_minus | number | 332 | 343 | 452 | 332 | 654 |
| push_speed | number | 108 | 100 | 160 | 104 | 124 |
| go_to_target | action | 27 | 28 | 34 | 28 | 126 |
| stay_inside | action | 20 | 19 | 26 | 26 | 80 |
| ttt | action | 95 | 100 | 124 | 110 | 389 |

### c1 arm right: channel used per task at the end (share of the task's taught questions, over all 10 runs pooled)

| Task | kind | number | yes-or-no | action | (fingers) |
|---|---|---|---|---|---|
| and | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| or | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| different | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| and_then_or | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| parity3 | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| n_equal | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| n_less | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| n_plus_one_check | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| majority3 | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| majority5 | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| exactly_two3 | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| within_one | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| largest_is_first | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| between | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| diff_at_least_2 | yes-or-no | 0.00 | 1.00 | 0.00 | 0.00 |
| n_add | number | 1.00 | 0.00 | 0.00 | 0.00 |
| n_max | number | 1.00 | 0.00 | 0.00 | 0.00 |
| n_mul | number | 1.00 | 0.00 | 0.00 | 0.00 |
| count4 | number | 1.00 | 0.00 | 0.00 | 0.00 |
| count5 | number | 1.00 | 0.00 | 0.00 | 0.00 |
| add3 | number | 1.00 | 0.00 | 0.00 | 0.00 |
| abs_diff | number | 1.00 | 0.00 | 0.00 | 0.00 |
| max3 | number | 1.00 | 0.00 | 0.00 | 0.00 |
| rank_of_first | number | 1.00 | 0.00 | 0.00 | 0.00 |
| plus_two | number | 1.00 | 0.00 | 0.00 | 0.00 |
| minus_one | number | 1.00 | 0.00 | 0.00 | 0.00 |
| rem3 | number | 1.00 | 0.00 | 0.00 | 0.00 |
| stones_move3 | number | 1.00 | 0.00 | 0.00 | 0.00 |
| mul_add | number | 1.00 | 0.00 | 0.00 | 0.00 |
| n_sub | number | 1.00 | 0.00 | 0.00 | 0.00 |
| n_compare | number | 1.00 | 0.00 | 0.00 | 0.00 |
| sub3 | number | 1.00 | 0.00 | 0.00 | 0.00 |
| c_plus_minus | number | 1.00 | 0.00 | 0.00 | 0.00 |
| push_speed | number | 1.00 | 0.00 | 0.00 | 0.00 |
| go_to_target | action | 0.00 | 0.00 | 1.00 | 0.00 |
| stay_inside | action | 0.00 | 0.00 | 1.00 | 0.00 |
| ttt | action | 0.00 | 0.00 | 1.00 | 0.00 |

### c1 arm right: tasks never taught (pooled over 10 runs): share of questions answered on an acceptable channel, with the words and with the words zeroed; share right

| Untaught task | kind | acceptable channel, with words | without words | answered right | number / yes-or-no / action chosen, with words |
|---|---|---|---|---|---|
| n_add_check | yes-or-no | 0.01 | 0.71 | 0.00 | 0.91 / 0.01 / 0.09 |
| add4 | number | 1.00 | 0.41 | 0.43 | 1.00 / 0.00 / 0.00 |
| max4 | number | 1.00 | 0.41 | 0.35 | 1.00 / 0.00 / 0.00 |
| count3 | number | 1.00 | 0.09 | 0.26 | 1.00 / 0.00 / 0.00 |
| sub_check | yes-or-no | 0.00 | 0.65 | 0.00 | 1.00 / 0.00 / 0.00 |
| equal3 | yes-or-no | 1.00 | 0.74 | 0.81 | 0.00 / 1.00 / 0.00 |
| or3 | yes-or-no | 0.24 | 0.90 | 0.17 | 0.66 / 0.24 / 0.10 |
| stones_win2 | yes-or-no | 0.00 | 0.57 | 0.00 | 0.82 / 0.00 / 0.18 |
| mul3 | number | 1.00 | 0.17 | 0.22 | 1.00 / 0.00 / 0.00 |
| minus_two | number | 1.00 | 0.32 | 0.00 | 1.00 / 0.00 / 0.00 |
| same | yes-or-no | 0.93 | 0.88 | 0.45 | 0.05 / 0.93 / 0.03 |
| plus_three | number | 1.00 | 0.22 | 0.08 | 1.00 / 0.00 / 0.00 |
| go_away | action | 1.00 | 0.07 | 0.00 | 0.00 / 0.00 / 1.00 |

### c1 arm full: tasks never taught (pooled over 10 runs): share of questions answered on an acceptable channel, with the words and with the words zeroed; share right

| Untaught task | kind | acceptable channel, with words | without words | answered right | number / yes-or-no / action chosen, with words |
|---|---|---|---|---|---|
| n_add_check | yes-or-no | 0.00 | 0.88 | 0.00 | 0.94 / 0.00 / 0.05 |
| add4 | number | 1.00 | 0.09 | 0.45 | 1.00 / 0.00 / 0.00 |
| max4 | number | 1.00 | 0.09 | 0.41 | 1.00 / 0.00 / 0.00 |
| count3 | number | 1.00 | 0.09 | 0.35 | 1.00 / 0.00 / 0.00 |
| sub_check | yes-or-no | 0.00 | 0.82 | 0.00 | 1.00 / 0.00 / 0.00 |
| equal3 | yes-or-no | 1.00 | 0.92 | 0.81 | 0.00 / 1.00 / 0.00 |
| or3 | yes-or-no | 0.20 | 0.91 | 0.03 | 0.78 / 0.20 / 0.03 |
| stones_win2 | yes-or-no | 0.00 | 0.73 | 0.00 | 0.97 / 0.00 / 0.03 |
| mul3 | number | 1.00 | 0.04 | 0.21 | 1.00 / 0.00 / 0.00 |
| minus_two | number | 1.00 | 0.27 | 0.00 | 1.00 / 0.00 / 0.00 |
| same | yes-or-no | 0.95 | 0.88 | 0.57 | 0.05 / 0.95 / 0.00 |
| plus_three | number | 1.00 | 0.24 | 0.02 | 1.00 / 0.00 / 0.00 |
| go_away | action | 1.00 | 0.07 | 0.00 | 0.00 / 0.00 / 1.00 |
