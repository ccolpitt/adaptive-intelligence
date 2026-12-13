
## exp-075 locator + reader (whole boards right)

| Condition | 30 pictures (runs) | 100 pictures (runs) | 300 pictures (runs) | 1000 pictures (runs) | corner err px (1000) |
|---|---|---|---|---|---|
| trained view | 93.6% (1) | 98.7% (3) | 99.2% (1) | 99.0% (3) | 0.21 |
| board anywhere (trained sizes, lighting) | 77.8% (1) | 93.5% (3) | 96.2% (1) | 96.5% (3) | 0.46 |
| size 5.0 | 9.4% (1) | 33.4% (3) | 41.6% (1) | 42.4% (3) | 1.65 |
| size 5.5 | 28.2% (1) | 53.8% (3) | 62.4% (1) | 62.6% (3) | 1.14 |
| size 6.5 (between trained) | 69.6% (1) | 85.1% (3) | 90.8% (1) | 91.0% (3) | 0.58 |
| size 8.5 | 68.8% (1) | 97.5% (3) | 99.0% (1) | 99.2% (3) | 0.47 |
| size 9.0 | 46.8% (1) | 92.0% (3) | 99.4% (1) | 98.3% (3) | 0.82 |
| size 9.5 | 28.4% (1) | 61.2% (3) | 87.8% (1) | 79.2% (3) | 1.40 |
| noise 0.2 | 24.8% (1) | 37.3% (3) | 47.0% (1) | 46.8% (3) | 0.95 |
| noise 0.3 | 8.0% (1) | 10.3% (3) | 13.4% (1) | 13.5% (3) | 1.88 |
| noise 0.4 | 2.4% (1) | 1.7% (3) | 2.4% (1) | 2.4% (3) | 2.99 |
| brightness -0.3 | 16.8% (1) | 67.4% (3) | 71.2% (1) | 63.7% (3) | 0.58 |
| brightness +0.3 | 14.0% (1) | 37.7% (3) | 41.0% (1) | 45.2% (3) | 0.46 |
| contrast 0.5 | 69.2% (1) | 87.2% (3) | 92.0% (1) | 92.7% (3) | 0.51 |
| contrast 0.3 | 48.2% (1) | 62.6% (3) | 67.4% (1) | 69.7% (3) | 0.80 |
| contrast 1.5 | 50.2% (1) | 78.9% (3) | 80.4% (1) | 78.5% (3) | 0.49 |
| all hard at once (size 5.5-9.5, noise 0.2, contrast 0.5, brightness +-0.3) | 3.4% (1) | 3.5% (3) | 3.0% (1) | 5.3% (3) | 2.35 |

Champion score behind the reader (seed 7501 only):
- 1000 pictures, trained view: 0.685
- 1000 pictures, board anywhere (trained sizes, lighting): 0.491
- 1000 pictures, size 5.0: 0.083
- 1000 pictures, size 9.0: 0.690
- 1000 pictures, noise 0.3: 0.018
- 1000 pictures, contrast 0.5: 0.408
- 300 pictures, trained view: 0.699
- 300 pictures, board anywhere (trained sizes, lighting): 0.509
- 300 pictures, size 5.0: 0.068
- 300 pictures, size 9.0: 0.664
- 300 pictures, noise 0.3: 0.015
- 300 pictures, contrast 0.5: 0.443

## exp-079 with a second look (whole boards right)

| Condition | 1000 pictures (runs) | corner err px (1000) |
|---|---|---|
| trained view | 98.8% (2) | 0.16 |
| board anywhere (trained sizes, lighting) | 95.3% (2) | 0.28 |
| size 5.0 | 96.3% (2) | 0.18 |
| size 5.5 | 95.6% (2) | 0.18 |
| size 6.5 (between trained) | 95.6% (2) | 0.22 |
| size 8.5 | 91.9% (2) | 0.45 |
| size 9.0 | 90.3% (2) | 0.53 |
| size 9.5 | 87.9% (2) | 0.67 |
| noise 0.2 | 49.8% (2) | 0.70 |
| noise 0.3 | 13.5% (2) | 2.54 |
| noise 0.4 | 1.7% (2) | 5.82 |
| brightness -0.3 | 53.6% (2) | 0.38 |
| brightness +0.3 | 47.1% (2) | 0.26 |
| contrast 0.5 | 93.4% (2) | 0.30 |
| contrast 0.3 | 70.8% (2) | 0.55 |
| contrast 1.5 | 67.6% (2) | 0.31 |
| all hard at once (size 5.5-9.5, noise 0.2, contrast 0.5, brightness +-0.3) | 1.3% (2) | 3.98 |

Champion score behind the reader (seed 7501 only):
- 1000 pictures, trained view: 0.693
- 1000 pictures, board anywhere (trained sizes, lighting): 0.574
- 1000 pictures, size 5.0: 0.628
- 1000 pictures, size 9.0: 0.438
- 1000 pictures, noise 0.3: 0.024
- 1000 pictures, contrast 0.5: 0.488

## exp-076 curriculum

pretrain 7601 {'edge': 50, 'direction': 50, 'disc': 50, 'tone': 50} {'edge': 1.0, 'direction': 1.0, 'disc': 0.993, 'tone': 1.0} 13s
pretrain 7602 {'edge': 50, 'direction': 50, 'disc': 50, 'tone': 100} {'edge': 0.999, 'direction': 1.0, 'disc': 1.0, 'tone': 1.0} 14s
pretrain 7603 {'edge': 50, 'direction': 50, 'disc': 50, 'tone': 50} {'edge': 1.0, 'direction': 1.0, 'disc': 1.0, 'tone': 0.997} 11s
pretrain 7604 {'edge': 50, 'direction': 50, 'disc': 50, 'tone': 50} {'edge': 0.999, 'direction': 1.0, 'disc': 1.0, 'tone': 1.0} 8s
pretrain 7605 {'edge': 50, 'direction': 50, 'disc': 50, 'tone': 50} {'edge': 1.0, 'direction': 1.0, 'disc': 1.0, 'tone': 1.0} 8s
pretrain 7606 {'edge': 50, 'direction': 50, 'disc': 50, 'tone': 50} {'edge': 1.0, 'direction': 1.0, 'disc': 1.0, 'tone': 1.0} 8s

| Pictures | Arm | whole boards right (mean, runs) | patch tasks at the end (edge, direction, disc, tone) |
|---|---|---|---|
| 3 | scratch | 16.9% (6) sd 6.7 | - |
| 3 | taught-frozen | 2.5% (6) sd 2.0 | - |
| 3 | taught-mixed | 12.8% (6) sd 8.9 | 1.000, 1.000, 1.000, 0.999 |
| 3 | taught-open-plain | 17.0% (6) sd 9.7 | 0.628, 0.258, 0.472, 0.527 |
| 10 | scratch | 52.1% (6) sd 6.0 | - |
| 10 | taught-frozen | 4.4% (6) sd 2.5 | - |
| 10 | taught-mixed | 35.2% (6) sd 18.3 | 1.000, 1.000, 1.000, 1.000 |
| 10 | taught-open-plain | 45.7% (6) sd 20.9 | 0.725, 0.326, 0.504, 0.531 |
| 30 | scratch | 86.3% (6) sd 4.9 | - |
| 30 | taught-frozen | 6.2% (6) sd 2.7 | - |
| 30 | taught-mixed | 70.6% (6) sd 15.4 | 1.000, 1.000, 1.000, 1.000 |
| 30 | taught-open-plain | 81.9% (6) sd 13.5 | 0.629, 0.291, 0.531, 0.628 |

## exp-077 movement (share of pairs with the right column)

| 3 pairs | diff | 91.2% (2) |
| 3 pairs | late | 88.0% (2) |
| 3 pairs | late-from-board | 82.7% (2) |
| 3 pairs | stack | 91.2% (2) |
| 10 pairs | diff | 100.0% (2) |
| 10 pairs | late | 97.2% (2) |
| 10 pairs | late-from-board | 97.5% (2) |
| 10 pairs | stack | 100.0% (2) |
| 30 pairs | diff | 100.0% (2) |
| 30 pairs | late | 99.3% (2) |
| 30 pairs | late-from-board | 100.0% (2) |
| 30 pairs | stack | 100.0% (2) |
| 100 pairs | diff | 100.0% (2) |
| 100 pairs | late | 100.0% (1) |
| 100 pairs | late-from-board | 100.0% (1) |
| 100 pairs | stack | 100.0% (2) |
| 1000 pairs | two-step (board reader on each frame) | 99.4% (2) |

## exp-078 digits

| 10 digit pictures | scratch | 20.7% (1) |
| 10 digit pictures | taught | 25.4% (1) |
| 30 digit pictures | scratch | 30.4% (1) |
| 30 digit pictures | taught | 30.4% (1) |
| 100 digit pictures | scratch | 59.2% (1) |
| 100 digit pictures | taught | 60.4% (1) |
| 300 digit pictures | scratch | 85.5% (1) |
| 300 digit pictures | taught | 86.8% (1) |
| 1000 digit pictures | scratch | 98.7% (1) |
| 1000 digit pictures | taught | 98.2% (1) |
| 3000 digit pictures | scratch | 99.9% (1) |
| 3000 digit pictures | taught | 99.7% (1) |

| labelled pairs | arm | equal | less than |
|---|---|---|---|
| 0 | joined (reader + head that knows less-than) | 98.7% | 98.7% (1) |
| 0 | reader + fresh head | 37.0% | 31.8% (1) |
| 10 | body from random, pair labels only | 62.9% | 63.3% (1) |
| 10 | body taught on patch tasks, pair labels only | 62.9% | 57.2% (1) |
| 10 | joined (reader + head that knows less-than) | 97.2% | 95.5% (1) |
| 10 | reader + fresh head | 55.8% | 64.2% (1) |
| 30 | body from random, pair labels only | 59.1% | 68.0% (1) |
| 30 | body taught on patch tasks, pair labels only | 55.5% | 65.5% (1) |
| 30 | joined (reader + head that knows less-than) | 97.0% | 97.0% (1) |
| 30 | reader + fresh head | 51.2% | 65.9% (1) |
| 100 | body from random, pair labels only | 60.6% | 70.0% (1) |
| 100 | body taught on patch tasks, pair labels only | 57.6% | 67.0% (1) |
| 100 | joined (reader + head that knows less-than) | 99.0% | 98.9% (1) |
| 100 | reader + fresh head | 55.1% | 72.0% (1) |
{'seed': 7801, 'kind': 'patch-tasks taught', 'steps': {'edge': 50, 'direction': 50, 'disc': 50, 'tone': 50}, 'acc': {'edge': 1.0, 'direction': 1.0, 'disc': 1.0, 'tone': 1.0}}
{'seed': 7801, 'kind': 'symbol head', 'acc_all_100_pairs': 1.0}
