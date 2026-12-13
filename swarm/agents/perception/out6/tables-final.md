## exp-090: board reader, broad training (whole boards right, 1,000 pictures); round five for comparison
| Test view | Round five (narrow training, 3 runs) | Broad training, 300 pictures | Broad training, 1,000 pictures |
|---|---|---|---|
| trained view (round-five view) | 99.0% (n=3) | 97.4% (n=2) | 96.7% (n=2) |
| broad training view | - | 67.9% (n=2) | 68.1% (n=2) |
| board anywhere (trained sizes, lighting) | 96.5% (n=3) | 96.3% (n=2) | 96.2% (n=2) |
| size 5.0 | 42.4% (n=3) | 41.3% (n=2) | 36.2% (n=2) |
| size 5.5 | 62.6% (n=3) | 67.6% (n=2) | 70.0% (n=2) |
| size 6.5 (between trained) | 91.0% (n=3) | 95.4% (n=2) | 95.4% (n=2) |
| size 8.5 | 99.2% (n=3) | 95.5% (n=2) | 95.1% (n=2) |
| size 9.0 | 98.3% (n=3) | 77.7% (n=2) | 84.0% (n=2) |
| size 9.5 | 79.2% (n=3) | 28.6% (n=2) | 24.3% (n=2) |
| noise 0.2 | 46.8% (n=3) | 71.7% (n=2) | 73.7% (n=2) |
| noise 0.3 | 13.5% (n=3) | 41.8% (n=2) | 47.0% (n=2) |
| noise 0.4 | 2.4% (n=3) | 21.0% (n=2) | 24.3% (n=2) |
| brightness -0.3 | 63.7% (n=3) | 90.6% (n=2) | 89.9% (n=2) |
| brightness +0.3 | 45.2% (n=3) | 80.8% (n=2) | 83.2% (n=2) |
| contrast 0.5 | 92.7% (n=3) | 94.7% (n=2) | 95.0% (n=2) |
| contrast 0.3 | 69.7% (n=3) | 83.8% (n=2) | 86.4% (n=2) |
| contrast 1.5 | 78.5% (n=3) | 90.1% (n=2) | 89.1% (n=2) |
| all hard at once (size 5.5-9.5, noise 0.2, contrast 0.5, brightness +-0.3) | 5.3% (n=3) | 25.9% (n=2) | 34.7% (n=2) |

## exp-091: counting (exact count right)
| Trained on | Tested on | exact | within 1 | commonest-answer baseline | nearest-trained-count baseline | runs |
|---|---|---|---|---|---|---|
| lines n=100 | lines | 44.2% (n=4) | 88.9% (n=4) | 14.8% (n=4) | 100.0% (n=4) | 4 |
| lines n=300 | lines | 62.8% (n=4) | 97.0% (n=4) | 14.3% (n=4) | 100.0% (n=4) | 4 |
| lines n=1000 | lines | 82.0% (n=4) | 99.4% (n=4) | 14.3% (n=4) | 100.0% (n=4) | 4 |
| lines n=3000 | lines | 92.0% (n=4) | 99.8% (n=4) | 14.8% (n=4) | 100.0% (n=4) | 4 |
| lines n=3000 | dots (never trained) | 66.5% (n=4) | 97.9% (n=4) | 14.5% (n=4) | 100.0% (n=4) | 4 |
| lines n=3000 | mixed (never trained) | 54.9% (n=4) | 96.0% (n=4) | 15.1% (n=4) | 100.0% (n=4) | 4 |
| lines n=10000 | lines | 93.9% (n=2) | 100.0% (n=2) | 13.7% (n=2) | 100.0% (n=2) | 2 |
| dots n=1000 | dots | 97.8% (n=2) | 99.9% (n=2) | 14.1% (n=2) | 100.0% (n=2) | 2 |
| dots n=3000 | dots | 99.2% (n=3) | 100.0% (n=3) | 14.0% (n=3) | 100.0% (n=3) | 3 |
| mixed n=1000 | mixed | 90.5% (n=2) | 99.6% (n=2) | 13.2% (n=2) | 100.0% (n=2) | 2 |
| mixed n=3000 | mixed | 95.1% (n=3) | 99.8% (n=3) | 14.6% (n=3) | 100.0% (n=3) | 3 |
| lines, count 6 held back | count 6 only | 2.6% (n=3) | 99.8% (n=3) | 0.0% (n=3) | 0.0% (n=3) | 3 |
| lines, count 6 held back | trained counts | 96.2% (n=3) | 99.5% (n=3) | 16.6% (n=3) | 100.0% (n=3) | 3 |
| lines, counts 6 and 7 held back | counts 6 and 7 only | 0.0% (n=3) | 51.1% (n=3) | 0.0% (n=3) | 0.0% (n=3) | 3 |
| lines, counts 6 and 7 held back | trained counts | 96.1% (n=3) | 99.9% (n=3) | 19.6% (n=3) | 100.0% (n=3) | 3 |
| lines and dots, squares held back | squares | 17.2% (n=3) | 57.4% (n=3) | 14.4% (n=3) | 100.0% (n=3) | 3 |
| lines and dots, squares held back | lines and dots | 93.6% (n=3) | 99.8% (n=3) | 15.0% (n=3) | 100.0% (n=3) | 3 |
| lines and dots, squares held back | mixed incl. squares | 48.7% (n=3) | 93.1% (n=3) | 14.8% (n=3) | 100.0% (n=3) | 3 |

## exp-092: join (accuracy on 2,000 unseen picture pairs)
{'seed': 9202, 'kind': 'reader', 'exact': 0.9273333333333333, 'train_s': 131.79163527488708}
{'seed': 9202, 'kind': 'number head on the 6 held-back pairs (clean codes)', 'equal': 0.8333333333333334, 'less': 1.0, 'add': 0.16666666666666666}
{'seed': 9202, 'kind': 'baselines on test pairs', 'always_no_equal': 0.6125, 'always_no_less': 0.689, 'commonest_sum': 0.1405}
{'seed': 9201, 'kind': 'reader', 'exact': 0.9386666666666666, 'train_s': 129.50828433036804}
{'seed': 9201, 'kind': 'number head on the 6 held-back pairs (clean codes)', 'equal': 0.8333333333333334, 'less': 0.8333333333333334, 'add': 0.0}
{'seed': 9201, 'kind': 'baselines on test pairs', 'always_no_equal': 0.578, 'always_no_less': 0.706, 'commonest_sum': 0.149}
| Labelled pairs | Arm | equal | less | add (exact sum) | less on held-back pairs | less on others | add on held-back | add on others | runs |
|---|---|---|---|---|---|---|---|---|---|
| 0 | joined | 88.6% (n=2) | 93.5% (n=2) | 81.3% (n=2) | 75.4% (n=2) | 96.3% (n=2) | 37.2% (n=2) | 87.9% (n=2) | 2 |
| 0 | reader + fresh head | 45.6% (n=2) | 65.8% (n=2) | 9.0% (n=2) | 63.2% (n=2) | 66.2% (n=2) | 19.8% (n=2) | 7.4% (n=2) | 2 |
| 10 | body from random, pair labels only | 52.1% (n=2) | 60.4% (n=2) | 11.8% (n=2) | 62.2% (n=2) | 60.1% (n=2) | 11.6% (n=2) | 11.8% (n=2) | 2 |
| 10 | joined | 84.0% (n=2) | 92.9% (n=2) | 62.5% (n=2) | 89.1% (n=2) | 93.5% (n=2) | 30.4% (n=2) | 67.3% (n=2) | 2 |
| 10 | reader + fresh head | 56.5% (n=2) | 70.1% (n=2) | 21.8% (n=2) | 71.9% (n=2) | 69.9% (n=2) | 15.4% (n=2) | 22.8% (n=2) | 2 |
| 100 | body from random, pair labels only | 59.0% (n=2) | 76.8% (n=2) | 29.1% (n=2) | 76.4% (n=2) | 76.8% (n=2) | 29.7% (n=2) | 29.1% (n=2) | 2 |
| 100 | joined | 91.5% (n=2) | 95.8% (n=2) | 79.7% (n=2) | 96.4% (n=2) | 95.8% (n=2) | 75.5% (n=2) | 80.3% (n=2) | 2 |
| 100 | reader + fresh head | 71.9% (n=2) | 89.5% (n=2) | 61.7% (n=2) | 89.6% (n=2) | 89.5% (n=2) | 63.1% (n=2) | 61.5% (n=2) | 2 |
| 1000 | body from random, pair labels only | 80.0% (n=2) | 90.4% (n=2) | 51.7% (n=2) | 94.8% (n=2) | 89.7% (n=2) | 50.2% (n=2) | 52.0% (n=2) | 2 |
| 1000 | joined | 94.9% (n=2) | 97.7% (n=2) | 87.0% (n=2) | 98.3% (n=2) | 97.6% (n=2) | 88.3% (n=2) | 86.8% (n=2) | 2 |
| 1000 | reader + fresh head | 85.2% (n=2) | 95.1% (n=2) | 83.5% (n=2) | 98.8% (n=2) | 94.6% (n=2) | 89.3% (n=2) | 82.6% (n=2) | 2 |

## exp-093: overlap of hidden neurons across channels

joint (shared H1, H2, output) (2 runs); accuracy per channel: {'number': '100.0% (n=2)', 'lines': '90.1% (n=2)', 'dots': '98.4% (n=2)', 'digit': '100.0% (n=2)'}
| Layer | share of neurons firing | retrieval of the number across channels (chance 14%) | retrieval for the number 3 | top-8 sets: overlap same number | different number | chance | firing sets: overlap same | different | next number | neurons in the top-8 of all four channels (chance 0.016) |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 0.65 | 0.39 | 0.54 | 0.28 | 0.10 | 0.07 | 0.70 | 0.64 | 0.69 | 0.50 |
| H2 | 0.66 | 0.49 | 0.67 | 0.37 | 0.11 | 0.07 | 0.80 | 0.68 | 0.79 | 1.86 |

separate networks (control) (2 runs); accuracy per channel: {'number': '100.0% (n=2)', 'lines': '90.1% (n=2)', 'dots': '98.8% (n=2)', 'digit': '100.0% (n=2)'}
| Layer | share of neurons firing | retrieval of the number across channels (chance 14%) | retrieval for the number 3 | top-8 sets: overlap same number | different number | chance | firing sets: overlap same | different | next number | neurons in the top-8 of all four channels (chance 0.016) |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 0.56 | 0.12 | 0.08 | 0.07 | 0.07 | 0.07 | 0.38 | 0.38 | 0.39 | 0.00 |
| H2 | 0.48 | 0.11 | 0.17 | 0.07 | 0.07 | 0.07 | 0.33 | 0.33 | 0.34 | 0.00 |

## exp-094 part A: pictures needed per rung (accuracy on 2,000 unseen pictures)
| Rung | chance (commonest answer) | 30 pictures | 100 pictures | 300 pictures | 1000 pictures |
|---|---|---|---|---|---|
| light or dark | 52% | 94.0% (n=2) | 97.0% (n=2) | 98.8% (n=2) | 99.2% (n=2) |
| high or low contrast | 51% | 65.0% (n=2) | 66.2% (n=2) | 72.2% (n=2) | 81.9% (n=2) |
| edge direction | 21% | 44.3% (n=2) | 81.2% (n=2) | 99.9% (n=2) | 100.0% (n=2) |
| shape | 34% | 67.2% (n=2) | 92.5% (n=2) | 97.8% (n=2) | 99.1% (n=2) |
| colour | 25% | 76.2% (n=2) | 97.4% (n=2) | 98.9% (n=2) | 99.8% (n=2) |
| shape and colour | 9% | 28.5% (n=2) | 79.3% (n=2) | 95.2% (n=2) | 98.5% (n=2) |

## exp-094 part B: counting after rungs (exact, 1,500 unseen pictures, 600 steps)
rungs taught 9401 real rungs steps [50, 300, 300, 300, 300, 300] final accuracy per rung [0.981, 0.718, 0.483, 0.964, 0.992, 0.984]
rungs taught 9401 shuffled rungs steps [50, 300, 300, 300, 300, 300] final accuracy per rung [0.483, 0.51, 0.194, 0.338, 0.225, 0.07]
| Counting pictures | scratch | after real rungs | after shuffled rungs |
|---|---|---|---|
| 100 | 42.5% (n=1) | 47.5% (n=1) | 45.5% (n=1) |
| 300 | 61.2% (n=1) | 61.1% (n=1) | 57.8% (n=1) |
| 1000 | 73.8% (n=1) | 74.3% (n=1) | 68.6% (n=1) |
