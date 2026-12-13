# perception, round seven handoff

**Answer to the question.** Yes to the first half: when the answer is one number (rounded) instead of seven yes/no outputs, counts never shown in training are given (count 6 held back: 75.7% exact against 2.2%; 4 runs). For the second half, not as built: a shape output and a colour output on one body name the colour of a never-shown shape-colour pair (99% right) but not its shape (9% right), because the shape output uses colour as a cue. When the shape output is given the colour-removed picture, never-shown pairs are named 87% right (4 pairs held back) and 88% (8 held back).

Every figure below is a share of unseen test pictures, mean of four runs (seeds 9601 to 9604, 9701 to 9704, 9801 to 9804, 9901 to 9904, 10001 to 10004, 10101 to 10104), cores 11 and 12 only. Code is private (a small convolutional body and plain networks, not the shared network 0.3). Tables: `swarm/agents/perception/out7/tables-final.md` (made by `summarise7.py`); raw rows in `out7/{a,b}NNN/*.jsonl`. Verdicts: `.worktrees/perception/experiments/record_round7_verdicts.py`. Code: `perception/objects.py`, `experiments/exp_096` to `exp_101`.

## Step 1: an answer code that carries order (exp-096, supported)
Pictures of 1 to 7 lines, 3,000 training pictures, the round-six counting reader, 2,000 steps. Only the answer part differs. "Exact" is the share of 1,500 fresh pictures of the held-back counts answered with exactly the right count. Always answering the commonest trained count scores 0% on a held-back count, and so does answering the nearest trained count.

| held back | seven yes/no outputs (round six code) | one number, straight-line head | one number, small-network head |
|---|---|---|---|
| count 6 | 2.2% exact (99.5% within one) | 75.7% (99.1%) | 81.1% (99.6%) |
| count 4 (inside the trained range) | 3.5% (99.8%) | 86.3% (99.8%) | 82.6% (99.8%) |
| counts 6 and 7 | 0.0% (49.1%) | 63.8% (97.6%) | 13.9% (90.9%) |
| count 7 alone, from the same runs | 0.0% | 57.9% | 1.7% |
| counts that were trained | 93 to 96% | 86 to 91% | 89 to 95% |

Reading: the order in the code is what gives a count never shown. The straight-line head also reaches past the largest trained count (answer 6.17 on average where the truth is 6.51), the small-network head does not. The price is 5 to 10 points on trained counts. The "small network between the other two" part of the prediction was wrong: it is best on count 6 and worst past the end.

## Step 2: shape and colour compose (exp-097, refuted; exp-101, supported)
Pictures 20 by 20, three colour planes, one object: 4 shapes by 4 colours = 16 pairs. 4 ("diagonal") or 8 ("half") pairs were never shown. "Both right" is the share where shape and colour are both right (chance 6%).

| arm (never-shown pairs) | diagonal: both / shape / colour | half: both / shape / colour |
|---|---|---|
| A two outputs, on the picture | 8.1 / 9.0 / 98.9 | 0.0 / 0.0 / 100 |
| B one output per pair | 0.0 | 0.0 |
| C shape first on grey objects, then colour, 30% mixed lessons | 19.2 | 26.6 |
| D colour first, then shape | 0.3 | 0.1 |
| exp-101 A (rerun) | 4.5 / 4.6 / 99.8 | 0.0 / 0.0 / 100 |
| exp-101 E: shape output sees the picture with colour removed | **87.3** / 88.6 / 98.6 | **88.1** / 89.0 / 99.0 |

On trained pairs A and B are 99.8 to 100% both right, E is 91%, C is 33% (shape taught on grey did not carry over to coloured pictures), D 78 to 86%. Reading: colour is easy and composes. Shape fails because in training each colour comes with only some shapes, so the shape output learns "this colour, so one of these shapes" and answers 0% for the held-back shape. Removing colour from what the shape output sees fixes it for 87%, at a cost of 8 points on trained pairs (the shape output has less to go on). Teaching shape first did not help.

## Step 3: two objects (exp-098, inconclusive)
Two objects of different shapes and colours; the question is a shape (four numbers), the answer is that object's colour. Chance 25%. Test B pictures contain only never-shown pairs.

| training pictures | concatenate question to pooled features | product neurons | softmax group over positions |
|---|---|---|---|
| 2,000, trained pairs | 68.0% | 78.5% | 97.8% |
| 6,000, trained pairs | 95.3% | 98.1% | 99.9% |
| 6,000, never-shown pairs | 0.0% | 0.0% | 2.0% |

Reading: binding colour to shape takes about three times fewer pictures with a softmax group (97.8% at 2,000) than by concatenation (95.3% at 6,000), as for the pointer task (K5); a product neuron helps less (78.5%). All three answer below chance on never-shown pairs: the answer follows the trained shape-colour association (the same cue as in step 2). I did not try the colour-blind fix here.

## Step 4: fewer pictures for counting (exp-099, inconclusive)
300 training pictures of lines, exact count on 1,500 fresh pictures.

| arm | exact | within one |
|---|---|---|
| scratch | 66.6% | 97.6% |
| flips and quarter-turns | 81.4% | 99.6% |
| shifts (objects kept inside) | 70.3% | 98.2% |
| flips and shifts | 81.6% | 99.6% |
| body first taught "is there a line in this 12 by 12 patch" (98% right on patches) | 68.9% | 98.2% |
| same, patch answers shuffled (control) | 61.8% | 96.7% |
| patch body, flips and shifts | 85.2% | 99.7% |

Reading: flipping and turning the pictures is the cheap win (+15 points; 300 pictures then count as well as about 1,000 plain ones, 82%). Shifts add little. The line-patch body is +2.3 over scratch (inside the run spread) but +7.1 over its shuffled control, so it is a small help at best; the shuffled control itself falls 4.8 below scratch. Stacked with flips and shifts it is best (85.2%), about +3.6 over flips and shifts alone.

## Step 5: the shared meaning again (exp-100, refuted)
Four-channel network (number, lines, dots, digit), same as exp-093. "H2 retrieval" is the share of numbers whose mean pattern (centred) in the second shared layer is nearest, by cosine, to the same number's pattern in another channel (chance 14%).

| arm | H2 retrieval | H1 retrieval | naming right: number / lines / dots / digit |
|---|---|---|---|
| seven yes/no outputs | 47.9% (40 to 54) | 39.9% | 100 / 90 / 99 / 100 |
| one number output | 36.3% (31 to 39) | 30.1% | 100 / 84 / 99 / 97 |

Reading: the shared share did not go up with the ordered code; it went down in all four runs. Neighbouring numbers are slightly more alike (cosine 0.49 against 0.46) and far ones less alike (-0.59 against -0.53), so order is drawn in, but exact-number matching across channels gets worse. So the ordered code buys unseen counts and costs shared meaning, in this network.

## How sure I am
Sure of step 1 (four runs, spread 71 to 82% on count 6, against 1 to 3%). Sure of the step 2 failure and the exp-101 repair on this picture family (spread 84 to 90%); this is a synthetic world with four colours and shapes, and "colour removed" is the average of the planes, so I do not know it holds for objects whose colour is part of their identity. Moderately sure of the two-object ordering of arms (spread small at 2,000 pictures); not sure why never-shown pairs fail there. Moderately sure of step 4 (four runs; flips are clear, the patch body is within noise). Fairly sure of step 5's sign (lower in every run) but it is one architecture. Not done: step-3 colour-blind fix, step 1 with shapes other than lines, noise and lighting.

## One command that would most quickly show me wrong (about 7 minutes, one core, unused seeds)
```
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 11 ../../.venv/bin/python experiments/exp_101_colour_blind_shape.py run --out $KIROCREW_SCRATCH/chk101 --seeds 10105 --steps 1200
```
It shows step 2 wrong if arm E on never-shown pairs is under 60% both right, or arm A is over 40%. For step 1: `experiments/exp_096_ordered_answer.py run --out DIR --seeds 9605` (about 18 minutes) shows it wrong if the straight-line head scores under 40% on count 6 held back.
