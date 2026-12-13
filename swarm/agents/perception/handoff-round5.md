# Handoff: perception (round five)

Written 2026-12-13 about 01:40 UTC (started 23:18 UTC). Code and verdicts are committed in the working copy
`.worktrees/perception` (branch `swarm/perception`, commits `2b26a94` and the one after it; nothing pushed, no
weights committed). Result files (json lines and logs) are in `swarm/agents/perception/out/` in the main folder:
`exp075.jsonl`, `exp076.jsonl`, `exp077.jsonl`, `exp078.jsonl` (the 7803 lines are an unfinished third run; the
tables use `exp078_2runs.jsonl`), `exp079.jsonl`, and the tables in `tables_round5.md`.

## The answer to the question

**Question: can a reader be made that finds the board wherever it is, and does a seeing curriculum make later seeing
tasks cheaper to learn?**

**Yes to the first, no to the second.**

1. **A reader that first finds the board needs about 100 training pictures and is no longer broken by shifts.** Its
   first step (the *locator*) looks at the whole 76 by 88 pixel picture and outputs where the top-left corner of the
   board's cell grid is and how many pixels a cell is. The board is then cut out at a fixed size and read cell by
   cell. Whole boards (all 42 cells) right on 500 unseen positions, mean of 3 runs: **99.0% on the trained view with
   1,000 pictures, 98.7% with 100 pictures** (one run: 93.6% with 30). The half-cell shift that broke the round-four
   reader (48% at 3 pixels) is gone: the corner error is 0.2 pixel. The unchanged champion behind it scores **0.685 on
   the trained view** with 1,000 pictures and 0.699 with 300 (0.705 from symbols; one run each, so the third decimal is
   noise).
2. **A second look fixes small boards and not much else.** After the first estimate, a refiner cuts a wide crop and
   re-measures the corner and cell size, twice (exp-079). At the cell size 5 pixels (outside the trained 6 to 8), whole
   boards right go from 42% to 96%; the champion behind it scores 0.628 instead of 0.068. It makes cell size 9 worse
   (98% to 90%).
3. **The seeing curriculum, taught to the bar, does not make board reading cheaper** (exp-076, 6 runs). The four small
   patch tasks (edge, edge direction, disc, disc tone) were each learned to at least 99% on unseen patches. Reading a
   board from 10 pictures: 52.1% scratch, 35.2% taught with open weights and mixed lessons, 45.7% taught without mixed
   lessons, 4.4% taught and frozen. Mixed lessons do keep the old tasks: all four stay at 0.999 to 1.000 after board
   training, against 0.26 to 0.73 without them.
4. **Movement is easy once the two frames are shown together; it did not need the earlier rungs** (exp-077, 2 runs).
5. **Digits: yes, a reader that knows digits and a head that knows "less than" on symbols needs no pair labels**
   (exp-078, 2 runs).

## Where the new reader breaks

Whole boards right (all 42 cells), 500 unseen positions per condition. "One look" is exp-075 at 1,000 pictures (3 runs);
"second look" is exp-079 at 1,000 pictures (2 runs). Trained view: cell size 6 to 8 pixels, board centre within 10 pixels
(down) and 12 pixels (across) of the canvas centre, noise 0 to 0.1, brightness -0.15 to 0.15, contrast 0.6 to 1.2.
Every other row is outside what was trained, in the one factor named (the others as in the trained view, board anywhere
it fits in the canvas).

| Test view | One look | Second look |
|---|---|---|
| Trained view | 99.0% | 98.8% |
| Board anywhere in the canvas (wider range of places) | 96.5% | 95.3% |
| Cell 5.0 px | 42.4% | 96.3% |
| Cell 5.5 px | 62.6% | 95.6% |
| Cell 6.5 px (between trained sizes) | 91.0% | 95.6% |
| Cell 8.5 px | 99.2% | 91.9% |
| Cell 9.0 px | 98.3% | 90.3% |
| Cell 9.5 px | 79.2% | 87.9% |
| Noise 0.2 | 46.8% | 49.8% |
| Noise 0.3 | 13.5% | 13.5% |
| Noise 0.4 | 2.4% | 1.7% |
| Brightness -0.3 | 63.7% | 53.6% |
| Brightness +0.3 | 45.2% | 47.1% |
| Contrast 0.5 | 92.7% | 93.4% |
| Contrast 0.3 | 69.7% | 70.8% |
| Contrast 1.5 | 78.5% | 67.6% |
| Size 5.5 to 9.5, noise 0.2, contrast 0.5, brightness plus or minus 0.3, all at once | 5.3% | 1.3% |

Champion behind the reader (168 games against the solver ladder; one run each, so each carries about 0.03 of noise):
trained view 0.685 (one look), 0.693 (second look); board anywhere 0.491 and 0.574; size 5.0 0.083 and 0.628; size 9.0
0.690 and 0.438; noise 0.3 0.018 and 0.024; contrast 0.5 0.408 and 0.488. A whole-board accuracy of 95% gives a score of
0.49 to 0.57, not 0.70, because every move of a game is read afresh and a 5% chance of a wrong cell compounds over about
15 moves.

What this says. Position and cell size are now handled (sizes 5 to 9.5 with the second look; any place in the canvas).
**Noise and lighting are the weak side.** Noise 0.2 already halves the boards read (trained up to 0.1). Brightness
shifts of 0.3 are partly a drawing effect: the background is 0.8 grey, so +0.3 clips background and bright discs to the
same white. Large contrast (1.5) clips the same way. These were not trained on; a wider training spread is the obvious fix and I did not test it.

How many pictures. One look, whole boards right on the trained view, 3 runs at 100 and 1,000, 1 run at 30 and 300:
30 pictures 93.6%, 100 pictures 98.7%, 300 pictures 99.2%, 1,000 pictures 99.0%. With the board anywhere: 77.8%, 93.5%,
96.2%, 96.5%. The locator itself is cheap: corner error is 0.2 to 0.3 pixel from 100 pictures on, and it extrapolates
to places it never saw (0.5 pixel) because every layer is shift-equivariant. The pictures count here is the number of
distinct positions drawn once, each used for both the locator and the reader (the locator needs no cell labels, only
the board's corner and cell size). The reader sees each picture re-cut with a random 0.8 pixel jitter each step, so it
is shown many crops of one picture; that is augmentation, not new pictures.

## The seeing curriculum (exp-076)

Setup: 12 by 12 pixel patches. Task 1: is there a light-dark edge. Task 2: which of four ways it runs (vertical,
horizontal, two diagonals). Task 3: disc or empty hole in a 6 pixel cell (two columns at the left edge show an empty hole as a reference grey, so brightness can be judged against it). Task 4: is the disc the brighter (0.95) or the dimmer (0.65) kind. Taught in order, each
until all tasks so far are at least 99% right on 2,000 unseen patches (tested every 50 steps); a new task is taught
together with the two earlier tasks doing worst (tested every 10 steps on 400 patches); all weights open. Every task
reached the bar at the first test (50 steps) except the fourth in 1 of 6 runs (100 steps). The tasks are easy: they
carry little that the board task lacks. Then the same body (four 3 by 3 convolutions, 16 channels) reads a board
(6 pixels per cell, shift up to 2, noise up to 0.1) for a fixed 400 steps. Whole boards right on 1,000 unseen positions,
mean (sd) of 6 runs (5 at 30 pictures):

| Board pictures | Scratch | Taught, open, mixed lessons | Taught, open, no mixed lessons | Taught, frozen |
|---|---|---|---|---|
| 3 | 16.9% (6.7) | 12.8% (8.9) | 17.0% (9.7) | 2.5% (2.0) |
| 10 | 52.1% (6.0) | 35.2% (18.3) | 45.7% (20.9) | 4.4% (2.5) |
| 30 | 86.0% (5.4) | 67.9% (15.6) | 80.4% (14.4) | 6.2% (2.9) |

Patch tasks after board training (edge, direction, disc, tone): mixed lessons 1.000, 1.000, 1.000, 0.999 to 1.000; no
mixed lessons 0.58 to 0.73, 0.26 to 0.33, about 0.5, 0.51 to 0.66 (at chance: forgotten).

How sure: 6 runs per arm, the gaps at 10 and 30 pictures (17 and 18 points) are about one standard deviation of the
taught arms, so "no help" is solid and "hurts by a lot" is not. Two reasons the result may be specific to this setup: the
board training budget is a fixed 400 steps, which a mixed lesson uses partly for the old tasks; and the patch tasks are so
easy that they teach nothing about discs on a grid. Not tested: more steps; a curriculum whose tasks are harder (discs
and holes on a grid, whole rows). Note the per-picture standardisation I use in the reader removes brightness, which is why
the fourth task needed the reference hole: without it the task was not solvable (72%).

## Movement (exp-077, 2 runs of 3 planned)

Two frames of a board one move apart (same camera shift, independent noise up to 0.1), the mover's pieces bright in both.
Task: which column was just played (chance 14%). Share right on 1,000 unseen pairs, mean of 2 runs:

| Training pairs | Frames as two channels | Frame difference as one channel | One-frame body on each frame, features subtracted | Same, body first taught to read boards |
|---|---|---|---|---|
| 3 | 91.2% | 91.2% | 88.0% | 82.7% |
| 10 | 100% | 100% | 97.2% | 97.5% |
| 30 | 100% | 100% | 99.3% | 100% |
| 100 | 100% | 100% | 100% (1 run) | 100% (1 run) |

Two-step (the board reader reads each frame, name the column where the boards differ): 99.4%. How the frames were shown:
all three ways above; the output is evidence "a new piece is here" per cell (average over each cell's area), turned into a
distribution over the 42 cells, with the column's probability the sum over its cells. The task is easy by construction:
only one cell changes, so any way of showing the two frames together gets there with a handful of pairs. Not
needed: starting from the board reader did not make it cheaper (hypothesis refuted). Not tested: the order of frames
(this task is symmetric enough that a network could ignore order if the new piece is brighter), three frames, or
several pieces changing (idea i158). The 300-pair part of the prediction was not run (all arms were already 100%
by 100).

## Digits (exp-078, 2 runs of 3 planned; a third was cut for time)

Digits 0 to 9 drawn by code (`perception/seeing.py`): 5 by 7 dot-matrix, seven-segment, and slanted dot-matrix, 10 to 16
pixels tall, anywhere in a 20 by 20 patch, ink dark on light or light on dark, noise up to 0.05. No outside data. The same
convolutional body as the board reader names the digit.

Digit accuracy on 2,000 unseen pictures (mean of 2 runs): 10 pictures 18.6% (scratch) and 23.7% (body taught on the
four patch tasks); 30: 30.9% and 33.8%; 100: 58.4% and 63.7%; 300: 86.2% and 84.6%; 1,000: 98.5% and 97.7%; 3,000: 99.9%
and 99.2%. So the taught body is 3 to 5 points ahead up to 100 pictures and not after; I would not claim it.

Numbers from pictured digits: two 20 by 20 patches side by side, tasks "are they equal" and "is the first less than the
second". The test set has 30% equal pairs, so always answering "no" scores 70% on equal and 68.5% on less-than. Accuracy on
2,000 unseen pairs, mean of 2 runs, equal / less-than:

| Labelled picture pairs | Joined: digit reader + head already trained on symbols | Same reader, fresh head | Body from random, pair labels only |
|---|---|---|---|
| 0 | 98.4% / 98.4% | 48.8% / 31.1% | not defined |
| 10 | 97.2% / 95.8% | 50.4% / 64.8% | 60.2% / 66.0% |
| 100 | 98.4% / 98.2% | 54.6% / 69.6% | 60.0% / 69.6% |
| 1,000 | 99.4% / 99.2% | 66.6% / 77.3% | 59.1% / 79.7% |

So **a network that reads digits and already knows "equal" and "less than" on symbols answers pictured pairs at 98% with no
pair labels**, and 99% with 1,000, where the same reader learning the relations from pair labels, or a body learning from
pairs alone, is still at or near the answer-"no" level after 1,000 pairs. The symbol head was trained on all 100 digit pairs
as soft distributions, so "already knows" means exactly that; I did not hold pairs back on the symbol side. The digit
reader is the one trained on 1,000 digit pictures (98.5%).

## Experiments and verdicts (in `store/registry/experiments.jsonl`, written by `experiments/record_round5_verdicts.py`)

| Id | Question | Verdict |
|---|---|---|
| exp-075 | Locator + crop + reader | supported (all four prediction parts; the champion score part from one run) |
| exp-076 | Curriculum to the 99% bar, mixed lessons | refuted |
| exp-077 | Movement, four ways to show two frames | refuted (late-from-board is no better than late) |
| exp-078 | Digits, and numbers from digits | supported (part A weak: held only up to 100 digit pictures) |
| exp-079 | A second look | inconclusive (beat the one-look reader by 0.05 on 2 of the 6 listed conditions; prediction needed 3) |

## How to reproduce, and the one command to re-run

From `.worktrees/perception`, `PYTHONPATH=$PWD`, one thread each for OMP, MKL and OPENBLAS, `taskset -c 8`, the project's
`.venv/bin/python`:

- **The command that would most quickly show me wrong** (about 4 minutes): `python experiments/exp_075_find_the_board.py run --out DIR --sizes 300 --seeds 1`.
  Expect about 99% on "trained view" and about 96% on "board anywhere"; if the first is below 95% my headline is wrong.
- Tables for everything: `python -m perception.summarise5 swarm/agents/perception/out` (in the main folder).
- exp-079 (about 12 minutes per run): `python experiments/exp_079_refine_the_board.py run --out DIR --sizes 1000 --seeds 2`.
- exp-076 (about 30 minutes): `python experiments/exp_076_seeing_curriculum.py run --out DIR --seeds 6`.
- exp-077: `python experiments/exp_077_movement.py run --out DIR --seeds 2`. exp-078: `python experiments/exp_078_digits.py run --out DIR --seeds 2`.
- Each experiment needs `register` first (it writes the registry; it is already registered in the working copy).

Files: `perception/canvas.py` (canvas renderer with real-valued corner and cell size, locator, crop, reader, refiner),
`perception/seeing.py` (patch tasks, movement pictures and net, digits), `perception/summarise5.py`,
`experiments/exp_075` to `exp_079`.

## What I assumed, and how sure I am

- 075: 3 runs at 100 and 1,000 pictures, 1 run at 30 and 300. Champion scores: one run each. The 99.0% and 96.5% are
  the numbers I am surest about; the size-5 and noise rows rest on 3 runs but the second-look table on 2.
- The picture is drawn from the mover's point of view (my pieces brighter than theirs), as in round four. A camera
  would not know whose move it is.
- The "anywhere" test places the board anywhere in the canvas; training placed its centre within 10 to 12 pixels of the
  canvas centre. It is about 2 to 3 pixels larger in corner error and costs 3 points of boards right.
- The background is a uniform 0.8 grey. A cluttered background was not tried.
- Brightness and contrast at the extremes clip at 0 and 1, so some of that failure is lost information, not a reader flaw.
- Round-four's one-frame-per-move reading at yardstick time is kept: a fresh picture with fresh noise per move.
- The second-look and one-look readers are separately trained (same pictures and steps), so their 1 to 2 point differences are noise.

## What I would do next

1. Train the reader on a broader spread of noise (up to 0.3) and lighting (brightness plus or minus 0.3 without clipping,
   a gradient across the picture), then re-run the table. This is the biggest open failure.
2. Make the second look smarter about cell size: it hurts size 8.5 to 9.5 (the bilinear crop under-samples large cells;
   blur before cutting).
3. A curriculum whose early tasks are closer to the later ones (discs on a grid, a row of cells), and a longer board
   budget; the present negative is for patch tasks that are too easy.
4. Movement with more than one change (i158) and with several frames.
5. Digits with a held-out style, and a third run for exp-078 (two of three were run).
6. Train the locator, crop and reader end to end (i156).

## Words I introduced (for the glossary)

- **Locator:** the reader's first step: from the whole picture it outputs the top-left corner of the board's cell grid and
  the size of a cell, in pixels (real numbers, so half-pixels are allowed).
- **Second look (refiner):** a second locator, applied twice, that is shown a crop at the first estimate with 2 cells of
  context and corrects the estimate.
- **Crop:** the board cut out at 6 pixels per cell with a 2 pixel border, by bilinear sampling.
- **Whole boards right:** all 42 cells of a board read correctly.
- **Mixed lessons (as used here):** each step trains the new task and the two earlier tasks doing worst.
- **Joined network:** a digit reader followed by a head that was trained on symbols.
- **View:** the settings of one picture (cell size, position, brightness, contrast, noise).
