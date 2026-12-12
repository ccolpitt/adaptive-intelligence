# Handoff: perception (round four)

Written 2026-12-12, about 22:55 UTC. Work and commits are in the working copy
`.worktrees/perception` (branch `swarm/perception`). Result files are in
`/home/cmcol/.kiro/crew/scratch/ff10f478/perception/` (outside the repository,
so they may be cleaned up; the numbers below are copied from them).

## The headline

**From a picture, the unchanged champion plays exactly as well as from the
symbols, once a small reader is taught on about 300 pictures.** The champion
(`connect4-L5-pol-00190`) with no search scores 0.7054 on the 14 standard
openings (168 games against the solver ladder). Behind a picture reader that
was trained on 300 pictures (mean of 3 training runs with different seeds) it
scores 0.705, the same. The reader gets 100.0 percent of the 42 cells right
and 100.0 percent of whole boards right on 2,000 positions it never saw.

**How many pictures the reader needed** (each picture is a different position,
drawn once at 6 pixels per cell, board shifted by up to 2 pixels each way,
Gaussian pixel noise of standard deviation up to 0.1; 3 runs per size; the
reader has 7,891 weights):

| Pictures | Cells right | Whole boards right | Champion behind it (0.7054 with the true board) |
|---|---|---|---|
| 3 | 91.6% | 32.0% | 0.062 |
| 10 | 95.2% | 60.9% | 0.389 |
| 30 | 99.94% | 98.0% | 0.665 |
| 100 | 99.99% | 99.8% | 0.701 |
| 300 | 100.0% | 100.0% | 0.705 |
| 1,000 | 100.0% | 100.0% | 0.705 |

One misread cell can change the move, so the champion's score falls faster
than the reading accuracy: at 30 pictures only 2 percent of boards are misread
but the score is 0.04 below the champion's own.

**Where it breaks** (the reader of the table above, trained on one view, and a
second reader trained on a wider spread; 3 runs each, 500 held-out positions
per condition; table shows whole boards right). The champion's score is given
where it was measured.

| Test view | Reader trained on one view | Reader trained on a wider spread |
|---|---|---|
| Trained view (6 px cells, shift 2, noise <= 0.1) | 99.9% (score 0.705) | 98.7% (0.684) |
| Cell 4 px | 18.7% (0.051) | 13.6% (0.030) |
| Cell 5 px | 85.2% (0.459) | 47.3% (0.106) |
| Cell 7 px | 100% (0.705) | 98.5% (0.694) |
| Cell 8 or 9 or 10 px | 100% | 99.1 to 99.6% (score at 9 px: 0.695) |
| Shift 3 px | 48.5% | 50.8% |
| Shift 4 px | 28.6% (0.053) | 30.2% (0.041) |
| Shift 5 px | 19.2% | 19.9% |
| Noise 0.2 | 56.5% | 59.8% |
| Noise 0.3 | 2.3% (0.008) | 21.7% (0.066) |
| Brightness -0.3 or +0.3 | 0.2% or 0.0% | 11.3% or 0.4% |
| Contrast 0.5 | 0.1% | 20.7% |
| Contrast 0.3 | 0.0% | 1.5% |

So the reader copes with bigger cells than it was trained on (the pooling
adapts to size) but not smaller than 5 pixels, where a disc is under 3 pixels
across. **The strongest limit is the board's position: a shift of 3 pixels
(half a cell) already breaks it, even for the reader trained with shifts up to
3**, because the reader averages evidence over a fixed window that assumes the
board sits where the picture format says. Brightness and contrast changes
break it completely unless it was trained across them, and even then only
partly. The wider-spread reader was trained for only 600 steps (about 38,000
picture passes) and is the weaker reader on the trained view (0.684), so its
numbers say little about how far training on a spread can go.

## The alternative: learn to play straight from the picture

I attached a new picture-reading body (84,000 weights) to the champion's two
frozen output layers and trained only the body to copy the champion's move
scores and position value on the same positions (no board labels). One run per
size, same pictures as above, 2,000 held-out positions:

| Pictures | Picks the champion's column | Mean error in position value | Score, no search |
|---|---|---|---|
| 300 | 28.7% | 0.533 | 0.018 |
| 1,000 | 33.0% | 0.424 | 0.036 |
| 3,000 | 38.7% | 0.388 | 0.042 |
| 10,000 | still running at the time of writing; see "Still running" | | |

The two-step route (read the board, then let the champion play) is far better
with the same pictures: at 300 pictures it scores 0.705 against 0.018. The
direct route needs far more than 3,000 pictures, and the trend (agreement
rising about 5 points per threefold increase) suggests tens of thousands.
Reason I believe: the two-step reader learns 42 simple labels per picture,
while the direct body has to learn the champion's internal code, which is not
a clean function of the picture. I did not test that reason.

## The first rungs of the seeing curriculum

I taught the reader's convolution layers two small exact tasks first (is there
a light-dark boundary in a 10 by 10 pixel patch; does the patch hold a light
disc or only an empty hole), then compared board reading with the same layers
started from random weights (6 runs each, same training budget, 1,000 held-out
positions). **Teaching the rungs first did not help**: whole boards right at 10
board pictures were 77.2 percent taught against 83.6 percent from scratch; at
3 pictures 32.6 against 44.9 percent. Caveat: the rungs themselves were only
partly learned (held-out patch accuracy 0.93 for the edge, 0.96 for the disc,
below the 0.99 bar I set), because I stopped pre-training at 500 steps. So this
is a negative result for a weak version of the idea, not a test of the full
idea. Teaching the rungs to the bar, and seeing whether the carried-over layers
should be frozen or free, is the next step.

## What was done, experiments and verdicts

Registered in `store/registry` of the working copy (commit on `swarm/perception`).

| Id | Question | Verdict |
|---|---|---|
| exp-070 | First reader (pooled over the whole picture) | refuted: about 95% of cells, 20 to 30% of boards, champion 0.08 to 0.12; the 3,000-picture size was not run |
| exp-071 | Second reader (per-pixel evidence averaged over the board area): how many pictures | supported |
| exp-072 | Which views does it read | inconclusive: the prediction that the narrow reader fails at 9 px was wrong (it reads 9 px perfectly); the broad reader fails at 5 px (it is undertrained) |
| exp-073 | Learn straight from the picture | prediction text said "about 60,000 weights"; the body has 84,000. Prediction (80% agreement with 1,000 pictures) failed; no verdict recorded yet, waiting for the 10,000 run |
| exp-074 | Rungs first | refuted (with the caveat above) |

Reproduce (from `.worktrees/perception`, with `PYTHONPATH=$PWD`, one thread,
`taskset -c 8`, the project's `.venv/bin/python`):

- Wiring check, champion alone and behind a perfect reader, both 0.7054:
  `python -m perception.baseline`
- Reader sweep: `python experiments/exp_071_picture_frontend_v2.py run --out DIR --sizes 3,10,30,100,300,1000`
- Views: `python experiments/exp_072_views.py run --out DIR` (needs exp-071's saved readers in DIR)
- Direct route: `python experiments/exp_073_direct.py run --out DIR --sizes 300,1000,3000,10000`
- Rungs: `python experiments/exp_074_seeing_rungs.py run --out DIR`
- Tables: `python -m perception.summarise DIR`

Files: `perception/render.py` (the renderer: cell size, shift, brightness,
contrast, noise), `perception/core.py` (positions, the readers, the pair, the
direct policy), `experiments/exp_07*.py`. No weights are committed.

## What I assumed and how sure I am

- Positions for training and testing come from games of random play and of the
  champion's own sampled play, cut at a random length, with test positions
  excluded from training. Real yardstick positions (played against the solver)
  are a third source; the champion score is measured on those directly, so the
  score is not affected by this choice, but the reading accuracies may differ.
- Three runs per size is the minimum; the 30-picture score ranged 0.607 to
  0.705 across runs, so the difference between 30 and 100 pictures is solid but
  the exact numbers at 10 and 30 pictures are loose. The direct route and the
  rungs experiment used one run per size and six runs, respectively.
- The pictures are drawn from the mover's point of view (my pieces brighter
  than theirs), not as red and yellow. A real camera would not know whose turn
  it is; that is an extra thing to read.
- Reading at yardstick time draws a fresh noise and shift for every move.

## Still running when I wrote this

The direct route at 10,000 pictures (one run, about 20 minutes) was still
running on core 8 under `queue3.sh`. Its line will be appended to
`/home/cmcol/.kiro/crew/scratch/ff10f478/perception/exp073.jsonl`
(`python -m perception.summarise <that folder>` prints it). It is the only
thing left running from me; kill with `pkill -f exp_073_direct`.

## What I would do next

1. Fix the shift break: let the reader find the board's frame (a learned step,
   or a search over shifts that picks the one where cells look most like discs
   or holes). Logged as idea i145.
2. Train the broad reader for as long as the narrow one (it got a fifth of the
   passes), then re-test the views.
3. Teach the two rungs to the 0.99 bar, then repeat exp-074 and also try
   keeping the carried layers frozen.
4. A board seen at an angle and with shaded discs (idea i144), then written
   digits (the next rung in `wiki/Channels and shared outputs.md`).
5. The direct route: start the body from the reader's layers (it already knows
   where discs are) and see whether that lowers the pictures needed.

## Proposal: how a picture channel is declared in the formal system

In `wiki/Formal definitions.md`, section 2, a channel is declared with name,
direction, type, shape, code. For a picture channel I suggest:

- **Type:** `picture`, a grid of grey levels in [0, 1].
- **Shape:** height by width in pixels, one value per pixel (or colour planes).
- **Code:** grey level 0 = black, 1 = white; the format also states the blank
  margin around the content (the reader above depends on it).
- **View:** the settings of the thing that made the picture (size of the object
  in pixels, shift, brightness, contrast, noise) are *not* part of the channel
  but of each question; a task that uses the channel lists the range of views
  its questions are drawn from, and the mastery of a skill is reported per view
  range (as in the table above), since a picture reader that works on one view
  is not a reader.
- A picture channel is read by a **front-end skill** whose task is "name what
  is in the picture" with an exact answer, and whose output is a symbolic
  channel (here the 6 by 7 board of empty, mine, theirs). The champion's
  input channel is unchanged; only the front end sits between.

## Words I introduced (for the glossary)

- **Reader (front end):** the small network that turns a picture into the
  symbolic board.
- **The pair:** the reader followed by the unchanged champion.
- **View:** the settings used to draw one picture (cell size, shift,
  brightness, contrast, noise).
- **Narrow reader / broad reader:** a reader trained on one view / on a wider
  spread of views.
- **Direct route:** a new picture body feeding the champion's frozen move and
  value layers, trained to copy the champion.
- **Taught arm / scratch arm:** reader whose convolution layers were first
  taught the edge and disc tasks / reader started from random weights.
