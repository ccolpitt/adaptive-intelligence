# 20261214 Handoff: linelength (round eleven): does what a network learned about three in a row carry over to four in a row?

Written 01:20 UTC on 14 December 2026 (work started 23:19 UTC on 13 December). Nothing is running. Code, committed on branch `swarm/games` (commit `a75f03e`, never pushed): `.worktrees/games/growing_networks/work/linelength/` and `.worktrees/games/tests/test_linelength.py`. Run files and saved network weights (not in git): `swarm/agents/linelength/runs/`. Full tables: `swarm/agents/linelength/out/analysis.txt`. Picture: `swarm/agents/linelength/out/curves.png`. Experiments `exp-130` to `exp-134` are registered and reported.

## The plain answer

**No. None of the changes made three in a row carry over to four in a row in any way that matters.** The best networks, taught two shorter lengths and then given four in a row, score 0.81 to 0.84 on four in a row before playing it. That is a share of positions where the move chosen keeps the perfect-play result, and it is barely better than choosing moves at random (which scores 0.769 on this game) and well short of the 0.90 that was the aim. They also need no fewer games than a network started from nothing to reach 0.90 (most runs of both kinds do not reach it within 9,000 games). Giving the network the length as an input, repeating its pattern detectors, and adding a layer that counts how many in a row it has seen, all gave the same result as the plain network.

One thing did carry, in the other direction. A network with the counting layer that had first learned four in a row reached 0.90 on three in a row in 320 games (range 320 to 640), against 1,920 to 3,200 games from nothing, and scored 0.835 on three in a row before playing it, against 0.68 from nothing. That is four helping three, not three helping four. It came from having learned four in a row, not from learning the length as a separate idea: the networks barely change their play when told a different length (see "Do the networks use the length?").

## How the measurements were made (so the numbers can be read)

- **The games.** A 4 by 4 board, pieces fall to the lowest empty cell, and the first player to get `k` in a row wins: `k` = 2, 3 or 4. Every game is solved completely by search, so we know the best result from every position. Four in a row on 4 by 4 is a draw with perfect play. Two in a row has only 159 positions and is easy.
- **Exact score** (a share of positions, from 0 to 1, higher is better): in each of up to 20,000 positions, does the move the network picks keep the best result that perfect play still allows? Choosing a legal move uniformly at random scores 0.688 on two in a row, 0.694 on three in a row and **0.769 on four in a row**. So 0.77 on four in a row is the score of guessing, and 0.90 means real play. I call the score "before playing" the score of the network on the target game with its weights untouched.
- **Learning.** The self-play learner of round ten (`transfer`): 32 games per round, the network picks the move whose resulting position it values highest (random move with probability 0.7), and learns from exact results of finished games and from its own values for later positions. "Games" counts these self-play games. The score is checked every 320 games. "Games to 0.90" is the number of games on the target game until the score first reaches 0.90; "never" means not within 9,000 games (the budget; the learning rate falls to a twentieth over those 9,000 games).
- **Runs.** Six runs per arm (an arm is one kind of run), random starts 10 to 15 (round ten used 0 to 5). Figures are the median with the lowest and highest of the six in brackets. I call a difference real only when the six-run ranges do not overlap, or the median gap is far larger than both ranges. With six runs this is a judgment, not a test.
- **Teaching before the target.** An earlier stage is taught until the exact score on its game reaches 0.95 (0.90 if the stage contains four in a row, which is slow), or for 9,000 games per game. "Taught in alternation" means 10 rounds on one game, then 10 on the other, repeatedly, on one network.
- **The coin-flip control.** The same teaching with the winner of every finished game decided by a coin flip, for as many games as the real teaching used. It shows what a network gains from merely being trained for a while.

## The networks (all ordinary PyTorch modules, in `llib.py`)

- `plain`: round ten's network. Three 3 by 3 convolution layers of 16 channels (small pattern detectors that slide over the board), then the average and the largest value of each channel over the board, then 32 hidden units and one output. It is told nothing about the length.
- `kin`: the same, with a third input plane, a constant plane holding k/4 on every cell. **Designed:** the length is an ordinary input.
- `rec`: **designed:** one convolution layer (16 channels) applied three times in turn to its own output, so a detector of "three" can be reused as part of "four". Fewer weights than `plain` (3,857 against 6,177).
- `run`: **designed:** two convolution layers, then a layer that counts runs. For each of the four directions (along a row, down a column, and the two diagonals) and each of 4 learned detectors, a 1 by 1 convolution and a sigmoid give a number between 0 and 1 per cell ("this cell belongs to my line"). Then four times `r = gate * (1 + r at the previous cell along the direction)`. So `r` at a cell is the length of the unbroken run of switched-on cells ending there. The largest `r` on the board per direction and detector goes to the hidden layer, with the pooled convolution features and k/4.
- `runk`: `run`, except that what the hidden layer gets is `clamp(largest run - (k - 1 - j), 0, 1)` for j = 0, 1, 2: whether the longest run is at least k, k-1 and k-2 long. **Designed:** the comparison of a run's length with the winning length happens inside the layer, with k as its input. What the network found: which cells and which patterns the detectors respond to, and everything after that.

## Tables

Exact score on the target game before playing it, then games to 0.90 and 0.95 (median and range of six runs). "From nothing" arms have not been taught anything first.

### `exp-130`: the limit, reproduced (plain network, three then four in a row)

| Arm | Exact score before playing | Games to 0.90 | Games to 0.95 | Exact score after 9,000 games |
|---|---|---|---|---|
| four in a row from nothing | 0.770 (0.762-0.784) | 3 of 6 never; the others 6,720-8,640 | 6 of 6 never | 0.899 (0.893-0.910) |
| three in a row first, then four | 0.816 (0.791-0.834) | 1 of 6 never; the others 3,520-7,680 | 6 of 6 never | 0.912 (0.890-0.925) |
| coin-flip winners in the three-in-a-row stage, then four | 0.768 (0.762-0.784) | 5 of 6 never; the other 5,120 | 6 of 6 never | 0.884 (0.850-0.923) |

Round ten's limit holds on new starts for the score before playing (0.816 against 0.770 is a head start of 0.05, ranges nearly touching, and it is also only 0.05 above guessing). Games to 0.90 come out somewhat better than round ten saw (5 of 6 carried runs reach it, against 3 of 6 from nothing, ranges overlapping): a small head start at most, not the large gain seen for board size and placement (finding O3). The coin-flip control is no better than from nothing. Verdict from the calculator: refuted (the registered prediction said the carried network would need as many games as from nothing; it needed fewer, by a median that cannot be compared because the from-nothing median is "never").

### `exp-131`: the length given as an input (`kin`)

| Arm | Exact score before playing | Games to 0.90 | Exact score after 9,000 games |
|---|---|---|---|
| from nothing | 0.769 (0.755-0.780) | 5 of 6 never; the other 7,360 | 0.871 (0.861-0.904) |
| taught three, then four | 0.808 (0.788-0.819) | 5 of 6 never; the other 7,040 | 0.880 (0.862-0.905) |
| taught two, then three, then four | 0.815 (0.772-0.830) | 4 of 6 never; the others 4,800-7,680 | 0.875 (0.772-0.925) |
| taught two and three in alternation, then four | 0.836 (0.823-0.845) | 3 of 6 never; the others 4,160-6,400 | 0.900 (0.772-0.938) |
| as above with coin-flip winners | 0.764 (0.753-0.791) | 6 of 6 never | 0.868 (0.859-0.886) |

Teaching two lengths in alternation gives the highest score before playing (0.836, range apart from from-nothing's 0.769 and from the coin-flip's 0.764, but overlapping the other taught arms) and a slightly larger share of runs reaching 0.90. It is a head start of 0.07 over guessing and does not reach 0.90. No arm reaches 0.95 within 9,000 games. Verdict: refuted (prediction: above 0.90 before playing).

### `exp-132`: line and length kept apart inside the network (taught two and three in alternation, then four)

| Network, arm | Exact score before playing | Games to 0.90 | Exact score after 9,000 games |
|---|---|---|---|
| `rec` from nothing | 0.771 (0.750-0.781) | 6 of 6 never | 0.852 (0.846-0.870) |
| `rec` taught 2 and 3, then 4 | 0.812 (0.802-0.821) | 6 of 6 never | 0.830 (0.813-0.835) |
| `run` from nothing | 0.772 (0.764-0.775) | 5 of 6 never; the other 7,040 | 0.878 (0.860-0.906) |
| `run` taught 2 and 3, then 4 | 0.818 (0.801-0.822) | 6 of 6 never | 0.887 (0.828-0.891) |
| `runk` from nothing | 0.768 (0.763-0.779) | 3 of 6 never; the others 7,680-8,960 | 0.890 (0.864-0.904) |
| `runk` taught 2 and 3, then 4 | 0.815 (0.800-0.824) | 5 of 6 never; the other 8,000 | 0.889 (0.881-0.906) |
| `runk`, coin-flip winners | 0.773 (0.765-0.781) | 6 of 6 never | 0.876 (0.863-0.885) |

All three designs end up where `kin` and `plain` did: 0.81 to 0.82 before playing, no fewer games. `rec` does worse after 9,000 games than from nothing. Verdict: refuted (prediction: runk above 0.90 before playing).

### `exp-133` and `exp-134`: a length never asked, and the controls added after seeing it

Taught two and four in alternation (the four-in-a-row stage stops at 0.90, which none reached by 9,000 games; lowest final score on the taught games 0.835 for `kin` and 0.877 for `runk`), then asked for three in a row, which was never taught. Three in a row from nothing is also given as a yardstick (0.69 before playing; guessing scores 0.694).

| Arm | Exact score before playing | Games to 0.90 | Games to 0.95 | Exact score after 9,000 games |
|---|---|---|---|---|
| `kin` from nothing | 0.694 (0.684-0.738) | 3,520 (2,240-6,720) | 3 of 6 never; others 6,400-7,680 | 0.951 (0.928-0.956) |
| `kin` taught 2 and 4, then 3 | 0.811 (0.792-0.882) | 1,760 (640-4,800) | 3 of 6 never; others 3,200-8,320 | 0.949 (0.936-0.967) |
| `runk` from nothing | 0.679 (0.634-0.683) | 1 of 6 never; others 1,920-3,200 | 4 of 6 never; others 3,840-8,320 | 0.933 (0.668-0.964) |
| `runk` taught 2 only, then 3 | 0.821 (0.781-0.831) | 3,040 (1,920-4,800) | 5 of 6 never; the other 8,320 | 0.943 (0.931-0.951) |
| `runk` taught 2 and 4, then 3 | **0.856 (0.838-0.871)** | **320 (320-640)** | 3,840 (2,240-6,080) | 0.961 (0.953-0.970) |
| `runk` taught 4 only, then 3 (`exp-134`) | 0.835 (0.825-0.860) | 320 (320-640) | 1,920 (960-1,920) | 0.973 (0.972-0.978) |
| `runk` taught 2 and 4 with coin-flip winners, then 3 (`exp-134`) | 0.709 (0.658-0.732) | 1 of 6 never; others 2,240-4,480 | 6 of 6 never | 0.925 (0.668-0.942) |

This is the one real gain: the `runk` network taught four in a row (with or without two in a row) reaches 0.90 on three in a row in 320 games, against 1,920 to 3,200 from nothing and 2,240 to 4,480 after the coin-flip control, and ends higher. The control taught only four in a row does as well as the one taught two and four (scores before playing 0.835 and 0.856, ranges overlapping; games to 0.95 1,920 against 3,840). So the gain comes from having learned four in a row, which contains three-in-a-row patterns, not from interpolating between two taught lengths. `exp-133` verdict: refuted (prediction: above 0.90 before playing; it was 0.856). `exp-134` verdict: supported (taught-2-and-4 beats taught-4-only and coin-flip on the score before playing, 0.856 against 0.835 and 0.709), but the first comparison lies inside the ranges, so only the comparison with the coin-flip control is a real difference. `exp-134` was added after seeing `exp-133`, and said so in its registration.

### Do the networks use the length? (`out/probe_k.txt`, no training; networks taught 2 and 3, six runs)

Exact score on four in a row before playing, with the network told k=2, 3 or 4: `kin` 0.788, 0.827, 0.836; `run` 0.796, 0.811, 0.818; `runk` 0.771, 0.811, 0.815; `rec` 0.768, 0.815, 0.812 (medians). Told 3 or told 4 gives the same play within 0.01. On three in a row `runk` told 3 or 4 scores 0.950 and 0.946, told 2 scores 0.803. So the networks tell two from the longer lengths, but do not tell three from four, which is what carrying three over to four needs. They learned "a line of at least three" as one thing.

## What was designed and what was found

- **Designed by me:** the experiments; the length input; the repeated-detector layer; the run-counting layer; the comparison of run length with k inside `runk`; the order of teaching; the gentler step used in alternation stages (below).
- **Found by the networks:** all weights, including which cells the line detectors respond to. Whether the length is actually used was not designed: the probe says it is used only weakly.
- **A change made after seeing a failure (disclosed):** the first alternation (two and three) stage collapsed, with the network choosing one move everywhere (scores 0.623 and 0.668 on the two games; it happened in the first alternation runs of `exp-131` and in two of three short tests at learning rate 2e-3, with and without the gradient limit). I changed the alternation stages only (learning rate 1e-3, the size of one update's combined gradient limited to 0.3; 3 of 3 short tests then held, seeds 10, 12 and 13). The collapsed files are kept in `runs/discarded_collapsed/`. Single-game stages and all target runs are unchanged, so the from-nothing arms are not given this step. This was decided before any alternation result was seen; the predictions were written before any run.

## The rule of no outside hands

Met. Every network is an ordinary `torch.nn.Module` whose forward pass is the whole rule. The length k reaches the network only as a constant input plane (and, in `runk`, as the same number used in the layer's own arithmetic). Nothing turns a part of a network on or off, and nothing is selected, frozen or reset while a network answers or learns; the one learner updates all weights with one optimiser. What the experimenter fixes before running, as in every earlier round, is the curriculum (which games are taught, in which order, and when a stage stops at its score) and the learning rate. A stage that stops "when the score reaches 0.95" reads the score from the exact solver, which a network that is simply asked to move never sees.

## How sure I am

- **Sure (six of six runs, ranges apart or touching only slightly):** carrying three to four gives a score before playing of 0.81 to 0.84 against 0.77 for a never-taught network and 0.769 for random play; no design reached 0.90. The coin-flip controls give nothing.
- **Fairly sure:** the networks barely use the length input (the probe shows it at every one of 24 network-and-game pairs, six runs each).
- **Moderately sure:** four teaching three-in-a-row faster in `runk` (320 against 1,920 to 3,200 games; the ranges are apart for `runk`, but the three-in-a-row check is done every 320 games so 320 means "already there at the first check").
- **Not sure or not tested:** each experiment ran for only 9,000 games, so "never" means not within that, and four in a row from nothing is slow (round ten used 20,000); one network size and one learning rate; the stage taught four in a row never reached its 0.90 stop; other sizes of board and larger lengths. **Step 5 of the brief (up one size) was not run**, because nothing worked on 4 by 4; the 4 by 5 four-in-a-row game could not be solved in round ten's time and a look-ahead player was not built.
- **Tests:** `python -m pytest -q` in the working copy: 346 passed, 0 failed (338 existing and 8 in `tests/test_linelength.py` that check the counting layer counts a run along rows, columns and diagonals, that all five networks give values in range from only the board and k, and that k alone changes `runk`'s output).

## One command to show me wrong (about 3 minutes, a new random start)

I claim a `runk` network taught two and three in a row scores about 0.81 on four in a row before playing it, against about 0.77 for a never-taught one. A score above 0.90 would show me wrong. I ran it on seed 20 at 01:20 UTC and got 0.815 (taught) against 0.771 (never taught), as claimed. It writes only new files for seed 20, and overwrites no registered result.

```
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/linelength && OMP_NUM_THREADS=1 taskset -c 5 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python show_wrong.py 20
```

## Next

1. Test the direction that worked: teach four in a row first, then three, and see whether it holds for other pairs (five then four on a larger board) and for a network with no length input.
2. Make the length matter: the probe shows the networks ignore it. Teach each position's value under more than one length, so that a wrong length costs something.
3. Up one size, with a memory-light solver for 4 by 5 four in a row or a perfect player that looks a fixed number of moves ahead.
