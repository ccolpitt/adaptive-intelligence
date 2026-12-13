# 20261213 Connect Four

*What the Connect Four policy is, how it was trained, how strong it is, what
worked and what did not, and what carried over from smaller games. Read it
to play against the policy, or to understand the Connect Four findings in
[[Findings]], Part 10. Brought up to date on 13 December 2026, after round
ten. Facts about processes that were running, such as training runs, are as
of the date given beside them.*

Connect Four is a game for two players. They take turns dropping a disc into
one of seven columns of a board six rows high, and the first to get four
discs in a line wins. A **policy** is a trained network that chooses moves.
A **solver** is a program that plays perfectly as far ahead as it looks. We
use solvers only to score policies, never to teach them. Other terms are in
[[Glossary]].

## How the score is read

Every score on this page, unless it says otherwise, is a **Connect Four
score**: the share of points won in games against solvers that look 1 to 6
moves ahead. The score runs from 0 to 1, and higher is better. 1.0 cannot be reached, because some of
the forced openings are lost positions. It measures playing strength. It is
not a ratio of costs, and it has nothing to do with the learning compute
ratio of the one-network milestone ([[Home]]).

The set of games is called the **solver ladder**: 168 games, from 14 fixed
openings, with the policy playing both sides. A second yardstick uses 120
**fresh openings** that were never used to choose the champion. (This
solver ladder is a different thing from the task ladder of 16 tasks in
[[The ladder climb]].)

## How to play against the champion

The strongest policy is the champion, `connect4-L5-pol-00190`. Its weights
are a file on the remote machine (`store/archive/`). They are not kept in
git.

```bash
cd /local/home/cmcol/projects/adaptive-intelligence
source .venv/bin/activate
python -m harness play                     # it looks at the board once and moves
python -m harness play --lookahead 200     # it thinks: up to 200 positions per move
python -m harness play --first policy      # it moves first
python -m harness play-solver --depth 8    # play a perfect-play program that looks 8 moves ahead
```

You type a column from 0 to 6, and `q` to quit.

## The network

The policy is one network with a shared body and two outputs. It is a
convolutional network: a convolution layer slides a set of small detectors
over the board, and each detector reports how strongly its pattern is
present at each cell. Its neurons use the ReLU activation function, which
gives zero when the total is negative and the total itself otherwise.

| Part | What it is |
|---|---|
| Input | The 6 by 7 board as two grids: "my pieces" and "their pieces", from the point of view of the player about to move |
| Body | Three convolution layers. Each slides 64 small 3 by 3 detectors over the board. Each is followed by batch normalisation (a step that keeps the numbers in a steady range) and a ReLU activation function |
| What the body hands on | 2,688 numbers. The last convolution layer has 64 detectors, and each detector gives one number at each of the 42 board cells (6 rows by 7 columns): 64 x 42 = 2,688. Each number says how strongly that detector's pattern is present at that cell |
| Move output | Those 2,688 numbers go through one layer of 128 neurons, then to 7 numbers: a preference for each column |
| Value output | The same 2,688 numbers go through another layer of 128 neurons, then to one number between -1 and +1: how good the position is for the player to move |
| Size | 764,872 weights. 688,384 of them (90%) are the connections from the 2,688 numbers to the two layers of 128 neurons. The body has only 75,456 |

Compared with the networks in the growing-networks line of work, which have
tens of weights, this is large. Compared with published game-playing
networks, which have millions, it is small.

## How it was trained

**It learned only by playing against itself.** It was never trained against
a solver or shown a correct move. Solvers are used only to *score* it.

One round of training (a **cycle**) is:

1. **Play 200 games against itself.** Before each move it runs a search of
   up to 200 positions. The search is Monte Carlo tree search in the form
   AlphaZero uses: it grows a tree of positions one at a time, the move
   output suggests which moves to look at, and the value output judges each
   new position. There are no random play-outs to the end of the game.
   Two things keep the games from all being the same:
   - **Noise in the search, at every move of the game.** At the start of
     each search, random numbers are mixed into the move output's
     suggestions (one quarter noise, three quarters suggestion), so the
     search sometimes looks at moves the network would have ignored.
   - **A random choice of move, for the first 12 moves only.** The move
     played is drawn at random, in proportion to how much the search looked
     at each move. From move 13 on it plays the move the search looked at
     most. The cut-off at 12 is the published default. Drawing for only 4
     moves, or for the whole game, was later tested and neither was shown to
     be better (findings K7 and L7).
2. **Learn from those games.** The move output is trained toward where the
   search spent its attention. The value output is trained toward who
   actually won. Each position is also used mirrored left to right. The
   optimiser is Adam with a learning rate of 0.001.
3. **Score the new network** with no search, on the solver ladder.
4. **Keep it only if it is better**: it must beat the current champion head
   to head and also score higher on the solver ladder.

The champion came out of 220 such cycles: 44,000 games.

This is the method published as AlphaZero, at a small scale. The search
makes each move better than the network's first instinct, and the network is
trained to make that better move its first instinct.

## How strong the champion is

| Player | Score on the standard openings (higher is better) | Score on the fresh openings |
|---|---|---|
| Random player | 0.000 | not measured |
| Solver looking 4 moves ahead | 0.488 | 0.531 |
| **Champion, no thinking** | **0.705** | **0.600** |
| Solver looking 8 moves ahead | 0.717 | 0.737 |
| **Champion, thinking (200 positions per move)** | **0.815** | not measured |
| Champion, thinking (800 positions per move) | 0.833 | not measured |
| Solver looking 10 moves ahead | 0.830 | not measured |

The 0.705 flatters the champion. It was picked as the best of 220 tries on
exactly those 14 openings. On openings it was never selected on it scores
0.600 ([[Findings]]: finding G1). Thinking before the move is worth about
0.11 in score at 200 positions, and more than 200 adds little (finding G2).

**Against a person.** The person played it three times on 12 December 2026,
with 200 positions of thinking, with 2, and with none, and lost all three.
That is the only test against a person so far.

**Against perfect play.** The game is solved, so in positions late enough to
solve exactly, every move has a known true result. In the 354 positions
where the choice of move changes the result, the champion picks a move that
keeps the best result 74.9% of the time. A random player does so 32.0% of the
time. So the champion throws away the right result in about one decisive
position in four. It is a strong casual player and well short of perfect.

## Two new networks trained from random weights

**What "the faster training loop" is.** The loop is the cycle described
above: play 200 games, learn from them, score. Two experiments made the same
loop run faster on the processor without changing anything that is learned.
`exp-031` stopped the search from asking the network about a position it had
already asked about, avoided a slow kind of arithmetic on very small
numbers, and ran the scoring games in parallel: 2.6 times faster, with
results identical to the last digit. `exp-035` played three self-play games
at once on three processor cores: a cycle took 4.1 to 4.7 minutes instead of
7.1 to 8.3, which is 1.8 times faster (finding G2).

Round three then used the faster loop to start two runs from random weights,
to see how long reaching the champion's level takes (finding G3).

| Run | What differs | Games | Hours | Score, mean of the last three cycles | Best score |
|---|---|---|---|---|---|
| `par` | Same network as the champion (764,872 weights) | 21,600 | 9.8 | 0.618 | 0.673 |
| `head` | Much smaller outputs that keep the board's shape (81,885 weights in all) | 34,600 | 9.5 | 0.661 | 0.696 |

Scored fairly, they match the champion. On the 120 fresh openings with no
search, the best network of each run scores 0.610 and 0.609, against the
champion's 0.600. They keep the true result in 72.0% and 72.7% of the
positions where the move matters, against 74.9%. At 23:00 UTC on 12
December `head` had played 44,200 games, with its last three cycles
averaging 0.672.

For comparison, the champion's own run averaged 0.620 over its last 60
cycles. **So a network now goes from random weights to about the champion's
level in roughly ten hours on three processor cores.** The earlier estimate
of "days" was wrong. `par` was paused at 20:30 UTC on 12 December to free
processor cores. Both resume from where they stopped with
`swarm/agents/c4-zero/resume.sh`. The present state of `head` is in
`swarm/STATUS.md`.

## How much of the network is used

Measured on 13 December 2026 on 7,459 positions from 300 games the champion
played against itself (`swarm/agents/coordinator/c4_firing.py`; finding J3).
A **unit** is one ReLU output: one detector at one board cell, or one of the
128 neurons in an output layer. A unit **fires** when its output is not
zero.

| Layer | Units | Share of units firing on a given position | Units that never fired |
|---|---|---|---|
| Convolution 1 | 2,688 | 17.1% | 754 (17 of the 64 detectors are dead) |
| Convolution 2 | 2,688 | 14.0% | 95 (2 detectors dead) |
| Convolution 3 | 2,688 | 6.7% | 0 |
| Move output's 128 neurons | 128 | 17.8% | 5 |
| Value output's 128 neurons | 128 | 6.5% | 25 |
| **Whole network** | **8,320** | **12.6%** | **879** |

![How often each unit fires](images/c4_firing.png)

- **On any one position, seven units in eight are silent.** Counting only
  multiplications whose input is not zero, the network does 536,000 of the
  3.83 million written down: 14%.
- **Firing rates are spread widely.** Of the 8,064 convolution units, 849
  never fire, 1,063 fire on fewer than 1 position in 100, about 5,400 fire
  on between 3% and 30% of positions, and none fires on more than 98%.
- **Some of it can be switched off with no retraining.** Removing the 16
  least-used first-layer detectors changes no move. Halving the value
  output's 128 neurons changes its judgement by 0.002. Zeroing the smaller
  half of the 688,384 big-layer weights changes the move in 2.3% of
  positions. Going further changes moves quickly: at 90% zeroed, 17% of
  moves differ. These are measurements made by the experimenter, not part of
  how the network plays.
- **The stronger evidence that it is too big** is the `head` run: a network
  with 81,885 weights, nine times fewer, reaches the same strength.

So three quarters of a million weights is more than this level of play
needs. How small a network could reach it has not been tested.

## What made the difference, by kind of change

| Kind of change | What happened |
|---|---|
| **What the network is trained toward** | The largest gain by far. Training two outputs toward what a search concluded took the score from 0.113 to 0.705. Nothing else comes close |
| **Thinking at move time** (the search) | Large. The same champion scores 0.705 without thinking and 0.815 with 200 positions |
| **How the board is shown** | Large in the small game: "mine and theirs" needed five times fewer games than "red and yellow" |
| **Making the loop faster** | No gain per game, but about five times more games per hour, which is what made the from-random-weights runs possible |
| **Network size and shape** | No gain. Bigger did not help; nine times smaller did not hurt |
| **Shaping the reward** | No reliable gain in any form tried |
| **More training of a method that was not working** | No gain |

## What worked

| What | Effect on the score | Experiment |
|---|---|---|
| Two outputs trained on what a search concluded | 0.113 to 0.705. By far the largest gain in the project | `exp-028` |
| Letting the policy think at move time | An unchanged network went from 0.071 to 0.310 with three moves of lookahead; the champion goes from 0.705 to 0.815 | `exp-020`, `exp-030` |
| Limiting thinking by positions examined, not by moves ahead | Strictly better at equal cost | `exp-023` |
| Learning from both players' moves in each game | Small but consistent gain | `exp-004`, `exp-014` |
| A faster training loop | 2.6 times faster with identical results; 1.8 times faster again with three games played at once | `exp-031`, `exp-035` |
| Outputs that keep the board's shape | No gain per game, but each cycle is about 30% faster, and after ten hours that run is ahead | `exp-036` |
| Showing the board as "mine and theirs" | In tic-tac-toe, five times fewer games than "red and yellow" | `exp-050` |

## What did not work

**How far to trust this table.** Not equally. Most of these were tried on
the old one-output method, which itself topped out at 0.113, and most were
single runs. None was re-implemented independently. A result of "no gain on
a method that was failing" says little about the same idea on the current
method. The right-hand column says which is which.

| What | Result | Experiment | Tested on | Trust |
|---|---|---|---|---|
| One output for both jobs (value learning in the style of DQN) | Four lines of policies, best 0.113 | `exp-001` to `exp-026` | old method | High: many runs |
| Mixing in games against the solver | No gain | `exp-003` | old method | Low: never tried on the current method |
| A quota of end-of-game positions in each batch | No gain; it distorted the value estimates | `exp-007` | old method | Low: never tried on the current method |
| Three times more training of the old kind | No gain | `exp-008` | old method | Fair |
| A bigger network of the old kind | No gain; size was not the limit | `exp-010`, `exp-018` | old method | Fair: several runs |
| Hand-made rewards for tactics | Helped only in one lucky run; did not reproduce | `exp-011` to `exp-017` | old method | Fair: repeated |
| Learning from whole-game outcomes with one output | Worse | `exp-019` | old method | Fair: several runs |
| Random opening moves in self-play | +0.031 in score, below the +0.06 bar set in advance | `exp-030-random-openings` | current method | Low: one run |
| Reward shaping with PPO | No effect in half an hour | `exp-041` | PPO | Low: one run each, half an hour |
| Starting the search-trained recipe from PPO's weights | No head start | `exp-042` | current method | Low: one run |
| A2C | Collapsed onto one opening | `exp-040` | A2C | Not a fair test: two runs of one setting, stopped after 15 minutes. The fix that rescued PPO was never applied to it |

## PPO: a correction

PPO is a standard method that learns moves directly from wins and losses,
with no search. An earlier report said it was behind. That report was
written when PPO had trained for one core-hour (one hour of one processor
core). With its runs finished at four core-hours, it is not right
(finding G4).

**What was compared.** Both methods trained the same network (the
champion's: three convolution layers, two outputs, 764,872 weights) from
random weights, and both were scored the same way, with no search. The only
difference is how the network is trained.

| | Search-trained recipe | PPO |
|---|---|---|
| Where a game's moves come from | A 200-position search before every move | The move output alone, no search |
| What the move output is trained toward | Where the search spent its attention | Moves that led to wins are made more likely, moves that led to losses less likely |
| Opponent | Itself | A pool of its own earlier versions, and itself half the time |
| Games per core-hour | Under 1,000 | About 90,000 (80,000 in the agent's own notes) |

Two PPO settings were tried. The first (a small bonus for varied play, a
learning rate of 0.0003) collapsed onto a single opening within ten minutes
and stayed near zero. The second (a five times larger bonus for varied play,
a learning rate of 0.0001, and a gentle start) is the one in the table.

| Core-hours of training | Score of the search-trained recipe (mean of 3 runs) | Score of PPO, second setup (each of 2 runs) |
|---|---|---|
| 1 | 0.114 | 0.101, 0.042 |
| 4 | 0.280 | 0.408, 0.315 |

After four core-hours PPO is at or above the search-trained recipe. The
comparison is rough: the search-trained runs were timed by the clock on a
busy machine, and the first PPO setup collapsed completely. Where PPO levels
off is not known. It deserves a proper comparison at 10 and 20 core-hours.

## Is 44,000 games a lot?

**It is not a fixed setting.** 44,000 is where the champion's run happened
to be when its best network appeared. `par` was paused at 21,600 games and
`head` had passed 48,000 on 12 December.

**Is it still improving? No.** The `head` run, scored every 200 games and
averaged over each block of 4,000 games:

| Games played | Mean Connect Four score (higher is better) | Share of games won against a random player |
|---|---|---|
| up to 4,000 | 0.256 | 95% |
| 4,000 to 8,000 | 0.389 | 99% |
| 8,000 to 12,000 | 0.440 | 99% |
| 12,000 to 16,000 | 0.514 | 100% |
| 16,000 to 20,000 | 0.524 | 99% |
| 20,000 to 24,000 | 0.561 | 100% |
| 24,000 to 28,000 | 0.600 | 99% |
| 28,000 to 32,000 | 0.618 | 100% |
| 32,000 to 36,000 | 0.638 | 100% |
| 36,000 to 40,000 | 0.635 | 100% |
| 40,000 to 44,000 | 0.644 | 100% |
| 44,000 to 48,000 | 0.645 | 100% |

Most of the gain comes in the first 16,000 games, and the score has been
flat since about 32,000.

**A lot or a little?** Both, depending on the comparison.

- Against published systems of the same kind it is very little. AlphaZero
  played tens of millions of games of chess, and AlphaGo Zero several
  million of Go (figures from memory, not checked).
- Against a person it is enormous. A thoughtful adult might reach this
  level in about 100 games: over 400 times fewer.

**How to reason about the gap.** The person does not start from nothing.
They can already see that pieces form lines. They already know what a
threat is and how to think "if I go here, they go there", from other games.
They were told the rules in a sentence. The network starts with random
weights and has to discover that three in a row means anything at all.

That is the point of this project. The fair question is not "how many games
from nothing" but "how many games for the next game, given what was already
learned". Section "What carried over from smaller games" below gives the
measurements so far.

**How low could it go?** Unknown. Three things would lower it: learning
more from each game played, carrying over more from earlier games, and
choosing which positions to play instead of playing whole games. Games
needed to reach a set score should be a headline number from now on.

## One run per design is too noisy to compare designs

At 3,000 games, four runs of the same design, from different random starts,
scored 0.219, 0.097, 0.132 and 0.077: a spread of 0.14. Every design change
tried (random move choice for 4 or 42 moves, two or five convolution layers,
16 or 32 detectors, a learning rate of 0.0003 or 0.003) fell inside that
spread (finding K7). With four runs per design, drawing the move at random
for only 4 moves looked 0.065 ahead at 3,000 games (median 0.180 against
0.115), which could happen by luck about 1 time in 10, and the gap was gone
at 6,000 games (finding L7). So a Connect Four comparison needs at least four
runs per design. Connect Four sweeps are paused until a question needs that.

## How much of the architecture was explored

Very little.

- Early: two convolution layers of 32 detectors against three of 64, with a
  single output. No difference.
- The split into two outputs. The big gain.
- Outputs that keep the board's shape against flat outputs. No difference
  per game.

Never tried: a deeper body with skip connections, as published game networks
use; any form of attention; any other way of showing the board.

## Should we keep training it?

**The coordinator's view, from 12 December 2026: no more training from
random weights for its own sake.**

- The question "can we get from random weights to a strong policy" is
  answered: about ten hours.
- The policy is strong enough to be the first game used in the experiments
  that matter, which are about carrying skill from one task to the next.
- The curve has flattened. The champion's line gained nothing in its last 32
  cycles, and the two new runs are near the same level. Getting close to
  perfect play would take a different network and many more days, and would
  teach us little about learning faster.

**What was done with Connect Four instead:** a small game first, then
Connect Four; a picture of the board instead of symbols; and a fair PPO
comparison, which is still owed.

## What carried over from smaller games

Carry-over means that a network is cheaper to teach a new task because of
tasks it has already learned. The project's central hypothesis (conviction
2 in [[Findings]]) says it should happen. The measurements are these.

- **Tic-tac-toe to a falling-piece game on a 4 by 4 board with three in a
  row ("drop-three").** The network that had learned tic-tac-toe reached an
  exact score of 0.95 on drop-three in a median of 5,760 games against 11,520
  from nothing, about twice as fast (finding B3). The exact score is the
  share of reachable positions where the move keeps the result that perfect
  play allows.
- **Drop-three to Connect Four.** One network was trained on three in a row
  on a 4 by 4 board, then on Connect Four. It reached a Connect Four score of
  0.20 in 600 to 1,200 games, against 1,600 to 2,200 from random weights. The
  lead was gone by 2,400 games, and the small-game training cost about what it
  saved. Connect Four training wore the small game down from about 0.93 to
  about 0.80 (finding B8). Training both games in turns held the small game
  at 0.833 without slowing Connect Four in one run. Holding it with lessons
  kept the small game at 0.972 to 0.977 but slowed Connect Four, and counting
  the small game's own games the 0.20 was reached after 5,200 to 6,000 games,
  which is no saving (finding J8).
- **Two small games that share the rule for winning.** A network that had
  learned three in a row on a 3 by 4 board, or tic-tac-toe, scored 0.92 to
  0.97 on three in a row on a 4 by 4 board before playing a single game there,
  and reached 0.95 in 320 to 640 games, against 5,920 from nothing. A control
  whose first game had its winner decided at random gave no gain (6,560
  games). When the winning rule changed, from three in a row to four in a
  row, nothing carried over (6,240 games against 6,880) (finding O3). The
  gain is in speed, not in how good the network ends up.
- **Reading a picture of the board.** The champion plays as well from a
  picture of the board as from symbols once a small reader has been trained
  on about 300 pictures (score 0.705 either way; 0.665 with a reader trained on
  30 pictures) (finding I1). The reader breaks when the board is shifted by
  half a cell: whole boards read right fell from 99.9% to 48.5% (finding I2).
  A reader that first finds the board reads it anywhere (finding J9).

## Where the code is

On 12 December 2026 all of it was on the branch `swarm/games`, which combines
every Connect Four branch from rounds one to three. Whether it has since been
merged into `main` is not recorded on this page; `swarm/STATUS.md` says.
