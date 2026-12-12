# Connect Four

What the Connect Four policy is, how it was trained, how strong it is, what
worked and what did not, and whether to keep training it. Terms:
[[Glossary]]. A **policy** is a trained network that chooses moves.

## How to play against it

The strongest policy is the champion, `connect4-L5-pol-00190`. Its weights
are in the repository.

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

The policy is one network with a shared body and two outputs.

| Part | What it is |
|---|---|
| Input | The 6 by 7 board as two grids: "my pieces" and "their pieces", from the point of view of the player about to move |
| Body | Three convolution layers. Each slides 64 small 3 by 3 detectors over the board. Each is followed by batch normalisation and a ReLU activation function |
| Move output | The body's 2,688 numbers go through one layer of 128 nodes, then to 7 numbers: a preference for each column |
| Value output | The same 2,688 numbers go through another layer of 128 nodes, then to one number between -1 and +1: how good the position is for the player to move |
| Size | 764,872 weights. About 90% of them are in the two layers of 128 nodes, not in the body |

Compared with the networks in the growing-networks stream, which have tens
of weights, this is large. Compared with published game-playing networks,
which have millions, it is small.

## How it was trained

**It learned only by playing against itself.** It was never trained against
a solver or shown a correct move. Perfect-play solvers are used only to
*score* it.

One round of training (a **cycle**) is:

1. **Play 200 games against itself.** Before each move it runs a search of
   up to 200 positions. The move output suggests which moves to look at, and
   the value output judges the positions reached. For the first 12 moves of a
   game it picks among moves in proportion to how much the search looked at
   each, with some random noise mixed in, so that games differ. After that
   it plays the move the search looked at most.
2. **Learn from those games.** The move output is trained toward where the
   search spent its attention. The value output is trained toward who
   actually won. Each position is also used mirrored left to right. The
   optimiser is Adam with a learning rate of 0.001.
3. **Score the new network** with no search, on the fixed yardstick below.
4. **Keep it only if it is better**: it must beat the current champion head
   to head and also score higher on the yardstick.

The champion came out of 220 such cycles: 44,000 games.

This is the method published as AlphaZero, at a small scale. The search
makes each move better than the network's first instinct, and the network is
trained to make that better move its first instinct.

## How strong it is

**The yardstick.** 168 games against perfect-play programs that look 1 to 6
moves ahead, from 14 fixed openings, playing both sides. The score is the
share of points won. A score of 1.0 cannot be reached, because some of the
forced openings are lost positions. A second yardstick uses 120 fresh
openings that were never used to choose the champion.

| Player | Standard openings | Fresh openings |
|---|---|---|
| Random player | 0.000 | |
| Solver looking 4 moves ahead | 0.488 | 0.531 |
| **Champion, no thinking** | **0.705** | **0.600** |
| Solver looking 8 moves ahead | 0.717 | 0.737 |
| **Champion, thinking (200 positions)** | **0.815** | not measured |
| Solver looking 10 moves ahead | 0.830 | |

The 0.705 flatters it. The champion was picked as the best of 220 tries on
exactly those 14 openings. On openings it was never selected on it scores
0.600.

**Against a person.** The person played it three times on 2026-12-12, with
200 positions of thinking, with 2, and with none, and lost all three. That is
the only test against a person so far.

**Against perfect play.** The game is solved, so in positions late enough to
solve exactly, every move has a known true result. In the positions where the
choice of move changes the result, the champion picks a move that keeps the
best result 74.9% of the time. A random player does so 32.0% of the time. So
it throws away the right result in about one decisive position in four. It
is a strong casual player and well short of perfect.

## Two new networks trained from nothing

Round three started two runs from random weights, to see how long reaching
the champion's level takes with the faster training loop.

| Run | What differs | Games | Hours | Score, last three cycles | Best |
|---|---|---|---|---|---|
| `par` | Same network as the champion | 21,600 | 9.8 | 0.618 | 0.673 |
| `head` | Outputs that keep the board's shape | 34,600 | 9.5 | 0.661 | 0.696 |

Scored fairly, they match the champion. On the 120 fresh openings with no
search, the best network of each run scores 0.610 and 0.609, against the
champion's 0.600. They keep the true result in 72.0% and 72.7% of the
positions where the move matters, against 74.9%. By 23:00 UTC `head` had
played 44,200 games, with its last three cycles averaging 0.672.

For comparison, the champion's own run averaged 0.620 over its last 60
cycles. **So a network now goes from random weights to about the champion's
level in roughly ten hours on three processor cores.** The earlier estimate
of "days" was wrong. `par` was paused at 20:30 UTC to free processor cores;
`head` is still running. Both resume from where they stopped with
`swarm/agents/c4-zero/resume.sh`.

## What worked

| What | Effect | Experiment |
|---|---|---|
| Two outputs trained on what a search concluded | 0.113 to 0.705. By far the largest gain in the project | `exp-028` |
| Letting the policy think at move time | An unchanged network went from 0.071 to 0.310 with three moves of lookahead; the champion goes from 0.705 to 0.815 | `exp-020`, `exp-030` |
| Limiting thinking by positions examined, not by moves ahead | Strictly better at equal cost | `exp-023` |
| Learning from both players' moves in each game | Small but consistent gain | `exp-004`, `exp-014` |
| A faster training loop | 2.6 times faster with identical results; about twice as fast again with three games played at once | `exp-031`, `exp-035` |
| Outputs that keep the board's shape | No gain per game, but each cycle is about 30% faster, and after ten hours that run is ahead | `exp-036` |
| Showing the board as "mine and theirs" | In tic-tac-toe, five times fewer games than "red and yellow" | `exp-050` |

## What did not work

| What | Result | Experiment |
|---|---|---|
| One output for both jobs (value learning in the style of DQN) | Four lines of policies, best 0.113 | `exp-001` to `exp-026` |
| Mixing in games against the solver | Hurt | `exp-003` |
| A quota of end-of-game positions in each batch | Hurt | `exp-007` |
| Three times more training of the old kind | No gain | `exp-008` |
| A bigger network of the old kind | No gain; size was not the limit | `exp-010`, `exp-018` |
| Hand-made rewards for tactics | Helped only in one lucky run; did not reproduce | `exp-011` to `exp-017` |
| Learning from whole-game outcomes with one output | Worse | `exp-019` |
| Random opening moves in self-play | +0.031, below the +0.06 bar set in advance | `exp-030-random-openings` |
| Reward shaping with PPO | No effect in half an hour | `exp-041` |
| Starting the search-trained recipe from PPO's weights | No head start | `exp-042` |
| A2C | Collapsed onto one opening; not pursued | `exp-040` |

## PPO: a correction

PPO learns moves directly from wins and losses, with no search. An earlier
report said it was behind. With its runs now finished, that is not right.

| Core-hours of training | Search-trained recipe (3 runs, mean) | PPO, second setup (2 runs) |
|---|---|---|
| 1 | 0.114 | 0.101, 0.042 |
| 4 | 0.280 | 0.408, 0.315 |

After four core-hours PPO is at or above the search-trained recipe. It plays
about 90,000 games an hour against under a thousand. The comparison is
rough: the search-trained runs were timed by the clock on a busy machine,
and the first PPO setup collapsed completely. Where PPO levels off is not
known. It deserves a proper comparison at 10 and 20 core-hours.

## How much the architecture was explored

Very little.

- Early: two convolution layers of 32 detectors against three of 64, with a
  single output. No difference.
- The split into two outputs. The big gain.
- Outputs that keep the board's shape against flat outputs. No difference
  per game.

Never tried: a deeper body with skip connections, as published game networks
use; any form of attention; any other way of showing the board.

## Should we keep training it?

**The coordinator's view: no more from-nothing training for its own sake.**

- The question "can we get from nothing to a strong policy" is answered: ten
  hours.
- The policy is strong enough to be the first mastered game in the
  experiments that matter, which are about carrying skill from one task to
  the next.
- The curve has flattened. The champion's line gained nothing in its last 32
  cycles, and the two new runs are near the same level. Getting close to
  perfect play would take a different network and many more days, and would
  teach us little about learning faster.

**What to do with Connect Four instead:**

1. **Small game first.** Train one network on tic-tac-toe or three-in-a-row,
   then on Connect Four, with the search-trained recipe. Measure whether
   Connect Four is reached in fewer games. Then train both games in turns on
   the same network.
2. **A different view of the board.** Give the policy a picture of the board
   instead of the symbols, and train a front end that turns the picture into
   the board ([[Channels and shared outputs]]).
3. **A fair PPO comparison**, because it is far cheaper per game.

Both the first and second are started in round four.

## A small game first (round four)

One network with every weight shared between the games was trained on three
in a row on a 4 by 4 board, then on Connect Four. It reached 0.20 on the
yardstick in 600 to 1,200 Connect Four games, against 1,600 to 2,200 from
random weights. The lead was gone by 2,400 games, and the small-game
training cost about what it saved. Connect Four training wore the small game
down from about 0.93 to about 0.80. Training both in turns held the small
game at 0.833 without slowing Connect Four. Details: finding B8 in
[[Findings]].

## Where the code is

All of it is on the branch `swarm/games`, which combines every Connect Four
branch from rounds one to three. It is not yet merged into `main`.
