# Connect Four

Where the Connect Four work stands, how strong the policies are, and how to
play against one. Terms: [[Glossary]].

## How to play against the strongest policy

The strongest policy is the champion, `connect4-L5-pol-00190`. Its weights
are in the repository, so this works on any machine with the repository set
up (see `README.md`).

```bash
cd /local/home/cmcol/projects/adaptive-intelligence
source .venv/bin/activate

# The champion looks at the board once and moves. This is how it is scored.
python -m harness play

# The champion thinks before each move (up to 200 positions). Much stronger.
python -m harness play --lookahead 200

# Let the champion move first.
python -m harness play --first policy --lookahead 200
```

You type a column number from 0 to 6. `q` quits.

To feel what the yardstick's opponents are like, play a solver:

```bash
python -m harness play-solver --depth 4
python -m harness play-solver --depth 10
```

## How strong is it? Would an ordinary person lose?

This has not been tested against people, so what follows is inference from
its scores.

| Player | Score on the standard ladder | Score on fresh openings |
|---|---|---|
| Random player | 0.000 | |
| Solver looking 4 moves ahead | 0.488 | 0.531 |
| **Champion, no thinking** | **0.705** | **0.600** |
| Solver looking 8 moves ahead | 0.717 | 0.737 |
| **Champion, thinking (200 positions)** | **0.815** | not measured |
| Solver looking 10 moves ahead | 0.830 | |

- **Without thinking**, the champion is a little above a program that looks
  four moves ahead on openings it was not selected on. It takes a win when
  one is available and blocks an obvious threat most of the time in positions
  like those from its own games. An earlier champion was measured missing
  almost half of the available wins in unfamiliar positions, and this one has
  not been re-measured there. An attentive person who looks two or three
  moves ahead should beat it fairly often, especially by steering into odd
  positions.
- **With `--lookahead 200`**, it scores close to a program that looks ten
  moves ahead. Most casual players would lose most games to that. A strong
  player who knows the game's theory would still win, because the game is a
  win for the first player with perfect play.

## How close are the policies to perfect play?

Connect Four is solved, so for a position late enough in the game, every move
has a known true result. We measure how often a policy's move keeps the best
result available, in the positions where moves differ in outcome.

| Player | True result kept |
|---|---|
| Perfect play | 1.00 |
| Champion | 0.749 |
| The two new runs from random weights (at about 3,500 games) | 0.618 to 0.635 |
| Random player | 0.32 |

So the champion throws away the right result in about one of every four
decisive positions. That is far from perfect play.

## What is running now

Two training runs from random weights, started in round three:

| Run | What differs | Score, last three cycles | Best | Games |
|---|---|---|---|---|
| `par` | usual outputs | about 0.36 to 0.38 | 0.461 | about 4,800 |
| `head` | outputs that keep the board's shape | about 0.37 to 0.38 | 0.438 | about 5,400 |

The earlier champion needed about 44,000 games to reach 0.705. A cycle of 200
games now takes about five minutes, so if the new runs follow the earlier
curve, a policy at that level is roughly a day of this machine away. Mastery
is further, and nobody knows how much further.

Check progress: `python swarm/agents/c4-zero/analyze.py`, run from
`.worktrees/c4-zero`. Restart a stopped run:
`swarm/agents/c4-zero/resume.sh`.

## What "mastery" should mean (a proposal, not yet agreed)

Today mastery is defined as 0.90 against every opponent on the ladder. No
known player reaches that; the best reference scores 0.830. The proposal
(`swarm/agents/c4-zero/mastery-proposal.md`) is both of:

1. At least 0.74 on the 120 fresh openings with no thinking. That is the
   score of a program that looks eight moves ahead.
2. The true result kept in at least 0.90 of decisive positions.

## What has been learned

See section G of [[Findings]]. In brief: the two-output, search-trained
recipe is the only one that has produced a strong policy; thinking helps;
training can be made several times faster; policy-gradient methods, random
opening moves and board-shaped outputs did not help; and how the board is
shown has not been varied yet, although in tic-tac-toe it mattered five-fold.

## Where the code is

Everything from this work is on branches, not yet merged into the main line:
`swarm/connect-four` (verdict, speed-ups, fixed scoring, fresh-openings
yardstick), `swarm/c4-zero` and `swarm/c4-zero-head` (the two runs),
`swarm/c4-methods` (PPO and A2C), `swarm/bridge` (tic-tac-toe and the
falling-piece game).
