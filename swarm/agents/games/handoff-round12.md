# 20261216 Handoff, round twelve: `games`

Started 00:13 UTC, finished about 02:00 UTC on 16 December 2026. Nothing is running. Code (committed on branch `swarm/games`): `.worktrees/games/growing_networks/work/gamesmix/` (`mastery.py`, `mixlib.py`, `run_two_arm.py`, `run_multi.py`) and `.worktrees/games/tests/test_gamesmix.py`. Run files, analysis scripts and tables: `swarm/agents/games/runs12/` (per-run JSON in `exp141/`, `exp142/`, `exp143/`, `exp144/`; tables in `analysis141.txt`, `analysis142.txt`, `analysis143.txt`, `ratios142.txt`). Notes: `swarm/agents/games/notes-round12.md`. No weight files were saved. Experiments `exp-140` to `exp-144` are registered and reported on the board records.

## The plain answer

**Connect Four is not mastered by the owner's definition.** With one look and no thinking ahead, the champion won 0.448 of the points against the perfect-play program that looks 8 moves ahead (268 games), so it does not beat it. Against the program that looks 6 moves ahead it won 0.524 of the points, which is above one half by an amount (about 0.02) smaller than the likely noise of about 0.03, so I call that a tie and not a win. When the champion thinks (looks at up to 200 positions per move) it beats both: 0.716 against 6 moves and 0.659 against 8 moves.

**In small games, teaching true parts of four in a row first cuts the games needed for four in a row by about 15 times, but the parts cost three times as much as they save, and the learning is not more durable.** Letting a learner choose among several games did not make all four games reach 0.90 faster than four separate networks; the one network needed 2 to 3 times more games, and a wider network fixed part of that.

## The mastery test (exp-140)

What was tested. The champion `connect4-L5-pol-00190` chooses its move from one look at the board (no thinking ahead). It plays the perfect-play program (a depth-limited negamax search, "6 moves ahead" = 6 plies) from the 14 standard openings and the 120 fresh openings (openings the champion was never picked on), each opening from both seats: 28 + 240 = 268 games per row. All play is deterministic, so one opening and seat is exactly one game. Win = 1 point, draw = one half, loss = 0. "Beats" = more than half the points. The "share of points" is the points won divided by the games played; 0.5 is level, higher is better for the champion.

| Champion | Opponent (looks ahead) | Standard 14 openings (28 games): wins-draws-losses, share | Fresh 120 openings (240 games): wins-draws-losses, share | All 268 games: wins-draws-losses, share |
|---|---|---|---|---|
| No thinking | 6 moves | 11-5-12, 0.482 | 113-28-99, 0.529 | 124-33-111, **0.524** |
| No thinking | 8 moves | 15-2-11, 0.571 | 94-20-126, 0.433 | 109-22-137, **0.448** |
| Thinking, 200 positions per move (comparison only) | 6 moves | 16-3-9, 0.625 | 163-23-54, 0.727 | 179-26-63, **0.716** |
| Thinking, 200 positions per move (comparison only) | 8 moves | 17-3-8, 0.661 | 145-26-69, 0.658 | 162-29-77, **0.659** |

Reading it. The fresh openings are the fair yardstick: the champion was picked as the best of 220 tries on the standard 14, and it scores better there against the 8-move program (0.571) than on the fresh ones (0.433). This matches finding G1. The no-thinking champion is about as strong as the 6-move program and clearly weaker than the 8-move program. The rough noise (standard error) of a share of points over 268 games is about 0.03 if the games were independent; they are not quite (two seats per opening), so the real noise is a little larger. I did not run a significance test.

Order of events, said plainly. The no-thinking games were played, and their results seen, before `exp-140` was written into the experiment record (I wrote the record after, and its text says so). Only the thinking half was unseen. The calculator marks `exp-140` "inconclusive" because the games are deterministic and so there is one run, below its three-run minimum; the table above is the result.

## The two-arm test on four in a row (exp-141, and exp-143)

**What was designed.** Four in a row on a 4 by 4 board with falling pieces. The network is the round-ten board-size-independent network (three 3x3 convolution layers of 16 neurons, mean and max over all cells, a 32-neuron hidden layer, one value output) with a second small output layer used only for the parts. The score is the exact score: the share of all reachable positions where the move the network picks keeps the result perfect play allows (from the round-ten solver). The parts are two exact tasks with solved answers, asked of boards from random play: (1) "is there a line of four on this board for the player who just moved?"; (2) "can the player to move next make a line of four with one move?". "Which move makes four" is task 1 asked of the board after each move; "which move stops the other player making four" is task 2 asked of the board after each move (pick the board where the answer is no). Both answers are true; no part answer is false. Held-back questions were fresh random boards that were never shown during teaching (4,000 of them).

- Arm A: four in a row from nothing.
- Arm B: the two parts first (up to 303,000 exposures, stopping early if both parts were at 0.98 right on held-back questions and on a training sample), then four in a row.
- Arm C, a **control in a network that is thrown away** (its answers are false by design): the same number of part exposures as arm B used on that seed, with every answer a fresh coin flip, then four in a row.
- All arms: four in a row is taught until exact score 0.90 (cap 12,000 games). Then, for durability, the network is taught three in a row on the same board to 0.90 (cap 5,000 games) with no practice of four in a row, the exact score on four in a row is read, and four in a row is taught again to 0.90 (cap 12,000 games).
- Six random starts per arm: seeds 12600 to 12605. An **exposure** is one showing of one question with its answer; a game counts every position it trains on (rows), a part question counts once per part.

**Hypothesis and why it was worth testing.** The finding P7 (round eleven) was that a network that learned three in a row did not carry over to four in a row. Four in a row needs two things three in a row does not teach: seeing lines of four, and noticing a four that can be made next move. Teaching exactly these first should give a head start. Coin-flip parts show what mere training gives.

**Results (median of six runs, lowest to highest in brackets).**

| Measure | A: four in a row from nothing | B: parts first | C: coin-flip control |
|---|---|---|---|
| Part exposures spent before the game | 0 | 303,104 (all six runs hit the cap; parts were 0.95 right on held-back questions, range 0.935 to 0.959, not the 0.98 aimed at) | 303,104 |
| Exact score on four in a row before it is shown at all (good = high; arm A is the network with no teaching) | 0.769 (0.755 to 0.777) | 0.838 (0.697 to 0.912) | 0.773 (0.759 to 0.781) |
| Games on four in a row to reach 0.90 | 7,200 (6,080 to 8,000) | 480 (320 to 2,560) | 9,760 (6,080 to 9,920); 2 of 6 never reached 0.90 in 12,000 games |
| Game exposures to reach 0.90 | 105,600 (88,580 to 115,700) | 6,960 (4,539 to 36,580) | 143,500 (90,460 to 146,100); 2 of 6 never |
| Part plus game exposures to reach 0.90 | 105,600 | 310,100 (307,600 to 339,700) | 446,600; 2 of 6 never |
| Exact score on four in a row after three in a row was learned with no practice (good = high) | 0.851 (0.840 to 0.859) | 0.857 (0.830 to 0.865) | 0.857 (0.847 to 0.868) |
| Share of its own earlier exact score kept (that score divided by the score before the later game) | 0.942 | 0.936 | 0.949 |
| Exposures to bring four in a row back to 0.90 | 9,328 (4,578 to 14,060) | 4,732 (4,637 to 14,110) | 14,090 (9,047 to 18,960); 2 of 6 never |

The six qualities (section 2a of `wiki/Formal definitions.md`).
- **Forward help** H of the parts for the game, counting game exposures only: 1 - 6,960 / 105,600 = **0.93**. It does **not pay for itself** (the section's test): 303,104 + 6,960 = 310,064 exposures against 105,600 from nothing, about 2.9 times more.
- **Head start** Z: 0.838 - 0.769 = **+0.07** for B; +0.00 for the coin-flip control.
- **Durability** D (exact score on four in a row after a later game, no practice): A 0.851, B 0.857, C 0.857. The three arms are the same within the spread of runs. Parts first did **not** make the learning last longer. The row "share of its own earlier exact score kept" shows about 6% of the score is lost in every arm.
- **Relearning saving** R = 1 - (exposures to relearn) / (exposures to learn the first time): A 0.91, B 0.25 (-1.99 to 0.66), C 0.90. B's R is low only because its first learning was so cheap (6,960); in plain numbers B needs 4,732 exposures to come back and A 9,328, so B comes back in half as many.
- **Held-back accuracy** of the game: the exact score is over all reachable positions of the 4 by 4 board, most of which the learner never saw. It reaches 0.90 and does not memorise a table. Held-back accuracy of the parts: 0.95 (0.935 to 0.959). The parts, used as move choosers on held-back positions, pick a move that makes four 0.994 of the time (n = 525 to 2,000 positions in the sample, one set) and a move that stops the other player's four 0.975 of the time.
- **Breadth, world-model score**: not measured.

**Verdict.** `exp-141` supported (three clauses of its prediction: B needs under 0.8 times A's game exposures, C does not, and B's score after the later game is above A's; the last clause holds by 0.857 against 0.851, which is inside the spread, so read it as no difference).

**How few part exposures help (exp-143, seeds 12620 to 12625, prediction made after exp-141 and before the runs).** Part teaching stopped at 16,384, 32,768 and 106,496 exposures.

| Measure | A from nothing | Parts 16,384 exposures | Parts 32,768 | Parts 106,496 |
|---|---|---|---|---|
| Parts right on held-back questions (lower of the two parts) | - | 0.66 | 0.75 | 0.89 |
| Game exposures to reach 0.90 | 122,500 (84,810 to 160,400) | 144,500; 3 of 6 never | 149,900; 2 of 6 never | 62,950 (23,050 to 176,200) |
| Part plus game exposures | 122,500 | 160,900; 3 of 6 never | 182,600; 2 of 6 never | 169,400 (129,500 to 282,700) |

Verdict `exp-143` refuted: all three predicted clauses failed. Reading: a few tens of thousands of part exposures do nothing for the game; at about 106,000 (parts 0.89 right) the game takes half as many exposures; the large saving (15 times) appears only once the parts are 0.95 right. In no setting do the parts and the game together cost less than the game alone. I did not tune the way the parts are taught (a batch of 64 boards, learning rate 0.002); a faster way to teach them would change this, and is the first idea logged.

## Several games in one environment (exp-142, exp-144)

**Design.** One network, four games: tic-tac-toe, three in a row on 3 by 4 and on 4 by 4, four in a row on 4 by 4. Arm `alone`: a separate network per game from nothing, to 0.95 or 20,000 games; games added up. Arm `fixed_order`: one network, each game in turn to 0.90 (second run: 0.95), cap 20,000 games each, never revisited. Arm `chooser`: one network; after each block of 320 games on one game, all four scores are read; a game that had reached the target and has fallen more than 0.02 below it is revisited first; otherwise the game whose own score rose most in its last block (an unplayed game counts as rising by 1) among those below target; stop when all four are at the target at once; each game has at most 20,000 games, the whole run 80,000. The rule is part of the program and runs by itself. Seeds 12610 to 12613.

**Hypothesis.** On the logic tasks a learner that chose its next task used about 0.7 times the work of a fixed order (findings K3, P2), and in round ten, one network for two related games cost 0.42 to 0.74 of two separate networks (games, to 0.95). So I predicted the chooser would beat the fixed order and the four separate networks.

| Measure (target 0.90, median of four runs, lowest to highest) | Four separate networks, added up | Fixed order | Chooser |
|---|---|---|---|
| Games until each game has reached 0.90 at least once | 14,400 (13,440 to 15,680); 1 of 4 never (four in a row never reached 0.90 in 20,000 games) | 8,960 (6,720 to 9,280) | - |
| Games until all four are at 0.90 **at the same time** | 14,400 (a separate network never forgets) | **never**: at the end tic-tac-toe is 0.77 (0.74 to 0.81), 3x4 0.84, 4x4 three in a row 0.77, only four in a row 0.90 | 36,480 (32,960 and 40,000); 2 of 4 never within 80,000 games |
| Learning compute (multiplications and additions) against separate networks | 1.00 | 0.57 to 0.71 (3 of 4 runs where separate networks all reached 0.90) | 2.4 times in the one run where it finished and separate networks also reached 0.90 (12611); 4.5 and 4.9 times in the two runs where it hit the 80,000-game cap without finishing; run 12612 (finished) has no comparison because its separate four-in-a-row network never reached 0.90 |
| Largest fall of any game from its own best score | 0 | 0.15 (0.12 to 0.16) | 0.08 (0.04 to 0.10) |

Two readings. (1) In a fixed order, the first three games are nearly free once tic-tac-toe is learned (3x4 and 4x4 three in a row are already at 0.90 when their turn comes), so every game has reached 0.90 at some time within 0.62 times the games of four separate networks; but learning four in a row afterwards erases much of the rest, so one network never holds all four. This is the forgetting that finding P7 and the round-ten "first game survives" table already showed, now on four games. (2) The chooser can hold all four, but it costs 2.4 to 4.9 times the learning compute of separate networks and is slower in games, because the games interfere (a block on one game lowers the others and the revisits repair them: 33 to 89 revisit blocks per run).

**Answering cost (the cost of one answer), memory.** One network replaces four networks of the same size, so the memory ratio is 0.25 (the weights of one network divided by the weights of four). The cost to answer one question is the same as one separate network of the same size: the answering compute ratio is 1.00, for any frequency of the four games. Not below 1, and not above. The wider network below (twice the neurons per layer) has roughly four times the weights and multiplications of the small one (estimated from the layer sizes, not timed), so against four small networks its memory ratio is about 1.0 and its answering ratio about 4. I did not fit the growth of the cost with the number of games (four games only).

**Is network size the cause? (exp-144, seeds 12630 to 12633, written after seeing exp-142.)** The same chooser, with 32 convolution neurons per layer and 64 hidden neurons: all four games at 0.90 at the same time in 3 of 4 runs, in 24,320, 35,840 and 22,720 games (median of those: 24,320), against 2 of 4 runs and 32,960 and 40,000 games for the small network. The fourth wide run did not finish within 80,000 games. Verdict `exp-144` supported by the calculator, whose median ignores the run that never finished; read it as "helps, not settled" with four runs. Even so, the wide chooser's 24,000 to 36,000 games are about 1.7 to 2.5 times the separate small networks' 14,400.

**Verdict `exp-142` refuted.** The chooser did not beat the fixed order or the separate networks on all four games at 0.90. At target 0.95 no arm ever got all four games to 0.95 at once (four in a row alone never reached 0.95 in 20,000 games in any of the four separate-network runs here, and the round-ten table shows 4 of 6 never from nothing); details in `analysis142.txt`.

**A discarded first version.** My first chooser had no limit on games per game, and in two runs it spent 62,000 and 75,000 of 80,000 games on tic-tac-toe (its score creeps up a little every block, so its rise stayed the largest), and tic-tac-toe stalled at 0.93 because the learning rate decays with a game's own games. I changed the rule to cap each game at 20,000 games and discarded those two runs (they are in `runs12/exp142/discarded_v1/`). I also fixed, before any result was kept, a bug that read the target as 0.09 and not 0.90. The exp-142 results come after both changes, so the registered script fingerprint is of an earlier version; the code in git is the one that produced the results.

## Checkers (not built; half a page)

Checkers is not in the code. It needs: (1) **Rules**: an 8 by 8 board with only the 32 dark squares used, men moving one square diagonally forward, kings both ways, compulsory capture, multiple jumps in one turn (a player's turn can be several jumps), promotion on the far row (in some rules a promoting man ends its turn), win by leaving the other side with no legal move, and a draw rule (for example 40 moves with no capture or promotion) to end the game. (2) **A solver or another exact yardstick**: checkers is solved (Schaeffer's team, 2007: draw with perfect play) but only with a database of billions of positions, which we do not have. An exact yardstick like the one for small connect-k boards (all reachable positions) is not possible at 8 by 8. Two usable substitutes: 4x4 or 6x6 mini-checkers solved completely, and a depth-limited search program (as for Connect Four) used as the opponent, with the share of points won as the score. (3) **Board as input**: four planes (my men, my kings, their men, their kings) on the 8 by 8 grid; the moves are not a drop column but a from-square and a to-square, with captures; move choice by the "value of the position after a move" (as here) needs a generator of legal moves including jump sequences. (4) The network of exp-141 is board-size-independent but reads moves as "cells"; here a move changes two or more cells (leave, land, remove the captured men), so the afterstate approach still works but the number of moves per position is up to a dozen and varies. I would start with 6 by 6 checkers, which is solvable in minutes, to test whether the two-arm test and the chooser behave the same as on connect-k games.

## The rule of no outside hands (the ten questions of section 0)

1. Task named only by values on input neurons: in exp-142 the network is never told which game; the board size and the pieces are the only input. The program supplies the legal moves and which game's rules apply (it builds the afterstates); that is an outside hand (no).
2. Answer neurons chosen by the network, not by the code: **no**. The program lists every legal move, asks the network for the value of each afterstate and picks the largest (and the part outputs are read the same way). It is the output choice the owner wants the network to make itself.
3. Switched-off neurons: none are switched off (yes, trivially).
4. Changes while learning are written rules with compute counted: partly. The chooser is a written rule that runs by itself; its scoring of all four games every 320 games is not counted in the compute above (listed apart as `score_rows_uncounted_in_games` in each chooser file). The parts-first schedule and the fixed order are chosen by me, not by a rule in the system.
5. Settings same for all tasks and fixed in advance: yes (one learning rate and one exploration rate; the 0.02 revisit margin and the 20,000-game cap were fixed in the chooser's code, the cap after seeing the discarded first version).
6. The learner decides for itself when a task is learned: **no**. The stop is when the exact score from the solved yardstick reaches 0.90. That is an outside scorer.
7. Ordinary framework code: yes (PyTorch, automatic gradients). Saved and loaded with the standard tools: not done (nothing saved).
8. After loading, answers with nothing attached: not tested.
9. Savings shown in seconds: **no**. Only counted multiplications and additions and exposures.
10. Separate networks have the same rules: yes, the same network, the same learner and settings, and the same cap; the sizes were chosen by me (16 and 32 neurons, not tuned per game).

## The rule that tasks must be true

All part answers are exact (checked against a brute-force count in `tests/test_gamesmix.py`) and all game results are the solved results. The only false answers are in arm C of exp-141 (coin-flip parts), a control in a network that is thrown away and labelled as such; it is never built on.

## How sure I am

- Sure that the champion does not beat the 8-move program with one look (0.448 of points, all four group-and-depth views agree in sign except the standard 14, on which it was picked), and that thinking makes it beat both.
- Sure of the direction and the size of the saving in game exposures from the parts (six of six runs, ranges apart: B 4,539 to 36,580 against A 88,580 to 115,700; a seventh run on seed 12690, run as the check below: B 9,387 against A 70,346). Sure that the parts cost more than they save as I teach them. Not sure that this has to be so: I did not tune the part teaching.
- Not sure about durability (differences of 0.006 inside the range of runs) and about whether the wider network really fixes the interference (four runs; one failed).
- The "not mastered at 6 moves" call rests on 0.524 against a noise of about 0.03.
- Not done: the world-model score; the number of games and exposures for tic-tac-toe plus three in a row to see "do simple games help complex ones" among the games (the fixed order shows it free at 0.90 for the three smaller games, but that is not a controlled two-arm test); the growth of the cost to answer with the number of games (only four games); checkers (by design).
- Process note: once I used `pkill -f` on my own test script (a mistake against the rule); it matched only my own shell command and that script, and nothing else was affected (the mastery runs kept going).

## The command that would show me wrong (about 3 minutes)

Run arms A and B of exp-141 on a start nobody used, in a scratch folder (it overwrites no registered file). I claim B needs under 0.8 times A's game exposures; if B needed as many as A, the claim of a 15-fold saving would be wrong. On seed 12690 I got B 9,387 and A 70,346.

```
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix && for a in B A; do OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 6 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_two_arm.py 12691 $a $KIROCREW_SCRATCH/g141check | python3 -c "import sys,json; r=json.loads(sys.stdin.read()); print(r['arm'], r['game']['cross'].get('0.9'), r['parts_exposures'])"; done; rm -rf $KIROCREW_SCRATCH/g141check
```

## Ideas logged

Three in the idea log (agent `games`): teach the parts with far fewer exposures; a chooser rule that does not get stuck on a slowly improving game; a revisit rule that keeps all four above 0.90.
