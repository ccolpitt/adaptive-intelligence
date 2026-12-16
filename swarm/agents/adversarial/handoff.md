# 20261216 Handoff, round thirteen: `adversarial`

Written about 03:50 UTC on 16 December 2026. Nothing is running. Code (not committed; the coordinator commits): `.worktrees/games/growing_networks/work/adversarial/` (`advlib.py`, `run160.py`, `run161.py`, `run162.py`, `run163.py`, `go160.sh` to `go163.sh`). Run files: `swarm/agents/adversarial/runs/exp160` to `exp163` (one JSON per run) and the tables in `swarm/agents/adversarial/analysis_all.txt` (made by `analyze.py`). Experiments `exp-160` to `exp-163` were registered before they ran and reported with `report_all.py`. No weight files were saved. Core 7 only; seeds 13600 to 13635 (and 13699 once, for a smoke test of exp-160 and later of exp-162, discarded).

## The plain answer

**Showing learned games again at growing intervals does make one network hold all four small games at 0.90 at the same time (the fixed small-to-large order never did, in 4 of 4 runs), but it did not make learning faster: it took 32,480 games (median of four runs, one never finished in 40,000) against 16,960 for four separate networks, and about the same as the chooser of finding Q8 (33,600).** Interleaving (one block of games on each game in turn) was no better (it held all four at 0.90 in 1 of 4 runs, so the owner's guess that interleaving makes overall learning faster did not hold for these games). Teaching the true parts of four in a row with fewer showings did not work: no variant reached 0.95 right on both parts in 150,000 showings, and parts plus game cost 1.7 to 2.6 times the game from nothing. Of the general rules of adversarial learning, **random opening plies** was the one rule that helped on both games and at larger scale (it learned four in a row to 0.90 in all 6 runs where plain self-play did so in only 3 of 6, and it kept more strength on first moves never trained on); a falling exploration rate and learning from the end of the game backward made tic-tac-toe worse.

## What was designed and what was found

"Designed" means chosen by me before the numbers; "found" is what the runs showed. A **game** here is one self-play game, an **exposure** is one training row shown (the board just after a move, with its target), an **exact score** is the share of all reachable positions in which the network's chosen move keeps the result that perfect play allows (a yardstick solved exactly, from round ten), and a **block** is 320 games on one game. "Learned" means exact score 0.90 or more; no game is called mastered.

### exp-160 (designed: four small games, five ways of ordering them). Verdict: refuted

The four games: tic-tac-toe, three in a row on 3 by 4, three in a row on 4 by 4, four in a row on 4 by 4 (the games of finding Q8; pieces fall except in tic-tac-toe). One convolution network (16 neurons per layer, the round-twelve network) for all four, or four separate networks.
Hypothesis and why: spaced showings of learned tasks cut forgetting on exact tasks (finding Q2); in round twelve the fixed order forgot and the chooser repaired it only at 2.4 to 4.9 times the compute. A schedule fixed in advance should repair forgetting more cheaply than the chooser but not beat separate networks. Prediction (registered): spaced needs under 0.8 times the chooser's games, and more than separate networks. Gaps (4, 8, 16 blocks) were not tuned.

| Way | Runs that held all four at 0.90 at once | Games until all four at 0.90 at once, median (each run) | Largest fall of any game below its own best (0 = none; bad = high) | Learning compute against separate networks (multiplications and additions of training and move choice; ratio of two compute counts; below 1 = cheaper) |
|---|---|---|---|---|
| Four separate networks, added up | 4 of 4 | 16,960 (15,040; 14,720; 19,840; 18,880) | 0 (a separate network never forgets) | 1.00 |
| One network, small to large, no revisits | 0 of 4 | never (stopped after 7,040 to 12,160 games with the first three games at 0.72 to 0.88) | 0.12 to 0.18 | no run finished |
| Same plus spaced revisits | 3 of 4 | 32,480 (26,240; 31,360; never in 40,000; 33,600) | 0.04 to 0.07 | 1.7 to 2.2 in the three finished runs |
| Interleaving (one block per game in turn) | 1 of 4 | never (27,200; never; never; never) | 0.05 to 0.22 | 1.8 in the one finished run |
| Chooser of finding Q8 (cap 40,000; 3 seeds) | 2 of 3 | 33,600 (25,600; 33,600; never) | 0.06 to 0.10 | 1.7 and 2.3 in the two finished runs |

Scoring of all four games every block is not in the compute. Spaced revisits need only the score of the game being learned and a final check, so the fixed schedule itself would not need the scoring; I scored every block anyway to measure falls.

What this says. Revisits at growing intervals cut the largest fall from 0.12 to 0.18 to 0.04 to 0.07, and are the difference between never holding the four games and holding them in 3 of 4 runs. They did not save work against separate networks, which are faster (about half the games) and never forget; the one network's gain is the memory ratio (one network's weights against four: 0.25) only. Spaced revisits and the chooser are the same within the spread of runs (32,480 against 33,600 games; 3 and 4 runs). The verdict calculator says refuted because the first clause (spaced under 0.8 times the chooser) failed; the second clause (spaced slower than separate networks) held.

Not done: the "later help" of a small game on a bigger one, measured with a control. In exp-162 the second game was learned right after the first with no unrelated-game control: after tic-tac-toe, three in a row on 3 by 4 reached 0.90 in a median 320 games (the first block), against a median 2,400 games from nothing; after three in a row on 3 by 4, tic-tac-toe reached 0.90 in the first block as well. That is a large forward help of simple games on a related game but it has no unrelated-task control, so by our own rule it is a lead, not a finding.

### exp-161 (designed: cheaper parts of four in a row). Verdict: refuted

Parts: the two exact questions of finding Q8 ("is there a line of four for the player who just moved", "can the player to move make a line of four next move"). Variants: P0 as in round twelve (batch 64, learning rate 0.002); P1 batch 256, rate 0.005; P2 as P0 with half of each batch drawn from the questions the network still gets wrong ("positions that matter"); P3 as P1 with that focus. Each run stopped at 150,000 showings or when both parts were 0.95 right on 4,000 held-back boards. Four seeds. Prediction: P3 reaches 0.95 within 100,000 showings, and parts plus game cost less than the game from nothing. Settings were guessed, not tuned.

| Arm | Parts right on held-back boards after 150,000 showings (lower of the two parts, range of runs; good = high, aim 0.95) | Game exposures to 0.90 afterwards, median (range) | Parts plus game exposures, median | Exact score on four in a row before the game, median (1 = all right; the game from nothing starts at 0.77) |
|---|---|---|---|---|
| A: game from nothing | none taught | 104,900 (96,900 to 154,600) | 104,900 | 0.77 |
| P0 round-twelve way | 0.91 to 0.92 | 25,900 (13,900 to 84,200) | 177,000 | 0.79 (0.68 to 0.90) |
| P1 big batch | 0.87 to 0.91 | 32,300 (13,800 to 146,100) | 188,000 | 0.82 (0.72 to 0.89) |
| P2 focus on wrong | 0.84 to 0.86 | 28,400 (4,700 to 75,700) | 180,000 | 0.76 (0.71 to 0.89) |
| P3 big batch and focus | 0.66 to 0.70 | 119,400 (89,400 to 140,800) | 275,000 | 0.76 |

The second part ("can make four next move") is the one that stays weak (0.84 to 0.92). None of the variants reached 0.95 on both in 150,000 showings, so I could not test whether a faster way of teaching reaches the 15-fold saving of finding Q8 for fewer showings. What I found: a bigger batch with a bigger rate (P1) is no faster than the round-twelve way (P0), the focus on wrong questions helped the first part (0.96 to 0.97) and hurt the second (0.84 to 0.86), and the two together (P3) were worse than either. The saving in game exposures from parts that are 0.91 right (about 4 times at the median for P0, from 104,900 to 25,900) is real but nowhere near paying for 150,000 showings. I did not try curvature teaching (finding Q5) because its code is not in this tree; that is the open lead. So: cheap parts first does **not** yet make the whole cheaper than the game from nothing (conviction 5, simple first, is "not yet" here, with the cost of teaching the parts in the way).

### exp-162 (designed: four rules of adversarial self-play on two small games). Verdict: refuted

Games: tic-tac-toe and three in a row on 3 by 4. Self-play, the network picks its own moves (the plain rule, exploration rate 0.7 = 7 moves in 10 random). Rules: `epsdown` exploration falls 0.7 to 0.1 over 3,000 games (opponents get stronger); `endfirst` games start from positions with few empty cells, more allowed as learning goes (learning from the end backward); `pool` in half the games one seat is played by an older copy (pool of the last 6 copies, one added every 640 games); `opening` the first two moves of every game are random. Hypothesis, from the literature on self-play curricula and from finding Q8: curricula of opponents and starting from the end speed learning; variety of openings helps on openings never trained. Four seeds, two games, so 8 runs per rule. Prediction (registered): `epsdown` and `endfirst` each reach 0.90 in under 0.9 times the plain games, and `opening` has more points on never-trained openings than plain. Settings not tuned.

Measures. "Never" counts runs that did not reach 0.90 in 6,000 games. "Points against the perfect player" is the share of points (win 1, draw 0.5, loss 0) that the greedy network gets against the perfect program (random among best moves) from the empty board, 30 games per seat; perfect play draws tic-tac-toe, so 0.5 is perfect there; in three in a row on 3 by 4 the first player wins with perfect play, so the first seat can reach 1.0 and the second seat 0. "Never-trained openings" (part B): in a separate run the first player was never allowed to open in certain slots during 3,200 training games (tic-tac-toe: the four edge squares; 3 by 4: the two right-hand columns); then the network played the perfect program with its first move forced into those slots ("never trained") or into the allowed slots ("trained"), 10 games per slot and seat. Points as above. Means of four seeds.

| Game and rule | Games to 0.90, median (runs never) | Points vs perfect, first seat / second seat | Points on never-trained openings, first / second seat (trained openings in brackets) | Fall of exact score after a second game is learned, no practice (bad = high) |
|---|---|---|---|---|
| tic-tac-toe plain | 5,920 (1 of 4) | 0.50 / 0.38 | 0.31 / 0.17 (0.26 / 0.09) | 0.017 |
| tic-tac-toe `epsdown` | never (4 of 4) | 0.19 / 0.12 | 0.17 / 0.04 (0.08 / 0.03) | 0.001 |
| tic-tac-toe `endfirst` | never (4 of 4) | 0.25 / 0.06 | 0.09 / 0.03 (0.00 / 0.01) | 0.028 |
| tic-tac-toe `pool` | 5,120 (1 of 4) | 0.46 / 0.34 | 0.33 / 0.21 (0.17 / 0.10) | 0.014 |
| tic-tac-toe `opening` | 4,160 (1 of 4) | 0.45 / 0.23 | 0.39 / 0.25 (0.20 / 0.17) | 0.034 |
| 3 by 4 plain | 2,400 (0 of 4) | 0.62 / 0.00 | 0.54 / 0.00 (0.51 / 0.00) | -0.034 (it rose) |
| 3 by 4 `epsdown` | 1,920 (1 of 4) | 0.79 / 0.00 | 0.54 / 0.00 (0.49 / 0.00) | -0.038 |
| 3 by 4 `endfirst` | 3,200 (0 of 4) | 0.66 / 0.00 | 0.66 / 0.00 (0.64 / 0.00) | -0.033 |
| 3 by 4 `pool` | 1,760 (0 of 4) | 0.63 / 0.00 | 0.56 / 0.00 (0.49 / 0.00) | -0.037 |
| 3 by 4 `opening` | 1,600 (0 of 4) | 0.72 / 0.00 | 0.69 / 0.00 (0.53 / 0.00) | -0.030 |

(The fall column for 3 by 4 is negative because learning tic-tac-toe afterwards raised the exact score on 3 by 4 a little; the number is a change in exact score between the moment 0.90 was reached and after the other game was learned.)

What I found. (1) A falling exploration rate and starting from the end made tic-tac-toe much worse (never 0.90 in 4 of 4), probably because tic-tac-toe positions from the end all have forced results and the opening play, which matters most, is then seen too rarely; this is a guess, not tested. On 3 by 4 `epsdown` was faster in 3 of 4 runs (1,920) but not reliably (one run never finished). (2) Random opening plies: fastest on 3 by 4 (1,600 against 2,400 games), fastest median on tic-tac-toe (4,160 against 5,920), and the most points on never-trained openings in both games (0.39 against 0.31 and 0.69 against 0.54 as first player). The second seat is weaker with it in tic-tac-toe (0.23 against 0.38 against the perfect player), so it is not a free gain. (3) The pool changed nothing in speed or strength within the spread of runs (4 seeds). (4) No rule changed how much a second game erases (0.00 to 0.03 of exact score in tic-tac-toe; a rise on 3 by 4). The verdict calculator says refuted because `epsdown` and `endfirst` were not faster; the third clause (opening has more points on never-trained openings, 0.32 against 0.26) held.

### exp-163 (designed: the same rules at a larger scale, four in a row on 4 by 4). Verdict: refuted by a tie

Because exp-162 was already seen, the record says so. Rules: plain, `opening`, `pool`, `openpool` (both); six seeds (13630 to 13635); cap 12,000 games to 0.90; second game three in a row on 4 by 4; part B 6,400 games with first moves restricted to the two left-hand columns.

| Rule | Games to 0.90, median (runs that never reached it in 12,000 games) | Points vs perfect, first / second seat (mean of six) | Points on never-trained openings (first / second seat) | Exact score after three in a row is learned, no practice (own best at that time in brackets) |
|---|---|---|---|---|
| plain | never in 3 of 6 (of the three that did: 4,800; 7,040; 8,640) | 0.32 / 0.31 | 0.26 / 0.33 | 0.828 (0.879) |
| `opening` | 7,040 (0 of 6; 5,120 to 8,960) | 0.26 / 0.38 | 0.18 / 0.38 | 0.856 (0.903) |
| `pool` | 8,480 (1 of 6) | 0.27 / 0.38 | 0.25 / 0.38 | 0.844 (0.900) |
| `openpool` | 7,040 (1 of 6) | 0.27 / 0.31 | 0.24 / 0.43 | 0.851 (0.902) |

What I found. Random opening plies made the large game reach 0.90 in all six runs where plain self-play did so in three (the median of the plain arm is "never", so the calculator's first clause is trivially supported, and I read it as "more runs finish", not "faster among the finishers": the three plain finishers were as fast as the `opening` runs). On never-trained openings the two arms have the same mean points (0.275 against 0.275) so the second clause is a tie and counted as refuted; the opening rule did not help there at this scale. Against the perfect player, 0.26 to 0.38 points is poor in every arm: a network at 0.90 exact score still loses most games against a perfect player from the start (the exact score is averaged over all positions, most of which a game from the start never visits). So "0.90 exact score" and "strong against a perfect player" are different qualities, and I did not find a rule that made the second large.

## The short list of patterns that held (to apply to any adversarial skill)

Each line says how sure I am. All are tested only on small connect-k games; "held" means in the direction stated, over at least 4 runs per arm.

1. **Learn in order small to large, but do not stop revisiting.** A fixed order forgot the early games in every run; revisits at growing intervals (4, 8, 16 blocks) cut the largest fall by about three times and let the network hold all four in 3 of 4 runs. The price is about twice the games of separate networks. Quite sure of the direction (8 runs across two designs with the chooser); not sure it is the best schedule (not tuned).
2. **Keep opening variety in the training games.** Random first plies helped speed (3 by 4: 1,600 against 2,400 games; four in a row: 6 of 6 runs finish against 3 of 6) and strength on first moves never trained in the two smallest games, though not on the largest. Fairly sure it helps speed; unsure for resilience.
3. **Do not weaken the opponent on a schedule, and do not start only from the end.** Both made tic-tac-toe worse in 4 of 4 runs. Sure for tic-tac-toe; unknown whether a better-set schedule would help.
4. **An opponent pool of older copies was neutral at this size.** No gain in speed or strength within the spread of runs.
5. **Measure strength by play against a perfect player as well as by the exact score.** They differ: networks at 0.90 exact score score 0.26 to 0.38 points against the perfect player on the biggest game. Sure.
6. **A simple game helps a related game, probably.** Three in a row on 3 by 4 reached 0.90 in 320 games after tic-tac-toe against 2,400 from nothing (no control; lead only).
7. **Teaching the true parts first does not pay yet.** 150,000 showings reached 0.91 right on the two parts and cost more than the whole game from nothing. Teaching them cheaper (curvature method) is the open lead.

## The tables above are the results. What I did not do

Checkers (steps 1 to 4 of the brief used the time and the core). A world-model score; a control for the forward help of tic-tac-toe on three in a row; more than 6 seeds; a test of whether the spaced gaps should be longer or shorter.

## The rule of no outside hands (the ten questions of section 0)

1. Task named only by input neurons: yes for the board; no for the game's identity, which the program uses to pick the game and its moves (the program lists the legal moves and builds each afterstate). An outside hand.
2. Answer neurons chosen by the network: **no**. The program asks the network for the value of every afterstate and plays the best one; the part outputs are read as two fixed neurons. Outside hand: the move choice; what would remove it is a policy output over cells chosen by the network (finding Q4's method).
3. Switched-off neurons: none.
4. Changes while learning are written rules with compute counted: partly. The self-play, the exploration rule, the pool, the opening plies and the revisit schedule are written rules that run by themselves; the scoring of all four games every block (exp-160) is not counted in the compute and is not needed by the spaced schedule itself.
5. Settings same for all tasks and fixed in advance: yes (batch 32, learning rate 0.002 falling to 0.05 of it, exploration rate 0.7; the rule settings of exp-162 were chosen before any result).
6. The learner decides for itself when a task is learned: **no**. The stop (0.90) comes from the exact yardstick, an outside scorer. What would remove it: a stop from the network's own error on its recent games.
7. Ordinary framework code: yes (PyTorch). Saved and loaded with standard tools: not done.
8. After loading, answers with nothing attached: not tested.
9. Savings shown in seconds: **no**. Games, exposures and counted multiplications and additions only; seconds per run are in each file but ran with other jobs on the core.
10. Separate networks have the same rules: yes, the same network, learner and cap.

Other outside hands declared: the order small to large and the choice of the games (mine); the revisit gaps; the choice of the part tasks; the perfect-player program and the exact yardstick (used only to measure, except as the stop signal above).

## The rule that tasks must be true

Every target is the exact result of the game (win 1, draw 0, or the best value of the other side's reply), and every part answer is exact (the round-twelve functions, tested then). No false answers were taught anywhere in this round; no throw-away control with false answers was run.

## How sure I am

- Sure: the fixed order forgets (4 of 4 runs); revisits cut the fall; separate networks are faster in games; the parts cost more than they save as I teach them (4 of 4 seeds for each variant).
- Fairly sure: random opening plies help the speed (two games and a larger one, 8 + 6 runs per arm, but "never" outcomes carry much of it).
- Not sure: strength on never-trained openings (differences of 0.05 to 0.15 points with 10 games per cell and 4 seeds; the larger game shows none); the pool (neutral only at this size); the spaced gaps; why `epsdown` and `endfirst` hurt tic-tac-toe (a guess).
- The measures against the perfect player are noisy (30 games per seat per run); read them as the direction only.
- One coding error was found and fixed before any kept result: in the first version of `advlib.py` a game could move twice in one step; every result here is from the fixed code. The seed 13699 smoke runs were discarded.
- exp-160 was run while two other jobs shared core 7, so the seconds in its files are not comparable between runs; games, exposures and counted compute are unaffected.

## The command that would show me wrong (under 10 minutes, other seeds, scratch folder, cleans up)

I claim random opening plies reach 0.90 in fewer games than plain self-play on three in a row on 3 by 4 (1,600 against 2,400, median of four). If plain self-play is as fast or faster on other seeds, the claim is wrong. About 2 minutes:

```
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/adversarial && for s in 13690 13691 13692; do for r in base opening; do OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 7 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run162.py $s d43k3 $r $KIROCREW_SCRATCH/adv162check | cut -c1-60; done; done; rm -rf $KIROCREW_SCRATCH/adv162check
```

## Ideas logged

Four ideas in the idea log (agent `adversarial`): opening variety plus a stop rule the network sets itself; teach the two parts with curvature steps; spaced gaps tuned by search; a control for the simple-game forward help.
