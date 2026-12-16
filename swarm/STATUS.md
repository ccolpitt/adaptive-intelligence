# Status of the swarm

*Written by the coordinator. For the live picture at no cost, run
`python swarm/status.py` from the repository root.*

**Last updated:** 2026-12-12, 23:20 UTC. **Round four is finished: seven
agents, 20:42 to 23:07 UTC, none failed, about 261 credits. Round five
started at 23:20 UTC and is due by about 01:50 UTC** (`swarm/ROUND5.md`). For explanations in full
sentences, read the wiki: `wiki/Home.md` and `wiki/Findings.md`.

## Round four in seven sentences

1. **One set of outputs can serve every task**, if the task multiplies each
   hidden neuron by a number from -1 to +1.
2. **A network answered tasks it was never trained on**, at 83% to 86%, when
   tasks were described by an instruction built from shared parts.
3. **Open weights beat freezing when the network cannot grow**, and lose
   when it can.
4. **Later tasks on the ladder really run on earlier neurons**, and letting
   hidden neurons read hidden neurons halved the network. Compute is still
   2.4 to 2.7 times that of separate networks, because every task reads
   every old neuron.
5. **A vector at every neuron, in its simplest form, did not help** growth
   or protection, though the record it keeps is accurate.
6. **A small game first gives Connect Four an early head start that fades**;
   two networks trained from nothing now match the champion on a fair test.
7. **The Connect Four policy plays as well from a picture of the board as
   from symbols**, after a small reader is trained on about 300 pictures.

The formal system now expresses Adam and five other optimisers exactly as
PyTorch computes them.

## Round five: who is doing what

| Agent | Question | Cores |
|---|---|---|
| `combine` | The round-four pieces as one learner: shared outputs, signed gate, open weights with mixed lessons, fixed size | 3 |
| `ladder` | The 16-task ladder with shared outputs and each task touching only the neurons it needs; can it cost less than separate networks | 4 |
| `instructions` | Mastery of a skill from instructions: larger skills, learned structure, and neuron vectors as keys | 11 |
| `core` | One shared network implementation with activation per neuron, delays, the signed gate and cross-entropy | 12 |
| `brackets` | A multiplying connection on the calculator and bracket tasks: the first test of attention-like routing | 0 |
| `games` | Two games on one network with mixed lessons, three runs; tic-tac-toe as a first game | 1, 2, 9, 10 |
| `perception` | A reader that finds the board before reading it; a seeing curriculum done properly; digits | 8 |

## Round ten (started 21:22 UTC 13 Dec, due about 23:55 UTC)

Started on the project owner's instructions after reading the results;
rules in `swarm/ROUND10.md`. Three experiment agents: `growshared`
e538170b7e8fb3ff (core 0), `growprune` 7d6d91a56e5d593e (core 1),
`transfer` c39b8821c1e66898 (cores 5, 6, 7, 13, 14, 15). Six writers
rewriting `wiki/Findings.md` to the specification in
`swarm/agents/findings-rewrite/SPEC.md`: `fw1` 128a774905864022, `fw2`
e7c62153ee6bbb3f, `fw3` bdd19c700efc1f3f, `fw4` f24d96e5254e4a1d, `fw5`
731393a8e9cd13a2, `fw6` 96d7c51e266cbfd3.

**Round ten findings so far (updated 23:00 UTC 13 Dec).** All six
writers finished and `wiki/Findings.md` was replaced by the rewritten
page. Two of the three experiments have reported.

1. **Growing the shared network is not enough, but a quick test of
   whether to share brought it level** (agent `growshared`, finding O1).
   Learning compute ratio (cost of teaching the shared learner divided by
   the cost of teaching separate networks; below 1 is good) on the four
   bracket tasks: 2.64 for one grown shared network; 0.98 for groups that
   a new task joins only if it already answers well there (coordinator's
   repeat: 2.45 and 0.89).
2. **The grow-then-remove policy, taken apart** (agent `growprune`,
   finding O2). It reached the smallest possible network on 360 of 360
   new runs on small tasks. A new neuron should be lined up with the
   remaining error; removals must be tested after retraining. Not yet
   shown on tasks that need several neurons.

3. **Transfer between games, settled** (agent `transfer`, finding O3). A
   network that has learned one small game scores 0.92 to 0.97 on a
   second game before playing it, and reaches an exact score of 0.95 in
   320 to 640 games against 5,920 from nothing, when the two games share
   the rule for winning. A control with random winners gave no gain.
   When the winning rule changes (three in a row to four) nothing carries
   over. Coordinator's repeat agreed.

**Round ten is closed** (23:13 UTC 13 Dec). About 242 credits.

**Round eleven** started at 23:20 UTC 13 Dec, due about 01:50 UTC 14 Dec.
It is the last before a recap with the owner; rules in
`swarm/ROUND11.md`. `selfpaced` 643df11886a5e6b8 (core 0), `growrules`
562707f3f5f1aaf7 (1), `kinds` 3a99ee15609cb5fb (2), `experts`
71f89d563906c86e (3), `joinsmall` 615afb2b37766e3d (4), `linelength`
dc100ed47d3978ee (5, 6), `nohands` bdb004b22e579e7d (7), `taskbank`
3e3493e88cbb16a0 (8), `clarity` 6560683f33552f71 (none), `sources`
dbeee87ecd9ecbd0 (none).

Round eleven, reported so far (times are UTC, 13 Dec; writers at 23:36):

- `clarity` (31.8 credits): eleven wiki pages rewritten, dated 20261213,
  terms explained in place. Coordinator read Home, checked table numbers
  against `wiki/Findings.md`, fixed one stale range. Open items in
  `swarm/agents/clarity/note.md`.
- `sources` (26.4 credits): `docs/related-work-draft.md`, 138 papers
  opened, 21 not checked. Coordinator opened four references; all match.
  Findings K3, E1, C2, K5, M5 are known in the literature in some form;
  five results are "possibly new, at small scale". Fourteen claims to
  reword in `swarm/agents/sources/note.md`.
- `joinsmall` (26.8 credits; reported 23:45 UTC): groups with a join
  test, no warm-up for a joined task, cost 0.85 and 0.88 times separate
  grown networks on the four bracket tasks (below 1 on 20 of 20 runs);
  coordinator's repeat on seeds 2100 to 2109 gave 0.87, 10 of 10. Reading
  part of a group is dearer (1.01 to 1.29; repeat 1.14). Ladder 0.95.
  Unrelated tasks 1.01 to 1.06 with no joins. Routing by task name is a
  table outside the network. Finding P1.
- `selfpaced` (33.5 credits; reported 23:50 UTC): one learner with five
  rules (choose, test, practise slipped, grow, give up). Ladder at 40
  neurons: 2.91 bn multiply-adds against 4.11 and 3.76 for laid-out
  practice, 2.71 for the round-six chooser. 16 unrelated operations:
  learning compute ratio 0.58 (laid-out practice on the same network
  1.54 to 1.80). Coordinator's repeat on seeds 3300 to 3304: 0.68, 0.59,
  1.56, grown ladder against grown separate networks 1.12. Answering
  3.34 times on the ladder. Finding P2.
- `experts` (11.6 credits; reported 23:53 UTC): gates computed by 16
  controller neurons from the instruction (no outside table). 128 hidden
  neurons: 24 of 24 tasks right, 8.2 neurons open per task (6%), overlap
  0.16 same skill against 0.017, 2.35 tasks per used neuron. Answering
  compute ratio 1.13 (1.29 with the switches), memory ratio 3.0.
  Held-back tasks 0.70 against 0.75 for the nearest-instruction copy.
  Coordinator's repeat on seed 400: 8.1 open, 1.14 and 1.29; pilot on
  seeds 311 and 312: 24 right, 8.6 open. Finding P3.
- `taskbank` (33.8 credits; reported 00:13 UTC 14 Dec): bank grown from
  61 tasks in 12 skills to 130 in 24; 69 tasks build on another with the
  relation checked on every question (77 edges, chains to 6 steps). Page
  `wiki/The task bank.md`, generator
  `growing_networks/work/taskbank/bank.py`, check `check_bank.py`
  (coordinator ran it: all seven checks pass; own count agrees; `add3`
  learned by a plain PyTorch network). Map copied to
  `wiki/images/task_bank_map.png`. No experiment on the new bank yet.
- `nohands` (39.0 credits; reported 00:26 UTC 14 Dec): audit of 85
  findings on Part 1 of the rule: 37 met, 20 broken, 25 grey, 3 cannot
  tell (`swarm/agents/nohands/audit.md`). No earlier compute figure was
  timed. One PyTorch program (`growing_networks/work/nohands/onenet.py`):
  J4 kept on 7 of 10 runs; brackets all right on 10 of 10 but 2.1 times
  in seconds and 8.8 by formula; L5 not reproduced (0 of 10 with a gate
  cost). Coordinator's repeat on seeds 400 to 402: all right, 5.9, 8.6,
  6.2 by formula. Ten-question check added to `wiki/Formal
  definitions.md` section 0. Nine grey areas need the owner. Finding P4.
- `kinds` (36.1 credits; reported 01:01 UTC 14 Dec): nine kinds on nine
  tasks. Four kinds (adding, product, softmax group, maximum) are within
  a quarter of the smallest known network on eight of nine tasks; an
  input-wise hard gate covers comparisons. Growth rule with the four-kind
  menu: 44 connections per answer against 63 for adding only, 54 of 54
  runs learned; nine-kind menu 84 of 90. A charge per kind (0.5, 3, 10)
  did not reduce kinds. Six bundles made networks larger. Fewer seeds
  than registered (4 to 6). Coordinator's repeat on seeds 9700 to 9703:
  pointer 1.00 against 0.00, largest-of-four 18 against 55 connections.
  Finding P5.
- `growrules` (32.6 credits; reported 01:20 UTC 14 Dec): grow-then-remove
  ends at the smallest known size with product neurons on the calculator
  (4), bracket task 1 (3) and bracket task 2 (8), 10 of 10 runs each;
  adding neurons fail on bracket task 2. Held-back sums 0.71 with decay
  0.03 and a long wait; calculator and bracket tasks memorised (0.00 to
  0.30). Full retraining in removal costs 42 times growing. Coordinator's
  repeat: sizes 3 of 3 on seeds 9800 to 9802; held-back sums 0.67 on
  seeds 9900 to 9905 (0.67 with decay 0.01 too). Finding P6.
- `linelength` (30.5 credits; reported 01:20 UTC 14 Dec): no design
  carried three in a row to four (0.81 to 0.84 before playing; random
  play 0.769; aim 0.90). Networks ignore the length input. Four in a row
  helps three (0.90 in 320 games against 1,920 to 3,200). Coordinator's
  repeat on seed 31: 0.830 against 0.771. 346 tests pass; games code
  (`swarm/games` at `23be0c5`) brought into `research`. Finding P7.

**Round eleven is closed** (01:40 UTC 14 Dec). Ten agents, none failed,
about 302 credits. Findings P1 to P7, the task bank, eleven rewritten
wiki pages and a related-work draft. **Nothing is started after this
round until the owner has talked with the coordinator.** The recap for
that talk is `docs/20261214-recap.md`.

**The owner's rulings of 15 Dec** are in `swarm/ROUND12.md` and
`wiki/Formal definitions.md` (sections 0, 0a, 2, 2a). Branch `research`
was merged into `main` on 16 Dec.

**Round twelve** started 00:10 UTC 16 Dec, due about 02:40 UTC; rules in
`swarm/ROUND12.md`. `exposures` 529211b8bf44e606 (core 0), `durable`
30c9c8bdd40e7ed4 (1), `stepping` ca6dafb32ef5507e (2), `qualities`
1ac1e2104790b15f (3), `oneprogram` 005f56b0998ee54d (4), `frequency`
13c089f81eb1321b (5), `games` be446a02a038891a (6, 7; working copy
`.worktrees/games`, experiments from exp-140), `outputs`
b467b774c344e522 (8), `terms` 308f141acc0dce58 (none), `report`
0a70c38dc52e04d0 (none). Round twelve, reported so far (times are UTC, 16 Dec):

- `terms` (25.3 credits; 00:19): 556 divergences found, 547 fixed in 17
  documents; table "One name for each thing" (43 terms) at the top of
  `wiki/Glossary.md`. Coordinator read every word swap in
  `wiki/Findings.md` (63 swaps, no number changed; 92 findings, links
  whole), fixed five clashing symbols in `wiki/Formal definitions.md`
  (its own, from 15 Dec) and the task bank page generator.
- `report` (16.0 credits; 00:17): 22 marked corrections to
  `docs/findings-report-draft.md` (8 "the agent was wrong", 14 "an
  assumption does not hold"); list in `swarm/agents/report/changes.md`.
  Coordinator reworded one (random tables are arbitrary, not false).
- `stepping` (25.9 credits; 00:34): two-arm test on 70 links of the task
  bank, 51 measurable, 12 starts each, 17 children re-run on 40 new
  starts. Median ratio of exposures, parent first over nothing first:
  1.11 (unrelated first: 1.07); 10 links below 0.8, 17 above 1.25;
  durability 0.41 / 0.42 / 0.42. Best: `or3`->`or4` 0.33, `max3`->`max4`
  0.52, `two_steps`->`three_steps` 0.68. 33 of 51 children memorised.
  Coordinator's repeat on seeds 12270 to 12279: 0.25, 0.42, 0.69; `add3`
  1.00, `B2` 1.01. Finding Q1.
- `durable` (19.9 credits; 00:41): re-showing learned tasks cuts slips
  on the ladder from 88 (practise only slipped) to 19.5 (every 25 steps)
  and 36 (doubling intervals); durability of the first 8 tasks 0.79 to
  0.90; 30 extra steps give 0.97 at 10 to 100 times the cost per
  exposure; no tests and no practice leaves 4 of 16 tasks right. Of the
  hand-set numbers only step size and stall window move compute; testing
  every 12 steps halves slips. Coordinator's repeat on seeds 12190 to
  12194: slips 91, 21, 58, 34, 79; control 3 of 16 right; compute of the
  re-showing arms 0.86 to 1.00 times (agent: 1.08 to 1.15). Finding Q2.
- `oneprogram` (32.2 credits; 00:49): one PyTorch module and loop with
  the quick test, the self-paced rules and gates from an instruction
  (the task's sentence), shared answer neurons, save and load identical;
  nine of ten rule questions met. Every task learned on 10 of 10 runs
  (brackets, ladder, counting chain). Learning compute ratio in seconds
  1.4 / 2.5 / 2.0; by formula 3.9 / 20 / 6.4; memory 2.4 / 6.1 / 2.3;
  durability 0.47 after the ladder. Coordinator's repeat on seeds 12460
  to 12462 (ladder): all learned, reload identical, 2.3 to 3.2 in
  seconds. Finding Q3.
- `outputs` (14.8 credits; 00:47): four output channels with "answering
  here" neurons and an evaluator that knows only acceptable forms. All
  11 taught tasks learned on 4 of 6 runs (10 of 11 on the others); 46.5
  showings per question against 60.5 with the channel fixed; untaught
  tasks get an acceptable form on 0.80 of questions (0.42 with the words
  blanked), values about 0.3 right. Coordinator's repeat on seeds 12780
  to 12782: 11, 11, 10 learned. Finding Q4; definitions added as section
  2b of `wiki/Formal definitions.md`.
- `exposures` (27.6 credits; 01:28): Levenberg-Marquardt with a squared
  hinge loss cuts showings of each question from 20 / 417 / 1,683 (easy,
  middle, hard; Adam) to 3 / 24 / 33 on 30 bank tasks, all learned;
  compute saving only about 2.5 times on hard tasks; held-back accuracy
  no better; sums never learned from a part of the questions.
  Coordinator's repeat on seeds 12096 to 12098: 3 / 27 / 41 against 20 /
  362 / 855. Finding Q5; counting rule added to
  `wiki/Formal definitions.md` section 2.
- `frequency` (19.2 credits; 01:27): cost to answer one question on a
  128-neuron gated network is level from 2 to 32 tasks (66, 61, 58, 62
  multiplications; separate about 50); 64 tasks not all learned; grown
  to 256 neurons the gates do not close (cost 1,441). Frequency rules
  cut expected cost by 6% and 3%. Coordinator's repeat on seed 12595:
  64, 66, 52, 63. Finding Q6. Line parked behind learning cost and
  memory, by the owner's ruling of 16 Dec.

- `qualities` (42.9 credits; 01:50): measuring kit for the six qualities
  and the world-model score (169 of 170 known-answer checks). 1,200 runs:
  rank correlation of world-model excess with breadth -0.07, 0.02, 0.14,
  -0.07 inside the four task sets; forcing the quantity as a second
  output raises the score 0.16 to 0.72 and nothing else; grown networks'
  forward help is capacity (shuffled-first 0.59 against true-first
  0.43); grown with weight decay has the best held-back accuracy and the
  worst durability. Coordinator's repeat on seeds 12395 to 12399: score
  0.75 against 0.20, breadth no higher. Finding Q7; section 2a amended.
- `games` (44.3 credits; 02:00): champion with no search against perfect
  player looking 6 moves: 0.524 of points (tie); 8 moves: 0.448 (loses);
  with 200 positions of search 0.716 and 0.659. Parts first on four in a
  row: 6,960 game positions against 105,600, but 310,100 in all;
  durability unchanged. Four games in one network: chooser 36,480 games
  against 14,400 for separate networks, 2 of 4 runs unfinished. Used
  `pkill -f` once on its own script (against the rules; no harm).
  Coordinator's repeat on seed 12695: 4,544 against 168,646. 348 tests
  pass; `swarm/games` at `7f2283d` brought into `research`. Finding Q8.

**Round twelve is closed** (02:10 UTC 16 Dec). Ten agents, none failed,
about 269 credits. Findings Q1 to Q8.

**Round thirteen** started 02:14 UTC 16 Dec, due about 04:45 UTC; rules
in `swarm/ROUND13.md`. `searchrules` d61b163fb2431d56 (core 0),
`deepshallow` f5f3c4ee65b69ebf (1), `callon` 15e23b0c6feac5be (2),
`embeddings` 3fbddbd0f0140093 (3), `channels` 60c4e0c85126ab98 (4),
`lookahead` 926d4f40648e1fc1 (5, 6; `.worktrees/games`, exp-150+),
`adversarial` 60ff569d46457ae1 (7; `.worktrees/games`, exp-160+),
`hardware` 6e4587e00e4f0b7d (8), `recheck` 5cf4799bc28f9de2 (9),
`sources` 9c15ae9db4b6b22c (none). Pushing to `main` is blocked for the
coordinator by the policy rule `git-publish-push-protected-branch-name`;
local `main` follows `research`, and the owner pushes it.

Round thirteen, reported so far (times are UTC, 16 Dec):

- `sources` (23.7 credits; 02:25): `swarm/agents/sources/round13.md`
  (convictions 3, 4, 5 for and against; world models; verdicts on Q1 to
  Q8, all "known in some form"; ten things to try; six claims to
  reword) and topics 12 to 17 in `docs/related-work-draft.md`. Most
  sources read at abstract level; *A Thousand Brains* not opened.
  Coordinator opened four references (Kotte 2026, Wu 2020, Vafa 2024,
  Abbe 2023): all match.
- `hardware` (13.8 credits; 02:31): on one core, gathering open neurons
  ties dense at width 128 (0.99) and pays from about 256 (0.41 at 512,
  0.11 at 4,096 with 5% open); the Q3 program answers 1.9 times slower
  as coded than masked dense, 0.46 times when compacted per task; gate
  matrix is 43% of stored numbers; curvature step 2,746 times an Adam
  step (96 in sample form); batched shared network 6.6 times faster
  than 16 small ones. Graphics-processor figures are estimates.
  Coordinator's check on seed 13895: 0.99, 0.11, 0.49, 1.75. Finding R1.
- `callon` (31.9 credits; 02:56): blocks per task, a new block reads
  earlier answers (variant S) or earlier hidden neurons too (R); earlier
  blocks locked. Same 51 links as Q1, with unrelated-task and
  random-block controls: A informs B on 13 links (S), 6 (R), against 5
  in Q1; hurt on 2 (S) against 17; learning compute ratio 1.10 (S), 1.52
  (R); held-back accuracy unchanged; chains no better than controls.
  Coordinator's check on seeds 13282 to 13293: parent beats both
  controls on 8 of 9 links. Finding R2.
- `embeddings` (32.5 credits; 03:22, about 20 minutes over time): one
  network with learned vectors for symbols and answers, 37 bank tasks
  simple-first, 30 starts. Order score of number vectors 0.55 (tied
  0.64, frozen -0.02); order only when tasks need it (0.04 for "same",
  0.76 for "less"). Learned vectors do not cut showings; instruction
  closeness against forward help -0.13 and -0.16; shared against
  separate: showings 2.1 times, memory 1.6 times, all runs at the
  256-neuron cap. Coordinator's check on seeds 13380 to 13384: 0.55,
  0.64, -0.20. Finding R3.
- `recheck` (29.5 credits; 03:28): six findings rebuilt in the Q3
  program. K1 and L4 do not hold (learning compute ratio 1.3 to 1.65 in
  seconds, 6.7 to 66 by formula, below 1 on 0 of 90 runs; memory ratio
  1.6 to 2.1). K3, E1, C2, M2 hold in part. All labelled "assumption
  does not hold". Coordinator's repeat on seeds 13795 to 13799: 6.8 to
  10.7 by formula, 1.23 to 1.63 in seconds, memory 1.5 to 1.85. Finding
  R4; convictions table and Home milestone table corrected.
- `channels` (28.3 credits; 03:31): three channels (number, yes-or-no,
  nine option slots) plus three answering neurons, 14 output neurons;
  37 tasks: every taught question on an acceptable channel in 10 of 10
  runs, all tasks right in 9 of 10; one number neuron for everything
  gives 24% against 84% on held-back three-in-a-row positions; reward
  on form leaves no task on a wrong channel in 44 runs (reward on right:
  8 of 44). Coordinator's repeat on seeds 13480 to 13489: 0 of 10
  against 2 of 10. Finding R5; amendments added to section 2b.
- `lookahead` (38.2 credits; 03:32): ENDED WITH A PROGRESS REPORT, no
  handoff; its run `run155.py` was still going on core 6. Champion, no
  search, against perfect players looking 2/4/6/8/10 moves: 0.636,
  0.618, 0.524, 0.448, 0.427. To be resumed with `spawn_continue` once
  the round's other agents have reported; code is uncommitted in
  `.worktrees/games/growing_networks/work/lookahead/` (copied to
  `growing_networks/work/lookahead/` on `research`, without the compiled
  library).
- `deepshallow` (26.3 credits; 03:44): 27 rules, 2,340 runs. No rule
  the network follows by itself gives "deep" (held-back accuracy and
  durability both 0.25 above the commonest answer) in more than 7% of
  runs. Grown with weight decay: rule learned in 82%, durability -0.14.
  Answer range plus lock: deep in 60% (70% with related tasks
  together); fails on `lit_less` and `B2`. Coordinator's check on seeds
  13193 to 13197: 10 of 10 deep against 1 of 10 and 0 of 10. Finding R6.
- `adversarial` (20.4 credits; 03:43): spaced revisits hold four games
  at 0.90 on 3 of 4 runs (fixed order 0 of 4) but need 32,480 games
  against 16,960 for separate networks; interleaving 1 of 4; random
  opening plies help (1,600 against 2,400 games; 6 of 6 against 3 of 6
  on four in a row); falling exploration and end-backward hurt.
  Coordinator's check on seeds 13693 to 13696: opening faster on 4 of
  4. Code copied to `growing_networks/work/adversarial/`. Finding R7.
- `searchrules` (19.8 credits; 03:49): evolutionary search over 20 rule
  parts on 50 starts; on 20 unseen starts the best found rule uses 0.40
  (ladder) and 0.52 (bank) times the hand rule's exposures, keeps 0.96
  and 0.86 of first-phase questions against 0.90 and 0.78, at 1.24
  times the compute and about 165 neurons against 61 to 92; wins 20 of
  20. With neurons charged: 0.83 to 0.92. Found rules rehearse every
  learned task every 25 steps. Coordinator's check on seeds 13940 to
  13949: 0.43 and 0.59; wins 9 of 10 and 10 of 10. Finding R8.

- `lookahead`, finished after `spawn_continue` (12.6 more credits;
  04:19): champion with no search is level at about 6.6 single moves;
  takes an immediate win on 47% of rarely met positions; copying every
  preference of a 12-ply search made play worse; learning only proven
  wins and losses gave 0.502 to 0.543 of points against the 8-ply
  player (champion 0.448); a next-board head gave nothing. Coordinator's
  check on the other half of the openings: champion 0.474, trained nets
  0.493 to 0.522. Finding R9.

**Round thirteen is closed** (04:25 UTC 16 Dec). Ten agents, none
failed, about 290 credits. Findings R1 to R9. 348 game tests pass; the
`adversarial` and `lookahead` code is on `research` and committed on
`swarm/games`. **Round fourteen** is scheduled by a one-shot job
(2780ce1d) for 06:00 UTC on 17 Dec (22:00 Pacific on 16 Dec); its plan
is `swarm/ROUND14-plan.md`.

The owner's rulings of 16 Dec (09:10 UTC) are recorded (catch-up page,
09:30 UTC entry): Connect Four mastery is parity with the perfect
player looking 8 single moves ahead; separate output channels by
meaning are allowed, not required; the evaluator expects an output
type or set of types, never a neuron; locking is a comparison arm
only. Section 2b of `wiki/Formal definitions.md` is rewritten; in the
round fourteen plan `kindsense` became `protocol`. Nothing waits for
the owner.

The owner's directions of 16 Dec (01:00 UTC) are in the catch-up page:
five convictions, "informs" against "builds on", order of what to
optimise, ideas i360 to i371. Round thirteen starts when `qualities` and
`games` have reported. A one-shot job (2780ce1d) starts round fourteen
at 06:00 UTC on 17 Dec.

## Round nine findings

Round nine started at 19:52 UTC with six agents (identifiers further down
this page). All six have reported, and the coordinator repeated one main
result of each from random starts the agent had not used.

1. **Draft documents** (agent `writeup`): a findings report for sharing
   (`docs/findings-report-draft.md`) and a draft of the next vision
   (`docs/vision-draft-rev4.md`). Drafts for the owner to edit.
2. **Attention over the recent symbols** (agent `attend`). Trained on
   two-number sums, the network answered no three-number sums it was never
   shown, with or without attention (0.07; guessing scores 0.09). Shown one
   three-number sum in eight, the network with attention answered 0.37 of
   the rest against 0.14 without (coordinator's rerun: 0.41 against 0.13).
   Attention cost 3.0 times the compute on these short sentences, and a
   growth rule did not choose it. Finding N1.

3. **Switches with a cost do not make the reuse-or-not choice** (agent
   `gatedreuse`). A new task read old neurons through hard gates (switches
   that are exactly on or off), with a cost for each gate left on. A small
   cost gave 0.69 times separate networks on nested tasks and 1.95 on
   unrelated ones; a large cost gave 2.14 and 1.00. No cost was below 1 on
   both (coordinator's rerun agrees). Testing whether old neurons help
   costs about as much as learning a small task from nothing. Finding N2.
4. **One growth rule choosing among four kinds of part** (agent `parts`).
   Told nothing about the task, it chose the softmax group for the
   selection task (0.98 of unseen questions right) and product neurons for
   the calculator, as people had by hand. On shape and colour it chose
   product neurons, which fit fastest by taking a shortcut, and answered
   0.53 of unseen pairs against 0.91 for plain neurons (coordinator's
   rerun: 0.56 against 0.80). Finding N3.

5. **A changeable copy of old neurons, and a second correction to the
   milestone** (agent `copyadapt`). Giving each new bracket task its own
   copy of the old neurons, free to change, with the originals locked,
   learned B3 in 160 steps against 475 for a separate network, with old
   tasks untouched and no practice needed. But it cost 10 times the
   compute and 7.4 times the memory. More important: this agent's separate
   networks were grown from small with a warm-up, which makes them about
   half the cost of the fixed-size ones used before. Against them the
   open-weights recipe behind the milestone costs 2.0 times as much on B1
   to B4 (coordinator's rerun: 2.55). The saving in steps holds; the
   saving in compute does not, against the cheapest separate networks.
   Finding N4.

6. **A first model of a world** (agent `world`). A network of about 10
   hidden neurons learned to predict a ball on a line that bounces and can
   be pushed. A learner that plans inside that prediction solved "bring
   the ball to a position and stop it" after 150 moves in the real world,
   against 2,660 for trial and error (coordinator's rerun: 100 against
   3,120). New goals in the same world needed almost no further moves. It
   used about nineteen thousand times more arithmetic. Finding N5.

**Round nine is closed** (21:25 UTC 13 Dec). Six agents, about 248
credits. No round ten has been started: the last 24 hours stand at about
1,390 credits against the cap of 1,500, and the owner is back.

## Round eight findings

Round eight started at 17:55 UTC with seven agents: `decide`
1fe3ca34286d0977 (core 0), `scaling` da1a7d8304a9a239 (1), `deepladder`
81d37d14ae490343 (2), `squeeze` 2f5ce6fabadf4f62 (3), `stream`
174f3f3fe07cb89c (4), `hearing` 348b1e1401d4fc04 (5), `binding`
9b1497835d0fdadf (6, 7). Its rules are in `swarm/ROUND8.md`.

1. **One network learns the arithmetic language one symbol at a time**
   (agent `stream`). A window of the last 4 symbols learned every sentence
   at 1.14 times the compute of fixed positions (coordinator's rerun: 1.00).
   Memory kept in hidden neurons cost 5.4 to 6.5 times. A window of 3 and
   no memory both failed. A growth rule added delayed connections where
   needed. Held-back sums are still not answered unless the network is
   squeezed. Finding M1.

2. **Growing from one neuron with weight decay, and stopping at the first
   fit, makes a network answer far more unseen questions** (agent
   `squeeze`). Held-back sums: 0.35 to 0.46 with 2 to 3 hidden neurons,
   against 0.03 to 0.05 for a 20-neuron network (coordinator's rerun: 0.28
   against 0.02). Comparisons: 0.92 against 0.77. It is the growing that
   does it; squeezing a large network does nothing. On the calculator and
   the pointer task nothing helped: no rule was within reach of the parts.
   Finding M2.

3. **A first ladder of hearing tasks, joined to number** (agent `hearing`).
   Five first rungs need 50 to 400 clips each. Counting 1 to 7 beeps is
   99.4% exact from 300 clips, and a count never shown is given 99.9% of
   the time. "Which clip is faster" works at 97.9% with no labelled pairs,
   through the "less" task on numbers. For the first time, easier tasks
   first made a harder one quicker: counting took 200 steps after the
   rungs against 550 from nothing (coordinator's rerun: 200 against 300 to
   500), though teaching the rungs cost more than it saved. Finding M3.

4. **The whole-ladder milestone, corrected** (agent `deepladder`). With
   adding neurons on both sides and the shared network tuned more widely,
   one network costs 0.68 times 16 separate networks, below 1 on 30 of 30
   runs (coordinator's 20 seeds: 0.62, 20 of 20). But if the separate
   networks may use product neurons they get as cheap as the one network:
   0.95 (coordinator: 1.01, below 1 on 10 of 20). Product neurons did not
   help the shared network. Sharing saves a third for a given kind of
   neuron; it has not beaten the best separate networks. Finding M4.
5. **A hard gate finds for itself which inputs to ignore** (agent
   `binding`). With a cost on open gates, the shape output closed its
   colour inputs and named 82.8% of never-shown shape-and-colour pairs,
   against 0.2% for a plain network and 88.5% for the separation a person
   designed (coordinator's rerun: 83 to 87%). Soft gates, squeezing and a
   penalty did not work. Two unseen pairs in one picture: 96 to 99.5%.
   Finding M5.

6. **Three ways of adding a task each win on one kind of task, and no
   rule yet picks between them** (agent `decide`). Fresh, protected
   neurons keep unrelated tasks at about the cost of separate networks,
   flat from 2 to 16 tasks, with no lessons. Reading the frozen answers of
   old tasks costs 0.18 times separate networks on a chain of nested tasks
   (coordinator's rerun: 0.18) and 1.2 to 3 times on unrelated ones. A
   short trial could not tell the two kinds of task apart. Finding M6.
7. **Why open weights do not scale to unrelated tasks** (agent
   `scaling`). Old tasks slip again and again: about 8 times in the fourth
   stage, about 100 in the sixteenth. Mixing a pool of old questions into
   every step and growing the network cut the bill at 16 tasks from 57 to
   13 times separate networks (coordinator's rerun: 59 to 13), and it is
   still rising. Finding M7.

**Round eight is closed** (19:50 UTC 13 Dec). Seven agents, about 250
credits.

**Round nine** started at 19:52 UTC 13 Dec with six agents, due about
22:25 UTC; its rules are in `swarm/ROUND9.md`: `gatedreuse`
665b12d4fe42199a (core 0), `copyadapt` 3cb9488372576a71 (1), `parts`
df174169bb0d55ba (2), `attend` 090f37720e1704e9 (3), `world`
a0384779b94b51f8 (4), `writeup` 7410ca6aa0a20f89 (no core).

## Round seven findings

Round seven started at 15:50 UTC with seven agents: `ladder16`
aa1734f37de05bde (core 0), `unrelated` 75cfa0d201246f12 (1), `router`
b7980165dc60c404 (2), `products` 46ef3e1d18945521 (3), `language`
8435d56fb8c13e9e (4), `games` e4e0788973e0efab (5, 6, 7, 13, 14, 15),
`perception` 5471306c0586dfcf (11, 12). All seven have reported, and the
coordinator repeated one headline of each on other seeds.

1. **A small language of arithmetic is learned by memorising, and costs 5
   to 10 times separate networks** (agent `language`). Five kinds of
   sentence on one network with shared symbol vectors. With room (20 hidden
   neurons) it answers no held-back sum (0.04). Squeezed to 4 hidden
   neurons with weight decay it answers 0.42. One case of carry-over held
   up: "subtract" after "add" answers 0.38 of held-back sentences against
   0.08 from nothing (coordinator's rerun: 0.34 against 0.06). Finding L1.

2. **Two layers of product neurons learn the large bracket tasks with half
   the neurons** (agent `products`): 8, 10 and 6 hidden neurons on B2, B3
   and B4 against 16, 24 and 16 for adding only (coordinator's rerun: 8
   product neurons learn B2 on 10 of 10 runs, 8 adding neurons on 0 of 10).
   A growth rule scored on loss fall per unit of work now chooses product
   neurons by itself. A softmax group is chosen by a rule only when the
   rule is scored on held-back questions. Finding L2.
3. **A count never shown can be given, and a shape-and-colour pair never
   shown can be named** (agent `perception`). With the answer as one
   number, a held-back count of 6 is exact 75.7% of the time, against 2.2%
   with one output per count. A never-shown pair is named 87% of the time
   once the shape reader is given the picture with colour removed, against
   8% before (coordinator's rerun: 89% against 2.5%). Finding L3.

4. **The one-network milestone is reached on the whole task ladder,
   narrowly** (agent `ladder16`). All 16 tasks on one network of 64 hidden
   neurons cost a median 0.79 times the compute of 16 separately tuned
   networks (0.90 on ten more seeds; coordinator's twenty seeds: 0.86,
   below 1 on 16 of 20). Every task right in every run; 0.35 times the
   stored weights. Order, room and shared answer neurons are what pay: a
   random order costs 2.24 times, half the neurons 3.83 times. Finding L4.

5. **A task can switch off 96% of a shared network before anything is
   computed, but compute per question stays at 1.2 times separate
   networks** (agent `router`). On 24 harder tasks in three skills, each
   task keeps about 9 of 256 neurons, with every task right. That is about
   as many as it needs alone, so nothing is saved (coordinator's reruns:
   1.09 and 1.17 times). Regions now follow skills (3.9% overlap within a
   skill against 0.6% across). Sparse is not the same as shared.
   Finding L5.

6. **One network pays only when each task contains the one before it**
   (agent `unrelated`). Nested bracket tasks: 0.83 times four separate
   networks (coordinator's rerun: 0.79). Different operations on the same
   two numbers: 2.3 times at 2 tasks, 4.7 at 4, 13 at 8 and 49 at 16. Four
   different skills: 8.8 times. The cost of keeping old tasks right grows
   faster than the number of tasks. This is the main open problem.
   Finding L6.
7. **Connect Four: still cannot tell designs apart** (agent `games`). With
   four runs each, a random draw for 4 moves scored a median 0.180 against
   0.115 for 12 moves and 0.111 for the whole game, a gap that luck gives
   one time in ten, and it is gone at 6,000 games. Connect Four sweeps are
   paused. Finding L7.

**Round seven is closed** (17:55 UTC 13 Dec). Seven agents, about 224
credits.

## Round six findings (closed 15:45 UTC 13 Dec)

Three of the seven agents have reported. Four were cut off by a machine
restart and have been started again.

1. **The one-network milestone is reached on the four bracket tasks**
   (agent `milestone`). One network taught B1, B2, B3, B4 in turn, with
   weights left open, used 0.71 times the compute of four separate
   networks, with every task right on every question (coordinator's rerun
   on other seeds: 0.73). The coordinator then gave each side its own best
   learning rate: the ratio is 0.85, below 1 on 7 of 10 runs, and 0.78 with
   lessons only on tasks that have slipped. So it holds, by a smaller
   margin. Easy-to-hard order is what pays; it is reuse and not a warm
   start. Finding K1.
2. **Symbols take on the meaning of numbers** (agent `streams`). Shown as
   symbols, the number tasks needed no new hidden neurons after being
   learned as numbers. The learned vectors of the digit symbols line up in
   order of value for tasks that need order (0.97 for "less", 0.81 for
   "add") and not for "equal". Symbols alone cannot answer a sum never
   seen; symbols fitted onto a network that knows numbers answer about
   half. Finding K2.

3. **A learner that picks its own next task learns the task ladder with
   less work than the fixed order** (agent `chooser`): 3.06 against 4.21
   thousand million operations (coordinator's rerun: 3.01 against 4.04).
   Most of the saving comes from not training tasks already learned. The
   coordinator then measured the milestone on the whole ladder with this
   learner: one network of 72 hidden neurons costs 1.03 times 16 separate
   networks, so about even, and not yet below 1. Finding K3.

4. **With neurons that can be silent, each task fires about 8% of a shared
   network** (agent `sparse`): ReLU neurons, a hard gate per task and a
   small penalty on activity together, against 99% for tanh. All 32 tasks
   kept on 10 of 10 runs (coordinator's rerun: 6 to 10% firing, all kept).
   Watching which neurons fire now picks out a task's neurons better than a
   stored vector or a gradient probe (0.97 against 0.88 and 0.87). Compute
   per question is still 1.1 to 1.8 times separate networks, and regions
   did not follow skills. Finding K4.

5. **A neuron that multiplies two sums halves the network** (agent
   `pointer`). On the pointer task with 8 items it needs 4 hidden neurons
   against 8 for adding only; on the calculator 4 against 8; on B1 3 against
   6 (coordinator's reruns on other seeds agree). A network given both kinds
   keeps only the multiplying ones, on 60 of 60 runs. A hand-built softmax
   group answered held-back pairings at 1.00. It failed on B2, and a growth
   rule chose it only a third of the time. Finding K5.

6. **Counting from pictures joins the number tasks with no new labels**
   (agent `perception`). A reader that counts lines, placed in front of a
   part that knows "less" on numbers, answered "which picture has more
   lines" 93.5% right with no labelled pairs. Counting itself needs many
   pictures (92% exact from 3,000; coordinator's rerun 93%). A number given
   as a number, lines, dots or a digit sets partly the same hidden neurons
   going (49% against a chance of 14%). Easier seeing tasks first did not
   help, for the third round running. Finding K6.
7. **No Connect Four design choice could be told apart at 3,000 games**
   (agent `games`). Four runs of the same design scored 0.077 to 0.219, and
   all eight changed designs fell inside that range, including random draws
   for the whole game. The standard curves now exist
   (`wiki/images/c4_round6_curves.png`). Finding K7.

**Round six is closed** (15:45 UTC 13 Dec). About 180 credits, less than
planned because four agents were cut off and restarted with shorter briefs.

**The machine restarted at 03:27 UTC on 13 December** (it does so every
Sunday at that time). Four agents were cut off about 90 minutes in:
`sparse`, `pointer`, `games`, `perception`. Their files survived. They were
started again at 14:27 UTC with the note `swarm/RESTART-13DEC.md` and 100
minutes each: `sparse` 2679448ea12493fe (core 1), `pointer`
4230e6f567b37055 (4), `games` 27dc7638d187ac9f (5, 6, 7, 13, 14, 15),
`perception` 7c263b82a4afd1ff (2, 3).

## Round five findings

All seven agents have reported. The coordinator repeated one headline of each on other seeds.

1. **The shared network is now version 0.3** (agent `core`). It has an
   activation function per neuron, delayed connections, the gate,
   cross-entropy and counts of compute and memory. The round-four results
   were repeated on it: the gate from -1 to +1 learns eight tasks on one
   shared output on 10 of 10 runs, the gate from 0 to 1 on 0 of 10. The
   coordinator reran this on other seeds (10 of 10, 0 of 10, and 2 of 10 for
   the task added as inputs) and ran all 162 tests, which pass. Finding J1.
2. **A stored node vector is no better than recomputing it** (coordinator's
   check, asked for by the project owner). Just watching which neurons are
   active is close to a coin toss in the small tanh networks. Finding J2.
3. **The Connect Four champion fires sparsely and is oversized**
   (coordinator's check, asked for by the project owner). 12.6% of units
   fire on a position; a network nine times smaller plays as well.
   Finding J3.

4. **One shared answer neuron keeps every task, at a high compute cost**
   (agent `combine`). With a gate from -1 to +1, open weights and mixed
   lessons at a fixed size, all 32 tasks taught one after another were kept
   on 10 of 10 runs (coordinator's rerun on other seeds: 5 of 5). Without
   mixed lessons 1 task of 32 is kept. Memory is 0.4 times that of 32
   separate networks. Training compute is 10 to 40 times. So the one-network
   milestone is not reached here. Finding J4.

5. **A gate set by the operators did not make the bracket tasks cheaper**
   (agent `brackets`). The smallest network that learns every question is
   the same size with and without the gate on the calculator task and B1,
   larger with it on B2 (20 hidden neurons against 16), and one size step
   smaller on B3 at the same compute. The coordinator's rerun on other seeds
   gave the same sizes for B1 and B2. Left free to choose, the network did
   not pick the operators as gates. Finding J5.

6. **A skill can be mastered from instructions: 0.99 on tasks never
   trained** (agent `instructions`). With 114 of 144 four-input logic tasks
   trained, the 30 held-back tasks are answered at 0.99, and 81 to 95% of
   them are right on every question (coordinator's rerun on other seeds:
   0.977 to 0.989). Two things failed. The network could not learn the
   structure of the instruction for itself; a person had to write it. And
   node vectors used as keys did no better than a plain gate. Finding J6.

7. **The task ladder still costs more than separate networks: 1.6 times
   at best** (agent `ladder`). Letting each task keep only the 8 earlier
   neurons it relies on most brought compute from 2.22 to 1.61 times that of
   16 separate networks; no run was below 1 (coordinator's rerun on other
   seeds: 1.91). The cause is now known: the three large bracket tasks are
   99% of the compute and take about 8,000 training steps each with or
   without earlier neurons. Reuse saves neurons (30 against 57), not steps.
   Cross-entropy alone cut the climb from 99 hidden neurons to 30.
   Finding J7.

8. **One network holds a small game while learning Connect Four, but that
   slowed Connect Four** (agent `games`). Mixed lessons kept the small game
   at 0.97 (it fell to 0.80 to 0.83 without them). Connect Four then scored
   0.256 at 4,000 games against 0.423 from random weights, behind on all
   three runs. Counting the small-game games played first, the head start is
   not a saving: 5,200 to 6,000 games to reach 0.20 against 1,600 to 2,200.
   All 338 tests pass. Finding J8.

9. **A reader that first finds the board reads it anywhere, and a seeing
   skill was joined to a symbol skill with no new labels** (agent
   `perception`). 98.7% of boards read correctly from 100 pictures. A digit
   reader in front of a part that knows "equal" and "less" on symbols got
   98.4% of pictured pairs right with no labelled pairs. A curriculum of
   four easy patch tasks again did not make board reading cheaper (35 to 46%
   of boards against 52% from nothing). Noise and lighting break the
   reader. Finding J9.

**Round five is closed** (01:50 UTC 13 Dec). Seven agents, about 262
credits. Round six started at about 02:00 UTC; its rules are in
`swarm/ROUND6.md`. The long Connect Four run `head` was paused at 54,000
games to free three cores; it had been flat since about 32,000 games.

**Round six agents** (started 01:57 UTC 13 Dec, due about 04:30 UTC):
`milestone` 58059c9b84f3dd44 (core 0), `sparse` 46981d8e6a561820 (1),
`streams` 6b3d6f4124962536 (2), `chooser` 539d4f4242fcde43 (3), `pointer`
47b09048e48cb371 (4), `games` a395b37c384a601d (5, 6, 7, 13, 14, 15),
`perception` 2bd70c7483286a88 (11, 12).

**Decisions taken from the project owner's message of 13 Dec.**

- Recurrent and delayed connections are added only for a task that cannot
  be done without remembering earlier inputs. They are not a default.
- "Ladder" alone now means the task ladder. The Connect Four yardstick is
  the "solver ladder".
- "Steering" is retired in favour of "gate".
- Games needed to reach a set score becomes a headline number for Connect
  Four.
- **The one-network milestone is named.** Teaching N skills to one network
  with less work than N separate networks, all tasks kept, is the milestone
  the growing-networks stream reports against every round. Present figure:
  2.4 to 2.7 times the compute of separate networks, so not reached.

## Round four findings

### The formal system (`language`, experiments `l020` to `l022`)

What was done and why. The person asked for the formal language to be made
mathematical and consistent, and for proof that it can express the
optimisers people actually use. The agent brought the language to version
0.5 against `wiki/Formal definitions.md`.

- **All six optimisers match PyTorch to about fifteen digits.** Gradient
  descent, momentum, RMSProp, Adam, AdamW and sign descent are each written
  as a strategy file. After 100 steps from the same starting weights, the
  largest difference from PyTorch's own optimiser was below 0.00000000000001.
  *Rechecked by the coordinator on three fresh random seeds, same result.*
  Nothing had to be added to the language to say them.
- **Work is now counted as compute and memory.** Example: 100 steps on the
  task "same" cost 29,700 operations and 15 stored numbers with gradient
  descent, and 56,700 operations and 45 stored numbers with Adam. So Adam
  costs 2.35 times as much work per step here. Whether it pays for itself
  by needing fewer steps is a question for each experiment.
- **Places and regions in the network can be named in a rule.** Three rules
  use them. Freezing everything that feeds the output of a task just
  learned kept that task's answers identical, digit for digit, on 3 of 3
  runs.
- **A connection with a delay gives the network memory.** A new task, "is
  this input the same as the one before?", was learned on 10 of 10 runs by
  a network with one delayed connection. Without the delay the network gets
  at most half the answers right, which is guessing. A first design with
  three middle nodes learned it on only 4 of 10 runs.
- **A neuron's activation function can be set by a rule.** This and the
  delay live in an extension of the network, not yet in the shared core.
- **Twelve corrections to the definitions page**, all applied. The main one:
  compute must include the arithmetic of the weight update, or Adam looks as
  cheap as plain gradient descent.
- *Not done:* cross-entropy inside the interpreter (it still uses squared
  error); the optimisers were not tried on the bracket tasks.

### A vector at every node (`vectors`, experiments `v001` to `v006`)

What was done and why. The person proposed that every node should carry a
vector saying what the node is for, and that this should guide where the
network grows and what it protects. The agent built the simplest form: one
number per task at each hidden node, a running average of how much the node
contributed while that task was trained. It costs nothing extra to collect.
It then tested whether using that record improves anything. Two sets of 32
tasks were used: random five-input truth tables, and a set drawn from three
skills on six inputs. Ten runs each.

**The verdict so far: the record is accurate, but using it did not improve
anything in this first, simple form.**

| Question | Result |
|---|---|
| Does the free record agree with the expensive test (switch a node off)? | **Yes.** It ranks nodes almost the same way: agreement 0.84 to 0.92, and it tells nodes that matter from nodes that do not with 0.94 to 0.98 accuracy |
| Does wiring a new node by its vector beat wiring it blindly? | **No.** 23 hidden nodes against 24 on random tasks, 16 against 14 on the skills set. Reading the inputs only was cheapest |
| Does protecting by vector beat freezing? | **No, but it comes close.** Freezing keeps 32 of 32 tasks. The strongest vector protection keeps 23 (random) and 30 (skills), with no fewer nodes |
| Do regions form? | **Barely.** Nodes lean toward one skill only slightly more than chance (0.53 to 0.56 against 0.48). Tasks of the same skill do get more similar vectors |
| Do gates (a node switched on or off by its vector) protect old tasks? | **No, in this form.** At best 18.5 of 32 tasks kept. Without a push toward "off", no node ever switched off |

*Rechecked by the coordinator on three fresh seeds, skills set:* nothing
protected kept 7, 9 and 4 of 32 tasks; freezing kept 32, 32 and 32;
vector protection kept 28, 30 and 31.

**Two things in the numbers worth noticing.**
- With nothing protected the network used 5 or 6 hidden nodes where freezing
  used 13 to 17, and its average accuracy over all tasks was still 0.87 to
  0.90. So open weights lose a few questions on most tasks, not whole
  tasks, and use a third of the nodes. This experiment never went back to
  repair a task. The agent `open-weights` is testing exactly that.
- Vector protection lost only one to four tasks out of 32, each by one or
  two questions (average accuracy above 0.998).

**Why this is "not supported yet" and not "refuted".** No task was ever
reviewed. The vectors were plain lists with one entry per task, not learned
vectors in which similar tasks sit close. Protection was per node, not per
connection. And training stopped the instant every answer was right, which
leaves no margin for anything to move.

### One set of outputs for every task (`shared-io`, experiments `s001` to `s011`)

What was done and why. The person pointed out that giving every task its
own answer node cannot scale: people learn unlimited skills with a fixed set
of muscles. The agent built networks with **one** answer node shared by
every task, and compared ways of telling the network which task is meant.
Ten runs of each.

- **One shared answer node can serve many tasks, if the task can flip the
  sign of a hidden node.** *Rechecked by the coordinator on ten new runs,
  same result.* Eight logic tasks on a network with four hidden nodes:

  | How the network is told the task | Runs that learned all 8 tasks |
  |---|---|
  | The task multiplies each hidden node by a number from -1 to +1 | 10 of 10 |
  | A separate answer node per task (the old way) | 9 of 10 |
  | The task as extra inputs | 4 of 10 |
  | The task multiplies each hidden node by a number from 0 to 1 | 0 of 10 |

  A multiplier that cannot go negative fails, because one hidden node has to
  mean "same" for one task and "different" for another.
- **It is cheap.** At 16 tasks the signed multiplier cost 1.2 times the work
  of an answer node per task. The other ways cost 1.8 to 2.9 times.
- **It scales better than one-for-one.** Going from 8 to 40 tasks needed two
  to three times the hidden nodes, not five times.
- **Two skills and a number output also worked.** Eight logic tasks and
  eight number-comparison tasks shared one yes-or-no node. Six number tasks
  shared one seven-node number output.
- **First measurement of mastery of a skill on tasks never trained on.**
  When the task is described by a structured instruction (which basic
  function, which inputs are negated), the network answered 6 held-back
  combinations it had never been trained on, with **no extra training**, at
  83% to 86% accuracy. Guessing the commonest answer scores 35%, and copying
  the nearest trained task scores 62%. Accuracy rose with the number of
  combinations trained: 65%, 80%, 82%, 86% for 6, 12, 18 and 26.
- **A free label per task does not transfer.** When each task has its own
  learned label with no structure, a held-back task could not be picked up
  from half its questions (52%, which is chance). The instruction has to
  say something about the task.
- **Multiplying does not protect old tasks by itself.** Tasks taught one
  after another with nothing frozen: 3.1 of 8 kept, the same as with an
  answer node per task.
- *Limits:* each logic task has only 4 or 8 questions, so "all questions
  right" is a weak test at this size. Mastery is not complete: 2.7 of the 6
  held-back tasks were answered fully right. Related number tasks did not
  share nodes more than unrelated ones.

### Open weights against freezing (`open-weights`, experiments `ow001` to `ow007`)

What was done and why. Freezing means that once a task is learned, the
hidden nodes it depends on are fixed for ever. The person expects that
leaving weights open and reviewing old tasks will do better, and asked for
the evidence to decide. The agent taught one network 8, 16 and 32 tasks one
after another, each task a full truth table on five true-or-false inputs,
ten runs of each arm, with the new work measure.

**The answer depends on whether the network is allowed to grow.**

Thirty-two random tasks, medians of ten runs. "Work" is relative to
freezing, lower is better.

| Setting | Arm | Runs that kept all 32 | Hidden nodes | Work |
|---|---|---|---|---|
| May grow | Freeze | 10 of 10 | 21 | 1.00 |
| May grow | Open, lessons mix in the 2 weakest old tasks | 10 of 10 | 15.5 | 1.70 |
| May grow | Open, all tasks re-taught together every 8 tasks | 10 of 10 | 14 | 3.89 |
| May grow | All tasks together from the start | 10 of 10 | 11 | 3.14 |
| Size fixed at 11 | Freeze | 0 of 10 (20.5 of 32 kept) | 11 | 1.00 |
| Size fixed at 11 | Open, lessons mix in the 2 weakest old tasks | 10 of 10 | 11 | 0.88 |

- **While there is room to grow, freezing is cheaper.** Every arm keeps
  every task. Open weights reach a smaller network (15 hidden nodes against
  21) but cost 1.7 times the work, because every step passes the error
  back through every old node and old tasks must be tested.
- **At a fixed size, open weights win.** Freezing never forgets, but it
  runs out of room and cannot learn the late tasks. Open weights with mixed
  lessons kept all 32 on 10 of 10 runs, for less work.
  *Rechecked by the coordinator on three new seeds:* freezing kept 22, 25
  and 21 of 32; open weights kept 32, 32 and 20. So it held on two of three,
  and failed on one.
- **The best timetable** mixes into every step the old tasks with the
  lowest accuracy, and tests old tasks every 5 to 10 steps. Testing rarely
  is a trap: a slipped task goes unnoticed, learning stalls, and the growth
  rule keeps adding nodes (174 hidden nodes against 21).
- **Do old tasks come to use newer neurons?** The person's multiplication
  question. Only when all tasks are re-taught together now and then: 84% of
  old tasks then lean on at least one newer node, and the network ends with
  14 hidden nodes against 20. With review or mixed lessons alone, old tasks
  stay where they were.
- *Limits:* the agent's own small network code, five inputs, one step size.
  The same pattern held for related tasks and when hidden nodes may read
  hidden nodes.

**What it means.** The person's concern is a network with finite room and
an endless stream of skills. That is the fixed-size case, and there the
evidence favours open weights. Freezing is the cheaper choice only while the
network can keep growing.

### Reuse on the ladder, and why the climb cost more (`ladder`, experiments `l001-ladder-reuse-cost-deep` to `l005`)

What was done and why. In round three one network learned 16 tasks in
order and kept them all, but it cost 5.7 times the work of 16 separate
networks, and the big bracket tasks got no faster. The person asked whether
later tasks really use earlier neurons, why it cost more, and when learning
in sequence starts to pay. The agent re-ran the climb on ten new seeds and
took it apart.

- **Later tasks do use earlier neurons, heavily up to the first bracket
  task and less after.** "Depends on" means that switching the neuron off
  makes at least one question wrong.

  | Task | Earlier neurons it depends on | Share of its computation spent in them |
  |---|---|---|
  | different | 1 | 60% |
  | add | 5 | 57% |
  | calculator | 7 | 32% |
  | first bracket task | 16 of 19 | 69% |
  | second bracket task | 16 | 22% |
  | third bracket task | 47 | 27% |
  | fourth bracket task | 56 | 23% |

  This agrees with the coordinator's earlier check. For the three big
  bracket tasks about three quarters of the work is in the task's own new
  neurons, which is why reuse did not make them faster.
- **About half of the "5.7 times" was the old way of counting work.** Ratio
  of the climb's work to 16 separate networks:

  | How work is counted | Ratio |
  |---|---|
  | Round three's count: every connection, every question | 5.6 |
  | Only connections that carry a signal, backward pass included | 3.7 |
  | And only the path of the task being asked | 2.7 |
  | And with unneeded earlier neurons switched off | 1.6 |

  So the climb still costs 2.7 times the compute under the new measure,
  though it uses 220 hidden neurons where separate networks use 322. The
  cost comes from each new task's answer neurons being connected to, and
  trained against, 150 or more old neurons at every step.
- **There is no break-even point yet.** The climb is cheaper than learning
  alone only for four tasks ("not", "and", "different" and the first
  bracket task, which costs 0.16 times as much). The running total is about
  level up to the second bracket task and then climbs to 2.7 times.
- **Letting hidden neurons read hidden neurons halved the neurons the
  brackets need.** The three big bracket tasks added 83 new neurons against
  199, and the whole network ended at 99 hidden neurons against 219, with
  all 16 tasks still exactly right on 7 of 7 runs. The third and fourth
  bracket tasks now take fewer steps in the climb than alone. This is the
  coordinator's prediction from the theory notes, confirmed on nodes and
  steps. **But compute did not fall** (2.4 times against 2.6), because every
  old neuron is still read at every step.
- **Reading only the 12 most useful earlier neurons helped much less** (150
  bracket neurons against 199). The agent's prediction for that rule was
  refuted.
- **Tidying up afterwards does not rescue the cost**: removing unneeded
  connections cut only 6% of them. All 16 tasks stayed right under the
  protected scorer, which round three had not checked.
- *Limits:* squared-error loss, to match round three. The hidden-reads-
  hidden result is from 7 runs and the pruning result from 3. The
  coordinator did not repeat the long runs.

**What it means.** Reuse is real. The cost problem is not reuse failing, it
is that every task reads every old neuron. The next step is for a new task
to connect to only the few old neurons it needs.

### A small game first, then Connect Four (`games`, experiments `exp-060`, `exp-061`)

What was done and why. The person asked for a network that first learns a
simpler game and then reuses those neurons for Connect Four, and then for
one network trained on both games in turns. The agent built one network
whose every weight is shared between a small game (three in a row on a 4 by
4 board with falling pieces) and Connect Four. It trained with the
search-trained recipe, using 50 positions of search per move to fit the
time. Three runs started from the small game and three from random weights.

- **The small game gives an early head start, and it fades.** Connect Four
  games needed to reach a score on the yardstick, for the three runs:

  | Score reached | From random weights | Small game first |
  |---|---|---|
  | 0.10 | 800, 1,000, 800 | 400, 400, 600 |
  | 0.20 | 1,600, 2,200, 1,600 | 1,200, 600, 1,200 |
  | 0.30 | 2,400, not reached, 2,400 | 2,200, not reached, 2,000 |

  Earlier on 3 of 3 runs at 0.10 and 0.20. By 2,400 games the runs from
  random weights were level or ahead on all three (0.351, 0.295, 0.399
  against 0.312, 0.292, 0.378). *The coordinator re-ran the analysis from
  the recorded runs and got the same table.*
- **It roughly breaks even.** The 3,000 small-game games cost about as much
  compute as 1,400 to 1,800 Connect Four games, which is about what they
  saved on the way to 0.20.
- **Connect Four training erodes the small game.** Its exact score (share
  of all 23,930 positions where the move keeps the best result) fell from
  0.92 to 0.94 down to about 0.80. A network that never saw the small game
  scores 0.77 to 0.79 after Connect Four training alone, and a random player
  0.71. So Connect Four by itself teaches some of the small game, and most
  of what the small game added on top was lost.
- **Both games in turns:** 50 small-game games per 200 Connect Four games
  kept Connect Four level (0.259 against 0.244) and held the small game at
  0.833, against about 0.90 for a network trained only on those small-game
  games. One run only. The agent's prediction of 0.85 was refuted.
- **The two long runs from round three are level with the champion on a
  fair test.** On the 120 fresh openings with no search: 0.610 and 0.609,
  against the champion's 0.600. Keeping the true result in positions where
  the move matters: 72.0% and 72.7%, against 74.9%.
- The run still going (`head`) has now played 44,200 games. Its last three
  cycles average 0.672 and its best single cycle is 0.729.
- *Limits:* search of 50 positions instead of 200; runs capped at 2,400
  Connect Four games; the small game reached 0.92 to 0.94, not the 0.95
  planned; tic-tac-toe as a first rung was not done. 338 tests pass on the
  branch `swarm/games`.

### The Connect Four policy playing from a picture (`perception`, experiments `exp-070` to `exp-074`)

What was done and why. Every task so far was handed to the network as clean
symbols. The person wants one model to take in different representations of
the same situation, starting as simply as possible. The agent drew Connect
Four positions as small pictures (6 pixels per cell, shifted by up to 2
pixels, with pixel noise) and trained a small reader, 7,891 weights, to turn
a picture into the symbolic board. The unchanged champion then played from
what the reader saw.

- **From a picture, the champion plays exactly as well as from symbols.**
  It scores 0.705 either way, once the reader has seen about 300 pictures.

  | Pictures the reader was trained on | Whole boards read right | Champion's score |
  |---|---|---|
  | 3 | 32% | 0.062 |
  | 10 | 61% | 0.389 |
  | 30 | 98% | 0.665 |
  | 100 | 99.8% | 0.701 |
  | 300 | 100% | 0.705 |

- **Where it breaks.** A shift of 3 pixels or more, which is half a cell.
  Cells of 4 pixels. Strong noise, brightness or contrast changes. It reads
  cells of 7 to 10 pixels perfectly although it was trained only on 6.
- **Learning to play straight from the picture is far worse.** A new body
  trained to copy the champion's moves from pictures scored 0.018 with 300
  pictures and 0.202 with 10,000. Reading first and then playing needs far
  fewer pictures.
- **Teaching edges and discs first did not help**, in a weak form: 77% of
  boards right against 84% from nothing, at 10 pictures. The two small
  tasks themselves were only learned to 93% and 96%, so this is not yet a
  fair test of the idea.
- *Limits:* three runs per setting; one run per size for the direct route.
  Not repeated by the coordinator.

**Changes since round three.**
- A network trained from random weights reached about the champion's level
  in roughly ten hours (0.618 and 0.661 against the champion run's 0.620).
  One of the two runs (`par`) was paused at 20:30 UTC to free cores; the
  other (`head`) continues.
- PPO finished: 0.408 and 0.315 after four core-hours, against 0.280 for
  the search-trained recipe. The earlier "did not help" was wrong.
- A check by the coordinator shows later ladder tasks really run on
  neurons built for earlier ones ("add" falls from 100% to 0% right when
  cut off from them).
- All Connect Four branches are merged into one (`swarm/games`, 333 tests
  pass) and its code is now on the main working branch, `research`.
- Weights and raw run folders are no longer in git. A clean branch,
  `research`, replaces `two-research-streams`, whose history held them.
  **It has not reached GitHub: pushing needs a sign-in on this machine.**

| Round | When (UTC) | Agents | Credits |
|---|---|---|---|
| One | 00:44 to 03:00 | 7 | about 288 |
| Two | 03:05 to 05:10 | 5 | about 248 |
| Three | 10:28 to 12:46 | 7 | about 247 |

(Clock times in earlier versions of this page were the coordinator's
estimates and were off by up to 15 minutes. These are from the message board.)

---

## Where things stand after three rounds

**The aim:** scalable rules that give one network many skills, with nodes
shared between skills, and Connect Four mastered from nothing.

**What is now known**

1. **Shared nodes grow far more slowly than skills.** Thirty-two skills on
   one network end with 15 to 19 hidden nodes when taught in sequence with
   sharing, against 66 with one skill per node. Taught all together: 9.
2. **The first wall is down.** The growth rule used to stick with one
   question wrong. The cause was the training error, whose pull fades when an
   answer is confidently wrong. With a pull that does not fade, the stuck
   tasks are mastered on 120 of 120 runs, with no extra nodes.
3. **One network climbed all 16 rungs of the ladder and kept every one**,
   from "copy" to four-term expressions with brackets. But it stacked more
   than it shared: 4 to 6 times the work of sixteen separate networks, and
   carry-over on one rung only.
4. **Rewarding the least work already pushes a search toward reuse.** Adding
   a reward for shared nodes adds about 15% more sharing.
5. **Learning with no error passed backwards worked on small tasks, and was
   the cheapest method found there.** Untested on anything that needs
   carefully shaped hidden nodes.
6. **One small rule applied at every node scaled** from networks of 8 nodes
   to 16, beating the best rule that looks at the whole network.
7. **Looking is not free.** With tests paid for, going back only to a task
   that has slipped is still the best schedule, if it looks about every 5
   steps and not every step.
8. **First carry-over between games:** tic-tac-toe halved the games needed
   for the next game up. The step to Connect Four could not be measured.
9. **Representation changed results by large factors, every time it was
   varied:** five-fold in tic-tac-toe, seven-fold in the wall fix, 19 nodes
   against 30 for thirty-two skills, and 5 of 5 seeds against 0 of 5 on the
   stones game.
10. **Connect Four from nothing is slow on this machine.** Two runs are at
    about 0.38 after 4,600 to 5,000 games. The old champion needed 44,000
    games for 0.705. PPO reached about 0.07 in an hour of one core, against
    0.11 for the search-trained recipe, and gave no head start.

**The tensions that are now the real questions**

- **Freezing protects and blocks sharing.** Frozen nodes cannot be reshaped
  for a new skill, and a new game learns more slowly on a frozen body than
  from nothing.
- **Together is cheap and small; in sequence is what life is like.** Nine
  nodes against 15 to 19.
- **Sharing nodes is not the same as learning faster.** The ladder climb
  reused nodes and still cost more than starting fresh.
- **What works on tiny tasks did not all hold in a game.** Plain training
  forgot a great deal in games; adding units when stalled failed there.

---

## What is still running (as of 12:50 UTC)

| Run | What | Score so far | How to check or restart |
|---|---|---|---|
| `par` | Connect Four from random weights, usual outputs | 0.382 over the last three cycles, best 0.461, 4,600 games | `swarm/agents/c4-zero/analyze.py`, `resume.sh` |
| `head` | The same with outputs that keep the board's shape | 0.381, best 0.438, 5,000 games | the same |
| Three policy-gradient runs | PPO, to see where it levels off | about 0.04 to 0.10 | `swarm/agents/c4-methods/analyze.py`, `launch.sh` |

These are ordinary processes on this machine. They survived last night
unattended, but they stop if the machine or the agent runtime restarts. Each
resumes from its last finished cycle.

---

## The idea log

`python swarm/ideas.py list` shows it. 101 ideas were logged. After the
coordinator's grooming: 73 open (19 high priority, 29 medium, 25 low), 14
tested, 9 merged into another, 5 dropped as overtaken by a result. Three
themes from the person: one small rule applied everywhere; minimum energy;
grow a small game's network into a larger game's.

---

## Round three findings

Results marked *rechecked* were run again by the coordinator. Everything else
is the agents' own report, each tied to an experiment written down before it
ran.

### Many skills on shared nodes (`growth`, experiments `gr020`, `gr022`, `gr023`)

- **Shared nodes grow far more slowly than skills.** Thirty-two random
  five-input skills, all kept, medians over 10 seeds:

  | Way of teaching | Hidden nodes at 8 / 16 / 32 skills | Work for 32 skills |
  |---|---|---|
  | One skill per node | 16 / 32 / 66 | 120 million |
  | Freeze old skills, new skill reads all nodes | 11 / 16 / 19 | 125 million |
  | The same, with a rethink before adding a node | 9 / 12 / 15 | 380 million |
  | All skills taught together from the start | 6 / 8 / 9 | 36 million |

  Work is connection uses, tests included. Going from 16 to 32 skills,
  one-per-node adds 34 nodes and freeze-and-read adds 3.
- **Teaching skills together is both the smallest and the cheapest.** It is
  the mark to beat, and it is not what we want in the end, because skills
  arrive one after another. The gap between "together" (9 nodes) and "one
  after another" (15 to 19) is the price of learning in sequence.
- **The first wall fell.** *Rechecked.* The growth rule used to stick with
  one question wrong and a flat output. The cause was the training error: its
  pull fades when the output is confidently wrong. With an error whose pull
  does not fade, all 12 random three-input functions are mastered on 120 of
  120 runs with one hidden node (55.8% before, and 6 functions never), and
  four-input parity on 7 of 10, or 10 of 10 with one stuck node restarted now
  and then. No nodes added. This is a choice about how the task is posed to
  the learner, and it mattered more than any growth rule.
- **Representation changed the result.** With true and false shown as 1 and
  0, the same fix works but is about seven times slower, and thirty-two
  skills end at 30 nodes where +1 and -1 end at 19.
- **Sharing is no longer ruinously expensive.** Four skills in three nodes on
  19 of 20 seeds at 5.8 times the work of one skill per node. The trick:
  before adding a node, redraw the hidden strengths and teach all skills so
  far together for a short while. Keeping the old strengths never worked.
  Two of every three such attempts are still wasted.
- **Later skills are cheaper in steps and nodes, not yet in work.** Skills 28
  to 32 take 83 steps against 249 for skills 2 to 4, and need a new node 14%
  of the time against 70% to 100%. But each costs about 1.7 times the work,
  because checking what every old skill depends on takes one pass per old
  skill. That check is the next thing to make cheap.
- *Caveats:* the skills are random truth tables, not related ones; the
  four-input curve flattens partly because sixteen questions limit what any
  set of nodes can express; the stall test was changed this round and round
  two's numbers were not rerun with it.

### Search scored on work, and rules beyond gradient descent (`search`, experiments `s200` to `s203`)

- **A network can learn these tasks with no error passed backwards, and it
  was the cheapest method found.** In the best such strategy a hidden node is
  never trained. When a node is needed, 32 random candidates are drawn and
  the one that best fits the remaining error is kept. Only the connections
  into the output nodes are adjusted, using what is at the two ends of each
  connection. It mastered 0.989 of skills on unseen three-input sequences and
  0.992 on four-input ones, for 6,240 connection uses against 8,510 for the
  best gradient strategy and 9,051 for freeze-and-read. 26 of the 50 best
  strategies overall are of this kind.
  *Read this with care.* The last layer is still adjusted by the error, so
  this is "no backpropagation", not "no error signal". Picking the best of
  many random nodes works on small true-or-false tasks, where a random node
  is often good enough. Whether it holds when a task needs carefully shaped
  hidden nodes (the bracket rungs, games) is untested, and published work on
  this family suggests it will get harder. It exists only in the search
  engine; nobody else's code has reproduced it.
- **One small rule applied at every node scaled up** (the person's theme).
  The rule looks at one node at a time and can freeze, remove, grow or
  recycle it. Found on three-input networks of at most 8 nodes, it mastered
  0.992 of 12 four-input skills on networks of up to 16 nodes, against 0.817
  for the best rule that looks at the whole network, and 0.950 against 0.800
  on five-input skills. It costs about three times the work on small tasks
  and only worked with fixed-size steps in the direction of the pull. Part
  of its lead may come from reading old nodes, which the best whole-network
  rule never does; the two have not been separated.
- **Rewarding work alone already pushes toward reuse; rewarding shared nodes
  adds about 15% more.** With mastery ranked first in both, 78% of the best
  strategies under the work-only score let a new skill read old nodes,
  against 50% of random strategies. Adding a reward for each node that two or
  more skills depend on gave 1.03 shared nodes against 0.89, with the same
  mastery. The agent had predicted 20% more, so that part is recorded as
  refuted.
- **The ranking is now trustworthy.** Screening on one seed and re-scoring on
  four fresh seeds agree at 0.72, against 0.15 in round two.
- **The first wall also falls inside the search**, a second way, found
  independently of `growth`: call a stall sooner (error falling less than 5%
  in 10 steps) and take smaller steps. Either alone does nothing; together
  they master the held-back stuck functions on 5 of 5 seeds. In this engine
  the wall was the error still creeping down, which the old stall test read
  as progress, so the network never grew.
- *Rechecked:* the search engine still matches the earlier engine exactly on
  gradient strategies (0 mismatches). *Not rechecked:* the new strength
  rules and the local rule, which only this engine implements. One
  representation only (+1 and -1). The held-back sets are small.

### One network up the whole ladder (`tasks`, experiments `t014` to `t017`)

- **One network learned all 16 rungs and kept every one**: copy, not, and,
  or, same, different, a three-term expression, equal, less than, one more,
  add, the operator as part of the question, and four bracket rungs. 3 of 3
  seeds, under all three ways of showing numbers. The rule: grow when
  stalled with a lined-up node, freeze every earlier node while new rungs
  read them, and a per-connection step size.
- **But it stacked more than it shared, and it cost more than starting
  fresh each time.** Work was 4 to 6 times that of 16 separate networks.
  Only one rung showed carry-over: the first bracket rung, whose questions
  are a smaller case of the rung before (153 steps against 2,816 alone, no
  new nodes). The later bracket rungs took as long as they do alone and
  added 63 to 205 nodes each. So the ladder is climbed, and the project's
  central claim is not yet shown on it.

  | | One node per value | One node holding the size | Binary digits |
  |---|---|---|---|
  | Rungs kept | 16 of 16 | 16 of 16 | 16 of 16 |
  | Hidden nodes, one network | 216 | 497 | 220 |
  | Hidden nodes, 16 separate networks | 301 | 433 | 285 |
  | Work, one network against separate | 5.7 times | 6.5 times | 5.6 times |

- **Without freezing the climb fails.** Nothing frozen: 8 to 11 rungs kept,
  642 to 953 hidden nodes, 6 to 15 times the work. An old rung slips by two
  or three questions, the rule that should restore it does not converge, and
  growth then inflates the network.
- **The first task with state and actions, and representation decided it.**
  A pile of 1 to 12 stones, take one or two, last stone wins, against a
  perfect opponent, learned from wins and losses only. With the pile shown as
  one node per value, or as binary digits: mastered on 5 of 5 seeds in 20 to
  80 updates. With the pile shown as one node holding its size: 0 of 5 in
  6,000 updates, though the same network learns it when told the right move.
  The same code that carried "equal" to untaught numbers cannot learn this
  game from results alone.
- *Not checked:* these networks were scored by the agent's own code, not by
  the protected scorer. Three seeds per climb. The bracket rungs were trained
  on every question, with none held back.

### Schedules with looking paid for, and what the language can now say (`language`, experiments `l016` to `l019`)

- **Going back only to a task that has slipped is still the best schedule
  once looking costs work, if it looks about every 5 steps.** Six tasks, 40
  paired sequences, work counted with every test included:

  | Schedule | Looks every | Old skills frozen | Tasks mastered | Work |
  |---|---|---|---|---|
  | Go back to a slipped task | 5 steps | no | 0.950 | 178,000 |
  | Go back to a slipped task | 1 step | no | 0.971 | 371,000 |
  | Go back to a slipped task | 25 steps | no | 0.942 | 171,000 |
  | Practise everything every step | never | no | 0.950 | 896,000 |
  | Never go back | never | no | 0.617 | 193,000 |
  | Never go back | never | yes | 0.896 | 147,000 |
  | Go back to a slipped task | 5 steps | yes | 0.912 | 264,000 |

- **Round two understated the cost.** Counting the looks raises the work 1.5
  times at a look every 5 steps and 3.2 times at a look every step.
- **Rule of thumb: look rarely, or freeze and do not look. Never look every
  step.** Looking every step buys 2 points of mastery for twice the work.
- **Freezing and going back pull against each other.** With every hidden
  node frozen, nothing slips, so looking finds nothing and is wasted. And
  freezing costs the best schedule some mastery (0.950 down to 0.912),
  because frozen nodes cannot be shared.
- **The language can now say three things it could not** (design version
  0.4). *Rechecked: all 83 tests pass.*
  - **Memory:** a strategy can keep a number per connection between steps.
    The per-connection step rule that mastered the brackets is now written
    as data, and it masters the 486 bracket questions on 5 of 5 seeds, with
    the protected scorer agreeing.
  - **Local rules:** one small rule per node or connection, applied at every
    place. The checker refuses a rule that reads anything outside its own
    neighbourhood. Gradient descent, momentum, and one rule that uses no
    error signal are written as examples. This is the person's theme, now
    writable.
  - **Schedules inside the interpreter.** All eight schedules from round two
    now run as strategies and agree with the separate code on 97.5% to 100%
    of sequences. The first try agreed on only 57.5%, which exposed a fault
    in the language (a rule could see the network another rule had just
    changed); it is fixed.
- **Still not sayable:** growing and removing nodes as a local rule. That is
  the main gap for the theme.
- **The idea backlog is loaded:** 65 ideas from the eleven handoffs, added
  without merging or ranking, as instructed.
- *Assumed:* a look at six tasks is charged as six separate passes though
  they share inputs, which overstates looking and favours schedules that look
  little. Memory is not charged as work.

### From tic-tac-toe toward Connect Four (`bridge`, experiments `exp-050` to `exp-054`)

- **First carry-over between games: tic-tac-toe made the next game about
  twice as cheap to learn.** The next game is three in a row on a 4 by 4
  board where pieces fall, solved exactly over 23,930 positions. To reach
  0.95 of positions right: a median of 5,760 games starting from the
  tic-tac-toe network's body, against 11,520 from nothing. Faster on 3 of 3
  paired seeds. (The 60,000 games spent on tic-tac-toe first are not counted
  in that.)
- **The step up to Connect Four is not measured.** After about 50,000 games
  every arm scored 0.01 to 0.10 on the solver ladder, which is noise. The
  simple learner used here (learning the value of positions with one move of
  lookahead, on a small network) does not get Connect Four off the ground in
  that budget. This is not evidence for or against carry-over.
- **Nothing was mastered exactly.** The best tic-tac-toe network gets 0.9985
  of positions right: 7 wrong out of 4,520, mostly a missed win.
- **How the board is shown mattered five-fold.** "My pieces, their pieces"
  reached 0.98 on 3 of 3 seeds in about 40,000 games. "Red pieces, yellow
  pieces, and who just moved" reached it on 1 of 3 seeds, in 186,000 games.
- **Which tiny-network rules held in a game:**

  | Rule from the tiny networks | In a game |
  |---|---|
  | Remove what is idle | Held: a third of the head's units removed, score within 0.002, 12 of 12 runs |
  | Freeze what the old game depends on | Held, but the new game then learns slower than from nothing |
  | Go back to the old game only when it slips | Half held: repaired about half the loss, at 15,040 extra games |
  | Plain training forgets little | Did not hold: tic-tac-toe fell from about 0.97 to about 0.85, and to 0.62 to 0.71 after Connect Four |
  | Add a unit when learning stalls | Failed: 0.90 to 0.94 against 0.98 to 0.99 for a fixed size; cause not found |

- *Checked:* the whole existing test suite passes in this agent's working
  copy. *Not checked:* its solvers for the small games, which are its own
  code. Three seeds throughout. On branch `swarm/bridge`.

### Connect Four from random weights (`c4-zero`, experiments `exp-034` to `exp-036`)

- **Two runs from random weights are going and will keep going.** Both play
  three self-play games at a time, with the two exact speed settings on.

  | Run | What differs | Games so far (12:45 UTC) | Score, last three cycles | Best |
  |---|---|---|---|---|
  | `par` | the usual outputs | 4,400 | 0.386 | 0.461 |
  | `head` | outputs that keep the board's shape | 4,800 | 0.346 | 0.438 |

  The score swings by about 0.1 from cycle to cycle, so one cycle means
  little. Neither has reached 0.50. The earlier champion needed about 44,000
  games to reach 0.705. **Mastery from nothing is days of this machine away
  at this rate, not hours.** A guess from the recent slope puts 0.60 at 9 to
  17 hours, and the slope will flatten.
- **A cycle of 200 games now takes 4 to 7 minutes** against 12 to 17 in last
  night's runs. Playing three games at a time roughly halves the time per
  cycle and learns about 0.03 less per game over 18 cycles, level by the
  end. One seed, so not settled.
- **Outputs that keep the board's shape: no gain in score** (+0.006 against
  a bar of +0.09) and about 30% faster per cycle. One seed.
- **Random opening moves, verdict recorded: inconclusive.** 0.409 against
  0.378 on the ladder (bar +0.06). On positions from random play it took an
  available win more often (+0.156) and blocked a forced loss more often
  (+0.093).
- **A proposal for what mastery should mean**
  (`swarm/agents/c4-zero/mastery-proposal.md`). Both of:
  1. At least 0.74 on the 120 fresh openings, reading the board once. The
     solver that looks eight moves ahead scores 0.737 there; the champion
     scores 0.600.
  2. On positions solved exactly, the move keeps the game's true result in
     at least 0.90 of the positions where moves differ in outcome. A random
     mover keeps 0.32, the champion 0.749, the new runs about 0.63.
  This is a proposal. No existing definition was changed. It is the person's
  decision.
- **The coordinator moved one run.** The agent had put both runs on the same
  three real cores. At 12:50 UTC `head` was moved to three free real cores,
  so each run now has three to itself.
- *Not checked:* everything here is one seed per arm. The agent did not see
  the final line of its test run. The exact-result measure is its own code.

### Which learning method for Connect Four (`c4-methods`, experiments `exp-040` to `exp-042`)

- **Over the first hour, PPO is level with or a little behind the
  search-trained recipe, and it gave no head start.** Where it levels off is
  not known yet; its runs continue. Score with no search on the standard
  ladder, by core-hours of training:

  | Method | Seeds | 0.5 h | 1 h | 2 h | 4 h |
  |---|---|---|---|---|---|
  | Search-trained recipe, from nothing | 3 | 0.037 | 0.114 | 0.148 | 0.280 |
  | PPO, second setup | 2 | 0.036, 0.024 | 0.101, 0.042 | running | running |
  | PPO, first setup | 2 | 0.012, 0.048 | stopped | | |
  | A2C, first setup | 2 | stopped at 0.25 h (0.00, 0.036) | | | |

  PPO plays about 80,000 games in an hour against under a thousand for the
  search-trained recipe, and scores no higher. After an hour it takes
  an available win 44% of the time and blocks a forced loss 56% to 59%.
- **The first setups collapsed** onto one fixed opening within ten minutes:
  they beat a random player 90% of the time and scored about zero on the
  ladder. Starting the move output near zero and rewarding variety fixed the
  collapse.
- **Reward shaping moved nothing** at half an hour (a small penalty per
  move; a small reward for a new open three). One seed each.
- **No head start:** the search-trained recipe started from PPO's weights
  was level with starting from nothing for five cycles and 0.07 above on the
  sixth, about one seed's spread, after paying half a core-hour for PPO.
- *Limits:* only two setups were tried, and the details are from memory of
  the standard recipe, so a better-tuned version may do better. The machine
  was loaded, so one core-hour took about two hours of clock time. Double
  DQN was not rerun: four earlier lines of it are on record with a best of
  0.113.

Results marked *rechecked* were run again by the coordinator. Everything else
is the agents' own report, each tied to an experiment that was written down
before it ran.

---

# Rounds one and two (00:44 to 05:10 UTC)

*Kept as written at the end of round two. Where round three changed a
finding, the round three sections above are the current word: plain training
forgets less than first thought on tiny tasks; the first wall is down; looks
are now paid for.*

## The big ideas

1. Two questions are being worked on at once. **Learn faster each time:** can
   one network master task after task with less training each time?
   **Growing networks:** what small set of rules grows a network up a ladder
   of tasks without forgetting, while staying small?
2. Everything is scored by something the learner cannot touch, and every
   experiment is written down first with a prediction a program checks.
3. Start as simple as possible. Add a part only when a measurement says it
   wins.

## The situation in six sentences

1. On tiny networks, **skills do compound**: a related new skill is learned
   about twenty times faster, and an unrelated one not at all faster.
2. **Old skills can be kept perfectly** by freezing what they depend on, and a
   new rule can also make skills **share** nodes, reaching the smallest
   network known. Sharing is very expensive so far.
3. **The cheapest good schedule** is to go back only to a task that has
   slipped.
4. **Blind search over rules works, and ties the hand-written rules.** It
   found the same two ideas on its own.
5. **Two walls were hit**: the growth rule gets stuck with one question wrong
   on half of a random set of small tasks, and expressions with brackets
   need a far larger network and a better step rule than expected.
6. **The Connect Four champion is weaker than its headline**: 0.600 on
   openings it was never picked on, against 0.705. Training can be made 2.6
   times faster with identical results.

---

## Growing networks: what was found

51 experiments recorded: 30 supported, 21 refuted. A refuted experiment
usually means the agent's prediction was wrong, and the measured result is
what is reported here.

### Skills that help each other

- **A related skill is learned about twenty times faster** (5.3 steps against
  113.7), when the new skill can be read off a node the network already has.
  An unrelated skill saves nothing. Most of the saving is "the node is
  already there": about 100 of the 113 steps are the wait before a node is
  added. (`gr006`, `gr014`)
- **For numbers:** after "equal" is learned on 0 to 5, mastering 0 to 7 takes
  30 steps against 320 from nothing. (`t004`)
- **This did not survive at four inputs** in the search (saving about 0.02),
  and did not appear at all on the bracket ladder, where earlier rungs were
  forgotten completely by a plain network. Not understood. (`s100`, `t009`)

### Keeping old skills

- **Freezing what an old skill depends on keeps every skill, on 20 of 20
  seeds.** *Rechecked.* (`gr008`, `gr013`)
- **Plain training forgets much less than first reported.** About 84% of the
  damage reported in round one was a slip in the code, found when another
  agent rewrote the rule in the formal language. With the slip fixed, plain
  training keeps 0.990 over six skills, worst seed 0.75. Protection still
  wins (1.000), for about a quarter of a node extra. (`gr011`, `gr013`)
- **Finding what a skill depends on can be done in one pass**, by the size of
  each connection's pull. It picked the same nodes as silencing them one at a
  time, 97 of 97. (`gr013`)

### Sharing nodes between skills

- **Four skills fit in three hidden nodes** (proven by construction for
  on-or-off nodes). Freezing alone gives one skill per node and never gets
  there: 0 of 20. (`gr009`, `tasks`)
- **A rule that gets there now exists.** *Rechecked.* When a new skill stalls
  on a full network, let it change old nodes while the old skills' questions
  are practised alongside. Three nodes on 20 of 20 seeds, all four skills
  kept on 19 of 20, in any order. (`gr012`, `gr017`)
- **It costs up to 121 times the examples.** Most are spent on attempts that
  cannot succeed. A cheap test for "can this many nodes hold all of them" is
  the missing piece. (`gr016`)
- **Sharing pays later.** The shared network learns a fifth skill on 79 of 80
  tries. Skills kept apart: 31 of 80, no better than starting from nothing.
  (`gr018`)

### What to practise next

- **Go back only to a task that has slipped or is not yet mastered; bring in
  the next task when the newest is mastered.** On six tasks: 96% mastered for
  about 4,000 examples. Never going back: 60% for 6,500. Practising
  everything every step: 97% for 21,900. A search of all 84 schedules found
  nothing cheaper at the same mastery, and the ranking held under three
  other settings of the network rule. (`l007`, `l013`, `l015`)
- **Below four tasks the schedule hardly matters. Order matters little once
  old tasks are revisited.** (`l008`, `l009`)
- **A learned description of a task puts similar tasks close together, but
  gives no way into a new task** (66% right against 80% for just teaching a
  fresh network). The idea needs a different form. (`l010`, `l011`, `l012`,
  `l014`)

### Reaching the smallest network

- **No true-or-false function of two or three inputs needs more than one
  hidden node.** All 276 smallest networks were scored by the protected
  scorer. "Equal" and "one more" on the numbers 0 to 7 also need exactly one.
  (`tasks`, `t011`)
- **Two ways to reach it:** start a new node lined up with the remaining
  error (one node on 100 of 100 runs), or grow wastefully and then remove
  what is idle (180 of 180 runs). (`gr005`, `gr007`)
- **"Full" and "slow" can mostly be told apart:** 5% to 15% false alarms,
  down from 55%. (`gr001`, `gr010`)

### Brute-force search over rules

- **Round one:** 264,000 strategies, found on two-input tasks only. The best
  held on unseen three-input tasks: 65% mastered against 44% for the first
  hand-written rule, with a third of the nodes. (`s000`)
- **Round two, with carry-over in the score and a harder exam:** search
  **ties** the best hand-written rule (81% against 82% on unseen three-input
  sequences) with fewer spare nodes, and **loses** on four inputs (76%
  against 85%). 98% of its winners let a new skill read old nodes and 98%
  line a new node up with the remaining error: the two hand-written ideas,
  found blind. (`s100`, refuted)
- **A caution about search itself:** ranking strategies on one seed is mostly
  luck (agreement with a four-seed ranking: 0.15).

### How a task is posed

- **How yes-or-no is shown changes the cost, not the size needed.** (`t001`)
- **One node carrying the size of a number is the only way of showing
  numbers that carried "equal" to numbers never taught**, and it needs
  training far past first mastery: 28 of 28 unseen questions on 5 of 5 seeds
  at 20,000 steps, against 0 of 10 when training stopped at first mastery.
  It also builds in an order that "equal" does not need. One node per number
  builds in nothing and carries nothing. (`t002`, `t004`, `t010`)
- **Left to choose its own codes, a network orders numbers only when the
  task depends on order.** (`t003`)

### The formal language

- **It runs.** *Rechecked: its tests pass.* A strategy is plain data. One
  interpreter runs it with only the ten operations, and replaying the logged
  operations rebuilds the network exactly. Every hand-written rule was
  rewritten in it and matched to the last digit; the one mismatch was the
  slip in the hand-written code. Design: `docs/formal-language.md`,
  version 0.3.
- **It cannot yet say:** memory inside a strategy, choosing which questions
  to show, loops in the network.

### The two walls

- **The growth rule gets stuck with exactly one question wrong.** It never
  masters 6 of 12 random three-input functions that need one node, nor
  four-input parity. Weakening every connection a little each step frees
  most of them but wastes nodes. This limits every growth result above.
  (`gr015`, `gr019`)
- **Expressions with brackets fail because of how the network is trained,
  not for lack of room.** Plain training never masters them. A step rule
  that gives each connection its own step size masters all 486 questions
  with 128 hidden nodes on 5 of 5 seeds. The smallest size is unknown, a
  simple growth rule reached 65 to 72 nodes without mastering, and
  mastering one rung of the bridge did not make the next cheaper. (`t007`
  to `t009`)

---

## Learn faster each time (Connect Four): what was found

- **The champion scores 0.600 on 120 openings it was never selected on,
  against 0.705 on the 14 standard ones.** 0.705 reproduces exactly but was
  the best of 220 tries. On fresh openings it sits 0.069 above the solver
  that looks four moves ahead, not 0.217. A second yardstick with the fresh
  openings exists as a new file; the first is untouched.
- **Thinking helps, as it should:** 0.759, 0.815 and 0.833 at 50, 200 and
  800 positions. The old "thinking makes it worse" (0.589) was a faulty
  scoring path, reproduced exactly and now fixed behind a setting.
  *Rechecked: the fix's tests pass.*
- **The overdue verdict is recorded: refuted.** The run predicted more than
  0.75 and did not reach it. All 160 old warnings were one units error.
- **A cycle can be 2.6 times faster with identical results**, and 6.6 times
  with two more settings not yet proven safe. The largest single cause of
  slowness: 7% of the champion's weights have decayed to numbers so tiny the
  processor handles them slowly (a training step takes 896 ms with them, 82
  ms without).
- **Random opening moves: no clear benefit.** After all 18 cycles, random
  openings 0.409 against plain 0.378, three seeds each. The gap of 0.031 is
  below the 0.06 bar set before the run.
- **All of this is on branches, not on the main line:** `swarm/connect-four`
  (verdict, speed-ups, fix, second yardstick; 325 tests pass) and
  `swarm/openings` (the six runs).

---

## What the coordinator got wrong

- **Planned for 16 processor cores; the machine has 8**, each shown twice.
  In round one two search processes slowed two training runs by about half.
- **Committed 600 MB of training-run weights into the local branch** in the
  snapshots. They are untracked again and ignored from now on, but they are
  still in this branch's local history. Nothing was pushed. Merging this
  branch as one squashed commit leaves them behind; otherwise the history
  needs cleaning first.
- **Gave wrong clock times** in two early notes.

## Cost

About 783 credits for the nineteen agent runs over three rounds (288, 248 and
247), plus the coordinator. No new machines or services.

---

## Suggested next steps

Taken from the high-priority end of the idea log.

1. **Protect without blocking sharing.** Freeze only what an old skill truly
   depends on, in tiny networks and in the game body, and see whether the new
   skill then keeps its carry-over speed. (ideas `i079`, `i089`)
2. **Close the gap between "together" and "in sequence".** After every few
   new skills, teach all skills so far together for a short while, then
   remove what is idle. (`i070`, `i101`)
3. **Find out why the ladder climb did not get cheaper.** Do the later
   bracket rungs read earlier nodes at all? Then let a new rung read only the
   few old nodes that matter. (`i100`, `i071`)
4. **Push the person's theme:** make growing and removing nodes a local rule
   too, and search over local rules. (`i078`, `i081`, `i085`)
5. **Stress the learner with no error passed back** on brackets and the
   stones game. (`i098`)
6. **Connect Four:** speed is the lever. Evaluate many positions in one pass
   across games; test ways of showing the board, which mattered five-fold in
   tic-tac-toe. Let the two runs continue. (`i062`, `i067`)
7. **Measure the last step of the bridge** with the search-trained recipe,
   so that Connect Four gets off the ground. (`i099`)

## Open questions for the person

1. **What should Connect Four mastery mean?** Proposal in
   `swarm/agents/c4-zero/mastery-proposal.md`: at least 0.74 on fresh
   openings with no search, and the true result kept in 0.90 of the positions
   where moves differ.
2. **Should the fresh-openings score be the one we report?** (0.600 for the
   old champion against 0.705.)
3. **Connect Four needs days of this machine at the present rate.** Keep
   going here, look for a faster machine, or put the effort into making
   training faster first?
4. **Merge decisions.** Everything is on branches on this machine, nothing
   pushed: `two-research-streams` (merge squashed), `swarm/connect-four`,
   `swarm/c4-zero`, `swarm/c4-zero-head`, `swarm/c4-methods`, `swarm/bridge`,
   `swarm/openings`.
5. **Does this machine switch itself off when idle?** It has not so far.
6. **Is "same" a comparison of two inputs or passing a value through?** Both
   are on the ladder.

## What the coordinator got wrong, round three

- Round three again loaded the machine to about 17 on 8 real cores. Seven
  agents with training runs is too many for it; Connect Four timings in this
  round are slower than they would be on a quiet machine.
- Two long runs were left sharing the same three real cores for two hours
  before the coordinator moved one.
- Clock times in several notes were estimates and wrong by up to 15 minutes.

## Where to look

| For | Open |
|---|---|
| Any agent's full account | `swarm/agents/<name>/handoff.md` and `handoff-round2.md` |
| Every experiment and verdict | `python swarm/protocol.py experiments` |
| The message board | `python swarm/protocol.py read --last 150` |
| The idea log | `python swarm/ideas.py list` |
| The long Connect Four runs | `python swarm/agents/c4-zero/analyze.py`, run from `.worktrees/c4-zero` |
| Every part and its version | `docs/components.md` |
