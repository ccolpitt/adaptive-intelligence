# 20261216 Changes to the findings report draft, round twelve (agent `report`)

Document changed: `docs/findings-report-draft.md` (the owner's title and its date are unchanged; a line under the title says it was corrected on 16 December 2026). No other file was changed except this folder. Nothing was committed. The original is not kept in the repository; `git diff docs/findings-report-draft.md` shows every change. The script that made the changes is `swarm/agents/report/run_all.py` with `section7_on.md`.

Two kinds of correction, as the owner asked: **wrong** = "the agent was wrong" (a later check on other random starts, or a fairer comparison, gave a different result). **assumption** = "the agent made an assumption that does not hold, and more investigation is needed" (the number stands but rests on something now in doubt). 22 corrections: 8 of the first kind, 14 of the second.

Also changed, not counted as corrections (the statements were not wrong): "node" became "neuron", "the one-network ratio" became "learning compute ratio" with the answering compute ratio and memory ratio defined beside it (terms of `wiki/Glossary.md`); new results added (section 8); what is published added (section 9); new rows in the table of what did not work.

| # | Where in the draft | What it said | What it says now | Kind | Finding or note behind it |
|---|---|---|---|---|---|
| 1 | Section 1, first bullet of the short version | One network costs less compute than separate networks, margin about a third at best | Depends on the comparison: 0.62 to 0.85 against fixed-size separate networks, 2.0 to 2.64 against grown ones, 0.85 to 0.88 on four bracket tasks with a rule for when to share | wrong | N4, O1, P1 |
| 2 | Section 1, same bullet | (same) | Every compute figure is a formula count, none timed; answer neurons picked by the program | assumption | P4 |
| 3 | Result 1, heading | One network learns for less compute when each task contains the one before | Learns and keeps them all; compute depends on the separate networks used | wrong | N4, O1, P1 |
| 4 | Result 1, "Four bracket tasks (K1)" | Ratios 0.71 to 0.85 | Same figures, then 2.0 to 2.64 against grown separate networks and 1.23 to 1.36 against one-layer fixed-size ones; the step saving survives | wrong | N4, O1 |
| 5 | Result 1, "The whole ladder (L4)" | 0.85 of 16 separate networks | 4.40 for one grown shared network against grown separate networks | wrong | O1 |
| 6 | Result 1, same paragraph | (same) | Answer neurons picked by program per task; cost counted on paper | assumption | P4 audit (L4, J7) |
| 7 | Result 1, "A correction, and a better comparison (M4)" | For a given kind of neuron sharing saves about a third | 1.23 to 1.36 against one-layer separate networks; the 0.65 holds only against two-layer ones | wrong | N4 |
| 8 | Result 2, "What it means" | The one-network milestone is real for tasks that build on each other | Real in training steps; in compute 2.0 to 2.64 against the cheapest, then 0.85 to 0.88 on four tasks | wrong | N4, O1, P1 |
| 9 | Result 2, heading and "Why the cost grows" | Cost grows faster than the number of tasks | True of the learner run; a learner with its own practice rules got 0.58 at 16 tasks, with a comparison the finding says favours it | assumption | P2, P1 |
| 10 | Result 2, table | Random tables taught as ordinary tasks | They teach made-up answers; the 15 December rule allows that only as a labelled control | assumption | ROUND12 item 1, Formal definitions 0a |
| 11 | Result 2, "A separate attempt with silent neurons (L5)" | 96% switched off, cost 1.23 | 96% from a table set outside the network, counted not run; with network-computed gates (P3) 6% open, 1.13 to 1.29 | assumption | P4, P3 |
| 12 | Result 4, heading and "What it means" | The grown network finds rules a large network does not | Held-back sums 0.35 to 0.46 equal the shortcut a + b = b + a (0.38 to 0.46); a fixed 64-neuron network also reached 90% in P4's program; best-of-five setting in P6 | assumption | note.md point 8, P4, P6 |
| 13 | Section 2, definition of Work | A part that does not fire costs nothing | Costs nothing only in the paper count; skipping took 1.14 times the seconds | assumption | P4 |
| 14 | Section 5 table, K4 row | Each task fires about 8% | Paper count; not timed | assumption | P4 |
| 15 | Section 5 table, J3 row | Fires 12.6% of 8,320 units | Paper count; not timed | assumption | P4 |
| 16 | Section 5 table, C2 row | Growth rule learns tasks gradient descent cannot | Only tiny true-or-false tasks; fails on bracket task 2 with adding neurons | assumption | note.md point 4, P6 |
| 17 | Section 6 table, "Open weights for many unrelated tasks" | 49 to 69 times, rising with every task | True for that learner; 0.58 at 16 tasks for another | assumption | P2, P1 |
| 18 | Section 6 table, "Regions ... would arise by themselves" | They did not (27% against 20%; 3.9% against 0.6%) | Gates came from an outside table; with network-computed gates parts do form (16% against 1.7%) | assumption | P3, P4, note.md point 10 |
| 19 | Section 7, item 1 | A short trial could not tell nested from unrelated; a costly gate is untested | N2 tested a costly gate (no single cost worked); a one-pass test over 32 questions told them apart | wrong | N2, O1, P1 |
| 20 | Section 7, item 2 | About 0.65 against same-kind separate networks, about 1 against product-neuron ones | 2.0 to 2.64 against grown ones; 0.85 to 0.88 on four tasks | wrong | N4, O1, P1 |
| 21 | Section 7, item 5 | Hard gates close 96% and still cost 1.2 times | The 96% rested on an outside table; with network gates 6% open and 1.13 to 1.29 | assumption | P4, P3 |
| 22 | Section 7, item 7 | World model and attention test "have no finding yet" | Out of date (N1, N5 exist); N5's comparison is with a table-based learner on a 16-position world | assumption (see doubt 1) | N1, N5, note.md point 7 |

## Points of the `sources` note and where they went

Points 1, 6 (in Section 2 and Result 3 text), 2, 3 (Section 5 notes), 4 (row 16 and Result 4), 5, 7, 8, 9, 10, 11, 12, 13 and 14 (Section 9; point 8 also row 12). Points 2, 3, 5, 11 and 12 did not need a correction, because the draft did not claim novelty or a number line; they are stated as notes.

## What I was unsure of

1. Row 22 fits neither kind exactly: the statement was true on 13 December and is out of date. I used the second kind and gave the reason in the text.
2. Rows 7 and 20 rest on N4's own explanation of why round eight's 0.83 differs from its 1.23 to 1.36 (two-layer separate networks in round seven); I did not read the code to check which separate networks M4 used.
3. The task bank: `wiki/The task bank.md` says 69 of 101 tasks with written-out questions build on another; `swarm/ROUND12.md` says 77 checked links. I used the wiki figure and named its source; the two counts may count different things.
4. I did not check whether the 32 unrelated tasks of finding J4 have random answers, so I did not mark them under the rule of 15 December.
5. Result 5 (senses) and Result 6 were not changed beyond the N1 sentence. I did not check them against the later findings beyond the ones in the brief's list.
6. Section 1's "short version" still says a network answers unseen tasks "only when a person has written the task or the answer in a suitable form"; the hard gate of M5 is also in Result 3, so I left it.
