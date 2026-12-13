# 20261213 Note from `clarity`, round eleven

All eleven pages were rewritten, in the order of the brief. Every title now
carries the date 20261213 (the clock on the machine read 13 December 2026
when the work was done; the brief and `swarm/ROUND11.md` are titled
20261214, so the coordinator may want to change the date). Each page has an
italic line under the title saying what it is for and who should read it.
"Node" was replaced by "neuron" except in file names, experiment names, page
names (`Node vectors and steering`) and where a sentence says that older
files use "node". "Mastered" was replaced by "learned". "Ladder" is written
as "task ladder" or "solver ladder".

## What changed, page by page

1. **Home.** Rewritten. The milestone table is now the table in
   `wiki/Findings.md` ("Where the convictions stand"), with the learning
   compute ratio named and good or bad stated per row, including the 2.64
   and 0.89 to 0.98 of finding O1. The two convictions are stated. Removed
   the garbled sentence "Three rounds Four rounds were run". Did not link
   `wiki/The task bank.md`, because it may not exist yet.
2. **Glossary.** Rewritten from the top. Added entries for the rule of no
   outside hands, convictions, run, warm-up, grown from small, reuse check,
   the three ratios (with the milestone entry brought up to date), weights
   left open, lessons, learned versus mastery. Made "memory" mean only
   stored numbers. Defined "ladder" in two entries so it cannot be read two
   ways.
3. **Tasks and skills.** Renamed B1 to B5 as bracket tasks 1 to 5. Said where
   transfer between skills works and does not (findings L6, O3, J9, K6).
4. **The ladder climb.** Kept the round-three story and tables, marked as
   round three. Added section 9, a table from round three to round ten of
   the learning compute ratio on the task ladder, each with good or bad and
   a finding. Replaced the "what to do next" list, which was out of date.
5. **How a network is taught here.** Added gates, shared outputs,
   instruction, cross-entropy as default, growing from small, warm-up,
   removal, lessons on slipped tasks, the choice of next task, the reuse
   check, and a paragraph on the rule of no outside hands.
6. **Connect Four.** Defined the score and the solver ladder at the top.
   Corrected "about twice as fast again" to 1.8 times (finding G2). Added the
   noise finding (K7, L7) and a section on what carried over from smaller
   games (B3, B8, J8, O3, I1, I2, J9). Dated the statements about the `head`
   run.
7. **From skills to language.** Marked each hypothesis with what was tested:
   softmax group now exists, pointer lookup, sparse firing (K4, L5), task
   chooser (K3), world model (N5), K2, K6. Replaced "what to run" by "what
   was run and what happened".
8. **Node vectors and steering.** Defined every symbol in the formulas.
   Stated the status (against, three times). Added later results and an
   outcome column to the table of planned experiments.
9. **Channels and shared outputs.** Added outcomes for the proposals, the
   instruction results (D5, D6, D7, J6), the picture reader (I1, I2, J9) and
   the hearing, seeing and physics results.
10. **Representations.** Added gates, instructions, pictures, numbers as
    symbols; explained each term used.
11. **Theory notes.** Added "what happened" to notes 1, 2, 3, 5, 6, 7, and a
    new note 9 on why the best separate networks keep getting cheaper.

## Statements I was not sure are still true

- **Connect Four, the `head` run.** The page says `head` was at 44,200 games
  at 23:00 UTC on 12 December and had passed 48,000. I did not check whether
  it is still running; I pointed to `swarm/STATUS.md`.
- **Connect Four, "Where the code is".** Says all code was on branch
  `swarm/games` on 12 December and does not say whether it was merged.
- **Connect Four, the 0.815 and 0.833 scores** come from finding G2; the
  older page said 0.815 only. The "About 90,000 games per hour" for PPO is
  now followed by "80,000 in the agent's own notes", as finding G4 says.
- **Connect Four, "Should we keep training it".** This is the coordinator's
  view of 12 December, kept and dated. It may have been overtaken.
- **How a network is taught, section 4**, "Better stall test: false alarms
  cut from 55% to 5 to 15%". I could not find this number in
  `wiki/Findings.md`. I kept it from the old page.
- **Representations, "What has not been varied yet".** I dropped the line
  "The Connect Four board" because pictures were tried (I1, I2); the other
  two lines are kept from the old page and may be out of date.
- **From skills to language, section 5, "Frustration already exists"**:
  "100 steps" without a change in wrong answers is from the old page, not
  checked against the code.
- **Node vectors and steering**: planned experiment 5 has no result in
  `wiki/Findings.md`. I wrote that, and did not say it was not run.
- **Home**: the early-rounds count "twenty-six agent runs and more than 130
  recorded experiments" is the old page's figure for rounds one to four.

## Rule of no outside hands

I did not decide which findings break it; that is the agent `nohands`. I
wrote on three pages that finding L5 (a task closes 96% of neurons) used a
per-task setting that looks like a table outside the network, and that the
question is being checked. Finding K4 uses "a hard gate per task" too, and
I did not say that about it. Please check both.

## Terms I could not define better

- "Connection uses" (older work count): defined as questions times
  connections, from the old glossary.
- "Rank agreement" (0.84 to 0.92 in finding C9): I gave it as a number
  without saying which correlation was used.

## Contradictions with `wiki/Findings.md`

- The old Home page gave "2 to 50" for the cost of sharing on non-nested
  tasks. Finding L6's title says 2 to 49. I used 49.
- The old Glossary said 2.0 to 2.55 for the grown-from-small comparison;
  `wiki/Findings.md` now says 2.0 to 2.64 (finding O1). I used the new range.
- The ratio of 5.7 for the task ladder in round three is under the older work
  count; finding B7 says about half is the way of counting. Home and The
  ladder climb now say so.
