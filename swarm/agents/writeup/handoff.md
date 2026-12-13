# Handoff from `writeup`, round nine

Two drafts, both for the owner to edit: `docs/findings-report-draft.md`
(about 5,900 words, probably 25 minutes to read, longer than the 20 asked
for) and `docs/vision-draft-rev4.md`. Nothing else was edited. Every number
in the report was checked against `wiki/Findings.md` by a script that lists
numbers not found there; none was missing. The vision draft keeps some
numbers from `docs/vision.md` and `wiki/Connect Four.md` (solver scores 0.488,
0.717 and 0.830) that are not in Findings.md.

## Findings report: what I was unsure of

- **Length.** It runs over twenty minutes. The easiest cuts are section 5
  (smaller results) and result 6 (language).
- **Choice of six results.** I split the milestone into two (nested tasks,
  and the limit on unrelated tasks) and left product nodes, sparse firing,
  Connect Four and the task chooser in the smaller-results table or inside
  other results. The owner may rank them differently.
- **The 16-task cost of unrelated tasks.** The same set-up (16 different
  operations on the same two numbers, open weights) is 49 in L6, 57.6 in M7
  and 69 in M6. I wrote "49 to 69" and said it depends on tuning. The three
  agents tuned differently, but no finding says so.
- **The rule "a + b equals b + a".** L1 gives 0.64 for it, M2 gives 0.38 to
  0.46, K2 gives 0.59 to 0.64. The sentence sets probably differ (M2 includes
  differences). I used none of these in the report.
- **Ratio history 5.7, 2.2, 1.03, 0.85.** It comes from Home.md and L4. The
  learner and the tuning of the separate side changed between versions, so
  these are not one measurement repeated. I said "as the learner improved".
- **K3 against L4 sizes.** K3 reached 1.03 with 72 or 96 hidden nodes and L4
  reaches 0.85 with 64, because L4 tunes the separate side and teaches by a
  different rule. Not a disagreement, but easy to misread.
- **"Mastery".** Most results in the report are accuracy on held-back
  questions or tasks, which is how the Glossary defines mastery. Results
  from J6 use "mastery" as the findings do. Some others (M2) say "held-back
  share right"; I kept that wording.
- **Finding letters against bracket tasks.** Findings B1 to B8 and bracket
  tasks B1 to B4 share names. I added a sentence at the top and used
  "finding B4" in tables.
- **Stale text in the wiki.** `wiki/Findings.md` still says "All work so far
  was done on 2026-12-12, in three rounds", and `wiki/Home.md` has the stray
  phrase "Three rounds Four rounds were run". I did not repeat either, and
  did not edit the wiki.
- **Finding D6 "26 of 32".** I stated "6 held-back combinations of 32", from
  the finding's "26 of 32 combinations trained".
- **Open-problem order.** The order is my judgment. The owner may rank the
  problem of finding structure for itself (3) above the choice between
  reuse and fresh nodes (1).
- **Two experiments in progress** (`world`, `attend`) are mentioned as
  having no finding yet, from `swarm/ROUND9.md`. I did not use their files.

## Vision draft: what I was unsure of

- **Aim against reading.** The rounds' pages and the Findings text do not
  always say whether a point was the owner's own words or the coordinator's
  design. I marked as [Aim] only what the pages attribute to the owner or
  what is in revision 3: channels (12 December), ladders for the senses,
  work 60 to 40, sparse firing and regions, the milestone (named "huge" in
  Home.md), curiosity by learning progress, world model, language through
  next-symbol prediction, attention from parts. For next-symbol prediction
  and "attention to arise from parts" the attribution is the weakest; the
  pages call them the road to language and the owner's question, but the
  exact wording is the coordinator's. Please check section 5 against what
  you said.
- **Hardest-first figures in 6.2.** L6 gives "hardest first costs 1.28 and
  1.63" without saying at which sizes. I paired them with the 2-task and
  4-task ratios of 0.64 and 0.83 ("the usual order"). That pairing may be
  wrong.
- **Rounds of Connect Four agents (section 3).** I stated one `games` agent
  in rounds five to seven and none in eight and nine, from the rounds'
  agent tables.
- **Stream A "second task".** Revision 3 said the second task had not been
  started. I kept the Connect Four table and said the ladder has not moved
  past rung 1, but the tic-tac-toe, small-game and three-games runs are
  arguably a start on rung 1's relatives.
- **Section 8 "Working on several things at once"** is kept with a one-line
  note that nothing has been tested.
- **Tenets.** I listed them as kept, with their titles only. The full
  sentences are in `docs/vision.md`; the owner may want them restored.
- **Cuts from revision 3.** To keep the draft readable I did not copy
  sections 4 and 5 of revision 3 in full (the table "From the outcome back
  to today's work", and "Ideas under test in Stream A"). The owner may want
  them back; they remain true except where 5 and 6 of the draft say
  otherwise.

## Terms I could not define from the Glossary

- **"Hard gate" and "soft gate".** The Glossary has "gate" and "signed gate"
  only. I defined a hard gate as exactly 0 or 1 (or -1, 0, +1), from
  `swarm/ROUND9.md`, default 2.
- **"Product node" and "softmax group".** Not in the Glossary. I defined
  both from K5 and L2.
- **"Weight decay".** Not in the Glossary. I defined it from M2 as a small
  pull of every weight toward zero at each step.
- **"Slipping".** The Glossary has "forgetting, slipping" and "Look"; I
  defined a slip from M7.
- **"Cross-entropy".** The Glossary describes it only through "loss". I
  used it as a name and did not define it in the report. A reader outside
  the project may want one more sentence.
- **"Nested tasks".** Defined from L6 ("each contains the one before"). The
  Glossary has no entry.

## Places where two findings seemed to disagree

- J7 says no run of any rule came in below separate networks on the ladder;
  K1, L4 and M4 say one network is below. The learners differ (round five's
  froze old nodes and grew new ones), and the findings explain it.
- K4 says regions do not follow skills (27% against 20%); L5 says they do
  (3.9% against 0.6%, six times more). Different network and gates.
- L4 reports 0.85 and M4 reports 0.62 to 0.68 for the same comparison. M4
  explains that the shared side was tuned more widely.
- Findings.md section M4's text says the milestone is "about 0.65" on the
  whole ladder, while its table gives 0.68 and 0.62. These are the same
  number rounded.
