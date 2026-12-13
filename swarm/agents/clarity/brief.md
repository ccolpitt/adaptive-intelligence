# 20261214 Brief, round eleven: `clarity`

**Read first:** `swarm/ROUND11.md`; the opening of `wiki/Findings.md`
down to the index, and three findings of your choice to see the standard
(A2, K1 and O3 are good examples);
`swarm/agents/findings-rewrite/SPEC.md`; `wiki/While you were away.md`.
**Your name on the board:** `clarity`. You run no experiments and need no
processor core. **Time:** 120 minutes.

## Background

The project owner reads these documents after breaks and has been unable
to follow many of them. In the owner's words:

- "Make it impossible to misinterpret what you've written."
- "If we need to revise docs to make them clearer, to add dates, to
  clarify terms within the doc, please allocate resources to do that. I
  think it will help you in the future too."
- "In this entire doc, do NOT rely on the user knowing terms in the
  glossary."
- About a sentence that said a network answered held-back sums "at
  0.03": "Is .03 accuracy, or the performance ratio? I can't tell if the
  network had to be 3% as large as separately trained networks, or we
  only got 3% right. Please include whether results are good or bad."
- About the word "ladder" used for two things, and a ratio and a game
  score both called by loose names: "We are mixing two ratios."

`wiki/Findings.md` was rewritten to this standard on 13 December. The
other pages were not.

## The task

> **Bring the wiki pages listed below to the same standard, so that each
> can be read by itself, by someone who was not there, without being
> misread.**

## The pages, in order of importance

1. `wiki/Home.md`
2. `wiki/Glossary.md`
3. `wiki/Tasks and skills.md`
4. `wiki/The ladder climb.md`
5. `wiki/How a network is taught here.md`
6. `wiki/Connect Four.md`
7. `wiki/From skills to language.md`
8. `wiki/Node vectors and steering.md`
9. `wiki/Channels and shared outputs.md`
10. `wiki/Representations.md`
11. `wiki/Theory notes.md`

Do them in that order and finish each before starting the next. Finishing
six pages well is better than touching eleven.

**Do not edit:** `wiki/Findings.md`, `wiki/While you were away.md`,
`wiki/Formal definitions.md`, `wiki/The formal language.md`,
`wiki/Experiments.md` (it is generated), anything in `docs/`,
`swarm/STATUS.md`, `README.md`, or any file outside `wiki/`. Another
agent is creating `wiki/The task bank.md`; leave it alone.

## The standard

1. **A date in the title**, as `YYYYMMDD`, for the day the page was last
   brought up to date, and one line under the title saying what the page
   is for and who should read it.
2. **Every technical word is explained on the page where it is used**,
   in a few words, the first time it appears in each section. Use the
   table of words in `swarm/agents/findings-rewrite/SPEC.md` and the
   meanings given there. Say "neuron", not "node" (keep "node" only
   inside file names and experiment names). Say "activation function".
   Never say a task was "mastered"; a task is "learned", and mastery
   belongs to a skill.
3. **Every number says what kind of number it is and whether it is good
   or bad.** A share of questions answered right; a ratio of two costs
   (name it: learning compute ratio, answering compute ratio, memory
   ratio); a count; a Connect Four score. "The task ladder" is the list
   of 16 tasks; the Connect Four yardstick is "the solver ladder". Do not
   use "ladder" or "ratio" alone.
4. **Every sentence is a complete sentence.** No labels with a colon and
   a fragment. No shorthand.
5. **Nothing out of date.** Where a page states a result that later
   findings corrected, bring it up to date from `wiki/Findings.md` and
   link the finding as `[[Findings]]` with its number in words ("finding
   N4"). The one-network milestone in particular must be stated as the
   table "Where the convictions stand" in `wiki/Findings.md` states it.
   If you are not sure a statement is still true, do not guess: mark it
   in your note for the coordinator.
6. **Do not change what a page claims** beyond bringing it up to date,
   and do not add numbers you cannot find in `wiki/Findings.md`.
7. **Plain words.** No filler, no praise of the work, no "robust",
   "leverage", "landscape", "key insight".
8. **The rule of no outside hands** (section 0 of
   `wiki/Formal definitions.md`): where a page describes something that
   reaches into the network from outside, for example "the task switches
   neurons off", reword it to say what really happens, or note that the
   experiment broke the rule.

## What to hand back

- The revised pages.
- `swarm/agents/clarity/note.md`: for each page, what you changed in two
  or three lines; statements you were not sure are still true; terms you
  could not define; anything that contradicts `wiki/Findings.md`.
- A post on the board when you finish
  (`.venv/bin/python swarm/protocol.py`; read its help first).

Your final message must say in plain sentences which pages you finished,
which you did not reach, and what you were unsure of.
