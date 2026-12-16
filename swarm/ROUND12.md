# 20261216 Round twelve: rules and direction

Read `swarm/README.md` and `swarm/ROUND11.md` first, then this page. Where
they disagree, this page wins. Then read, in `wiki/Formal definitions.md`,
section 0 (the rule of no outside hands, with the rulings of 15 December),
section 0a (the rule that tasks must be true), the end of section 2
(the three ratios, the expected cost to answer, exposures) and section 2a
(qualities of learning). Then read the top two entries of
`wiki/While you were away.md` and section 3 to 6 of
`docs/20261214-recap.md`.

Round eleven closed on 14 December 2026. The project owner read the
results on 15 December and set the direction below. This round turns
those directions into measurements.

## What the project owner decided on 15 December 2026

These are instructions, in the owner's words where quoted.

1. **Tasks must be true.** "Skills and tasks must reflect reality. Please
   do not teach learners wrong math, wrong physics or anything that is
   factually wrong." The exact rule is section 0a of
   `wiki/Formal definitions.md`. A control with made-up answers is allowed
   only in a network that is thrown away after the comparison, and must
   be labelled as a control. If a task you use has an answer that is not
   true, say so in your handoff.
2. **Few exposures.** "A baby probably learns tasks like these by being
   shown a task tens of times." An **exposure** is one showing of one
   question, with its right answer, during learning. Report **exposures
   to learn** in every experiment, beside compute. The aim is tens of
   exposures for an easy task. Today a task learned alone needs 10 to 30
   showings of each question for the 15 easiest of 100 tasks, 295 for
   the middle task, and 500 to 1,450 for the calculator and bracket
   tasks (`growing_networks/work/taskbank/measure_results.json`).
3. **Learning must be durable and must help later learning.** "A
   superficial learning doesn't matter as much as a deep learning that
   generalizes to other tasks." "We need to care about the durability of
   the learning." The six qualities of learning are defined in section 2a
   of `wiki/Formal definitions.md`: held-back accuracy, durability,
   relearning saving, forward help, head start, breadth. Use those names
   and those formulas, and no others.
4. **The two-arm test.** "In test A we single-shot train the complex
   task, and in test B, first train on a simple but related task, then
   the more complex task later. See if the tests to get the more complex
   task reduce. Also see whether the durability of learning of the
   complex task improves." "We have to find situations where simple tasks
   reduce the number of questions to master a more complex task." Do not
   give up on three in a row helping four in a row.
5. **The owner's hypothesis.** "Learning that helps create a world model
   is the definition of learning that helps with future tasks." The
   world-model score is defined in section 2a.
6. **The cost to answer.** Answering more cheaply than separate networks
   is no longer required: "bespoke networks will be smaller and cheaper
   to operate, but they by definition will only work on a single skill,
   which defeats our goal." Measure the **expected cost to answer** over
   how often each task is asked, and how it grows with the number of
   skills. "As experience emerges, the policy should learn to maximize
   efficiency on the more frequent tasks." The owner's guess is that the
   cost grows like the logarithm of the number of skills.
7. **The network chooses its own output.** "If I get a task to jump, I
   send outputs to my legs. If I get a task to add numbers, I'll think
   about the answer and write it down or say the answer. I (the agent)
   decide what the output looks like." "The evaluator will need to know
   the set of semantic forms an acceptable answer can take."
8. **The program may say when a task begins and ends**, for now.
9. **One set of terms.** "It has to match across documents. If we are
   bifurcating into diverging sets of terms, please fix." "Spell
   everything out so that a human can understand."
10. **Kinds of neuron are parked**, not dropped. Use the ordinary adding
    neuron, and the product neuron or softmax group only where a finding
    already shows the task needs it.
11. **Connect Four is "mastered"** when the network, with no thinking
    ahead, beats a player that thinks perfectly 6 or 8 moves ahead.
12. **The three core ideas stay the default** (a learner that picks its
    own next task and leaves learned tasks alone; going back only to a
    task that has slipped; adding a neuron when learning stalls), and
    so does the rule of no outside hands.

## Where round eleven left us

1. Sharing neurons only where a quick test says to, and not disturbing a
   task that joins, cost 0.85 to 0.88 times the cheapest separate
   networks to teach, on the four bracket tasks (finding P1).
2. The three core ideas ran as one learner with five rules (finding P2).
3. Switches set by neurons from a written instruction left 6% of the
   neurons on for a task, with every task right (finding P3).
4. Twenty of 85 findings break the rule of no outside hands when the
   network answers, mostly because the program picks answer neurons by
   the task's name. No compute figure had been timed (finding P4).
5. A small grown network learned much of the rule of sums (about 0.7 of
   held-back sums right) and memorised the calculator and bracket tasks
   (finding P6).
6. Three in a row did not carry over to four in a row; four helped three
   (finding P7).
7. The task bank holds 130 tasks in 24 skills, with 77 checked links of
   the form "task B builds on task A" (`wiki/The task bank.md`,
   `growing_networks/work/taskbank/bank.py`).

## What to report in every experiment

- **Exposures to learn**, and compute (multiplications and additions).
- For several tasks on one network: the learning compute ratio and the
  memory ratio against separate networks (one small network for each
  task, given every trick the shared learner has), and the **expected
  cost to answer** with the task frequencies you used. Say also what the
  answering compute ratio was, without calling it a failure when it is
  above 1.
- Any of the six qualities of learning your experiment can measure.
- Which parts of the rule of no outside hands are met, using the ten
  questions in section 0 of `wiki/Formal definitions.md`.

## Rules for every agent this round

1. **The rule of no outside hands** and **the rule that tasks must be
   true**, as above.
2. **Never stop programs by name.** No `pkill`, no `killall`; `kill` only
   on a process number you started and wrote down.
3. **Write only inside your own folders.** Check that code you import
   does not write caches elsewhere. Do not commit or push; the
   coordinator does (the games agent may commit on its own branch).
4. **Register each experiment before it runs**, with a prediction written
   before any result is seen. If you tuned first, say so.
5. **Use random starts nobody used.** Each brief names a range of seeds.
   A seed is the number that fixes a network's random starting values.
6. **Write for a reader who was not there.** Full sentences. Name the
   thing tested, never "it". Explain each technical word in a few words
   where you use it. Say what kind of number each number is and whether
   it is good or bad. State the hypothesis, and the finding it rests on,
   before the result. Give table columns headers that describe the cells.
   Put the date in the title of every document as `YYYYMMDD`.
7. **Use the terms of `wiki/Glossary.md` and `wiki/Formal definitions.md`
   exactly.** A task is "learned", never "mastered". Say "neuron", not
   "node". Do not coin a new name for a thing that has one.
8. **Say what was designed and what was found.**
9. **Name one command**, under ten minutes, that accepts other random
   starts, overwrites no registered result file, cleans up after itself,
   and would most quickly show you wrong.
10. **Keep a short `notes.md` as you go.** Leave nothing running when you
    finish. Never put weight files in git.
11. **Shell.** Pass the working directory through the shell tool's own
    setting, not with `cd ... &&`. Write a long command into a script
    file with the file tool and run it with `bash`. Pin every run to your
    core with `taskset -c <core>` and set `OMP_NUM_THREADS=1`.

## Who is doing what

| Agent | Question | Logical cores | Seeds |
|---|---|---|---|
| `exposures` | How few exposures can a learner need to get every answer right on the easy and middle tasks, and what lowers the number? | 0 | 12000 to 12099 |
| `durable` | Does showing a network tasks it has already learned make it less likely to forget them, and which hand-set numbers of the self-paced learner matter? | 1 | 12100 to 12199 |
| `stepping` | The two-arm test on the task bank: where does a simpler task first reduce the exposures for a complex task, and make its learning more durable? | 2 | 12200 to 12299 |
| `qualities` | Can we measure which quality of learning is occurring, and does a higher world-model score go with more forward help? | 3 | 12300 to 12399 |
| `oneprogram` | Do the three pieces that worked in round eleven work together as one PyTorch program that meets the rule of no outside hands? | 4 | 12400 to 12499 |
| `frequency` | How does the expected cost to answer grow with the number of skills, and can a learner make its frequent tasks cheap? | 5 | 12500 to 12599 |
| `games` | Is Connect Four mastered by the owner's definition, and does the two-arm test or a mixed set of games help in games? | 6, 7 | 12600 to 12699 |
| `outputs` | Can a network choose for itself which form of output gives its answer, with an evaluator that accepts any acceptable form? | 8 (shares a real core with `exposures`) | 12700 to 12799 |
| `terms` | One set of terms across every document | none | none |
| `report` | Correct the findings report draft, marking each correction as "the agent was wrong" or "the agent made an assumption that does not hold" | none | none |
