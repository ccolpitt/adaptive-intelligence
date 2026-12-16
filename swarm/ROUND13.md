# 20261216 Round thirteen: rules and direction

Read `swarm/README.md`, `swarm/ROUND11.md` and `swarm/ROUND12.md` first,
then this page. Where they disagree, this page wins. Then read, in
`wiki/Formal definitions.md`: section 0 (the rule of no outside hands,
with the rulings table), section 0a (tasks must be true), section 2 (the
three ratios, exposures and how to count them, "informs" against "builds
on", what to optimise), section 2a (qualities of learning, with the
amendments of 16 December) and section 2b (output channels). Then read
the opening of `wiki/Findings.md` down to its index (the five
convictions and where they stand), and the top three entries of
`wiki/While you were away.md`.

## What the project owner decided on 16 December 2026

These are instructions, in the owner's words where quoted.

1. **Five convictions.** (1) Skills that share neurons are learned faster
   with fewer neurons. (2) Related tasks make the next one cheaper. (3)
   "Emergent embedding spaces are a form of world model, and we need to
   encourage these spaces to emerge organically." (4) "We prefer the
   deep type of learning over memorization." (5) Simple first, then
   complex: "Learn to read 'see spot run', then Plato. Not the other way
   around." A result against a conviction is "not yet", with what was in
   the way. Never propose teaching the complex task first as a method.
2. **What to optimise, in order.** Learning efficiency (learning compute
   ratio and exposures to learn), then the memory ratio, then the
   expected cost to answer. Answering more cheaply than single-task
   networks is not a goal now.
3. **Search, not only hand-written rules.** "I want this to be an evolved
   rule... run lots of experiments, and do lots of investigations to see
   what works, and heat seek on what we empirically see works. We need
   to balance following a gradient vs. coming up with refutable
   hypotheses." The three core ideas may be replaced if a search finds
   better rules.
4. **"A informs B" if, once A is learned, B takes fewer exposures.** It
   is measured, against an unrelated true task as control. "Builds on"
   is how tasks are written; do not use one word for the other.
5. **Tens of exposures is not the aim for tasks such as adding.** The aim
   is the fewest we can reach. Few exposures alone is not deep learning
   (finding Q5): report different questions shown and held-back accuracy.
6. **An instruction must describe the task.** "Tasks need to be able to
   be used to build the semantic picture of the world." No bare task
   numbers.
7. **Answer neurons: as few as possible**, one channel for each different
   meaning of output, even when two are both whole numbers. The
   evaluator must know formally which output is in use.
8. **Outside hands may be used at first**, if declared, with what would
   remove them named. The goal is to remove them over time.
9. **Kinds of neuron stay parked**, except where a finding shows a task
   needs one. Two kinds of randomness neuron are filed (idea i364).
10. **Games have two directions.** Do the rules found at small scale hold
    at large scale (for example interleaving)? And general rules for
    learning adversarial games: fastest learning, strongest and most
    resilient players. Connect Four mastery is: no thinking ahead, beat a
    perfect player looking 6 or 8 moves ahead. "Deep MCTS is kind of
    cheating." Checkers is optional.
11. **Be paranoid.** "Please continue to be paranoid and revisit what we
    think was true."
12. **Think about real hardware.** Graphics processors are built for
    matrix multiplies; what do we give up and gain?

## Where round twelve left us

1. **The same wall four times.** A later task cannot call on what an
   earlier task learned: it is trained over the same neurons, and
   earlier tasks fade unless practised (findings Q1, Q3, Q7, Q8). Where
   the simpler thing was used directly, learning was far faster: true
   parts of four in a row first made the game 15 times cheaper (Q8),
   and reading an old task's answer made a new task 20 times faster
   (finding B1).
2. **Showing learned tasks again at growing intervals** cuts forgetting
   (slips 88 to 36; finding Q2). With all practice stopped, three
   quarters of tasks are forgotten.
3. **One program meets the rule of no outside hands** and learns every
   task, at 1.4 to 2.5 times separate networks in seconds; shared tasks
   are half forgotten without practice (Q3). Start from it:
   `growing_networks/work/oneprogram/op.py`.
4. **A curvature method (Levenberg-Marquardt) cuts showings to tens**
   on all 30 tasks tried, but does not raise held-back accuracy (Q5).
5. **The qualities of learning come apart**: the way that learned the
   rule best (grown with weight decay) was the least durable (Q7). In
   grown networks, spare room gave as much forward help as true
   knowledge; forward help always needs a control.
6. **A network can choose its own output channel** at small scale (Q4).
7. **Connect Four with no search** ties a perfect player looking 6 moves
   ahead and loses to one looking 8 (Q8).

## What to report in every experiment

- Exposures to learn (showings of each question and total), different
  questions shown and held-back accuracy where questions are held back.
- Learning compute ratio and memory ratio against separate networks given
  every trick the shared learner has, by formula and, where the code
  runs as a network, in seconds.
- Forward help always beside an unrelated-task control; durability as the
  amount above the commonest-answer share; the qualities separately.
- The ten questions of section 0, answered yes or no. Declare every
  outside hand and what would remove it.

## Rules for every agent this round

1. The rule of no outside hands, and the rule that tasks must be true.
2. Never stop programs by name: no `pkill`, no `killall`, no `pkill -f`.
   `kill` only a process number you started and wrote down.
3. Write only inside your own folders. Do not commit or push. The
   coordinator commits.
4. Register each experiment before it runs, with a prediction written
   before any result is seen. Say if you tuned first.
5. Use only the seeds your brief names.
6. Write for a reader who was not there: full sentences; name the thing
   tested; explain each technical word where used; say what kind of
   number each number is and whether it is good or bad; hypothesis and
   the finding it rests on before the result; date every document
   `YYYYMMDD`.
7. Use the terms of the table "One name for each thing" in
   `wiki/Glossary.md`. A task is "learned", never "mastered".
8. Say what was designed and what was found.
9. Name one command, under ten minutes, that accepts other random starts,
   overwrites no registered file, cleans up after itself, and would most
   quickly show you wrong.
10. Keep a short `notes.md`. Leave nothing running. Never put weight files
    in git.
11. Shell: pass the working directory through the shell tool's own
    setting; write long commands into a script file and run it with
    `bash`; pin every run with `taskset -c <core>` and
    `OMP_NUM_THREADS=1`.

## Who is doing what

| Agent | Question | Logical cores | Seeds |
|---|---|---|---|
| `searchrules` | Can a search over the learner's rules find rules that learn faster and more durably than the hand-written ones? | 0 | 13000 to 13099 |
| `deepshallow` | Which rules of teaching give learning that both learns the rule and lasts, instead of memorising or fading? | 1 | 13100 to 13199 |
| `callon` | If a later task can call on an earlier task's answer, does simple-first then inform the complex task, on the task bank? | 2 | 13200 to 13299 |
| `embeddings` | Can an embedding space for inputs, instructions and answers emerge and grow, and does its structure predict which tasks inform which? | 3 | 13300 to 13399 |
| `channels` | A formal output channel scheme with as few answer neurons as possible, where different meanings get different channels | 4 | 13400 to 13499 |
| `lookahead` | How far ahead can the Connect Four network see with no search, what limits it, and does a learned world model help? | 5, 6 | 13500 to 13599 |
| `adversarial` | General rules for learning adversarial games, and do small-scale rules (spaced revisits, cheap parts first, choosing the next game) hold in games? | 7 | 13600 to 13699 |
| `recheck` | Do older headline findings still hold when rebuilt in the one program that meets the rule of no outside hands? | 9 (shares a real core with `deepshallow`; keep runs short) | 13700 to 13799 |
| `hardware` | How would this run on real hardware, and how much efficiency do we give up against plain matrix multiplies? | 8 (light; shares a real core with `searchrules`) | 13800 to 13899 |
| `sources` | What the literature says on emergent embeddings, world models, curricula and the methods we now use | none | none |
