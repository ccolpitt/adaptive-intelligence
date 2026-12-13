# Round seven: rules and direction

Read `swarm/README.md` and `swarm/ROUND3.md` to `swarm/ROUND6.md` first,
then this page. Where they disagree, this page wins. Then read section K of
`wiki/Findings.md` and the Glossary entries "task ladder", "gate", "feeds",
"fires" and "the one-network milestone".

## Where round six left us

Each of these has a recorded verdict, and the coordinator repeated one
headline of each on seeds the agent did not use.

1. **The one-network milestone was reached on four tasks.** One network
   taught the bracket tasks B1, B2, B3, B4 in turn, with weights left open,
   used 0.71 times the compute of four separate networks (0.85 with each
   side at its own best learning rate; 0.78 with lessons only on tasks that
   have slipped). Easy-to-hard order is what pays, and it is reuse, not a
   warm start (`ms001` to `ms004`, finding K1).
2. **On the whole task ladder one network is about even**: 1.03 times 16
   separate networks, with a shared network of 72 hidden neurons and a
   learner that skips tasks already learned. Not yet below 1
   (`growing_networks/work/coordinator/ladder_ratio.py`, finding K3).
3. **Choosing the next task beats a fixed order**, mostly by not training
   tasks already learned (`ch001` to `ch004`).
4. **A neuron that multiplies two weighted sums (a product neuron) halves
   the network** on the pointer task, the calculator and B1, and a network
   given both kinds keeps only product neurons. It fails on B2, and a growth
   rule chose it only a third of the time. A softmax group answers held-back
   pairings, but was built by hand (`p001` to `p007`, finding K5).
5. **With ReLU neurons, a hard gate per task and a small cost on activity,
   about 8% of a shared network fires per question**, and watching which
   neurons fire identifies a task's neurons better than any stored vector.
   Compute per question is still 1.1 to 1.8 times separate networks,
   because a silent ReLU neuron still pays for the sum that found it
   silent. Regions did not follow skills (`sp001` to `sp003`, finding K4).
6. **Symbols take on the meaning of numbers.** The learned vectors of digit
   symbols line up in order of value for tasks that need order. Symbols
   alone cannot answer a sum never seen; symbols fitted onto a network that
   knows numbers answer about half (`st001` to `st006`, finding K2).
7. **Counting from pictures joins the number tasks with no new labels**
   (93.5%). A count never shown cannot be given, because the answer code
   has one output per count. Easier seeing tasks first did not help, for
   the third round (`exp-090` to `exp-095`, finding K6).
8. **Connect Four designs could not be told apart at 3,000 games**: four
   runs of one design ranged from 0.077 to 0.219 (finding K7).

## The aim of this round

**Take the milestone from four tasks to many, and find out where it stops.**
Three agents work on that directly: the whole ladder, tasks that are not
nested inside one another, and neurons that cost nothing when silent. Two
build toward language and attention: deeper products, and a small language
of arithmetic. Two keep the games and seeing lines honest.

## Defaults added in this round

All earlier defaults hold. In addition:

1. **Weights left open, easy-to-hard order, lessons only on tasks that a
   test shows have slipped, and no training of tasks already learned** are
   the default way to teach tasks one after another.
2. **Tune both sides.** Any milestone ratio is reported with the size and
   the learning rate of each side chosen the same way, on tuning seeds, and
   with the size grid wide enough that the best size is not at its edge.
   Report the ratio on at least ten seeds not used for tuning, with the
   count of runs below 1.
3. **Product neurons are an allowed building block.** The exact definition
   and gradient are in `growing_networks/work/pointer/pnet.py`. Adding-only
   is the control.
4. **Watching which neurons fire is the default way to say which neurons a
   task uses**, on networks whose neurons can be silent. Stored node
   vectors are no longer a default.
5. **At least four runs per design** for anything on Connect Four, and no
   difference inside the spread of same-design runs is reported as real.
6. **Number answers use a code that carries order** wherever a task may be
   asked about a number it has not seen.

## Reporting, git, the machine, ideas

Unchanged. Full sentences for a reader who was not there: what you did and
why, the result, what it means, what next. Say what every number counts.
Give the command for every headline. Register each experiment before it
runs. Agents in the main folder do not commit. One thread per process, on
your own logical cores only. Ideas go in `python swarm/ideas.py`. Never
write weight files into git. Say how sure you are, and name one command
under ten minutes, accepting other seeds, that would most quickly show you
wrong. Write a short `notes.md` as you go, so that a restart loses little.

## Who is doing what

| Agent | Question | Logical cores |
|---|---|---|
| `ladder16` | Can all 16 tasks of the task ladder go on one network for clearly less compute than 16 separate networks? | 0 |
| `unrelated` | Does the milestone hold for skills that are not nested inside one another, and where does it stop? | 1 |
| `router` | Can a neuron that is not needed cost nothing at all, so that a shared network is cheaper per question? | 2 |
| `products` | Do stacked product neurons learn B2 to B4, and can a growth rule be made to choose them? | 3 |
| `language` | Can one network learn a small language of arithmetic by predicting the next symbol, and does what one kind of sentence teaches help another? | 4 |
| `games` | With four runs per design, does the random draw for 4 moves beat 12, and is there a yardstick with less noise? | 5, 6, 7, 13, 14, 15 |
| `perception` | With an answer code that carries order, can a count never shown be given, and do shapes and colours compose? | 11, 12 |
