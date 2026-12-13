# Round six: rules and direction

Read `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md` and
`swarm/ROUND5.md` first, then this page. Where they disagree, this page
wins. Then read section J of `wiki/Findings.md`, the page
`wiki/From skills to language.md`, and the Glossary entries "task ladder",
"solver ladder", "gate", "feeds", "fires" and "the one-network milestone".

## Where round five left us

Each of these comes from an experiment with a recorded verdict, and the
coordinator repeated one headline of each on other seeds.

1. **The shared network is version 0.3** (`growing_networks/core/network.py`).
   It has an activation function per neuron (tanh, ReLU, sigmoid, identity),
   connections with a delay, the gate, cross-entropy, and counts of compute
   and memory. Use it where practical. Private code is allowed; say so.
2. **One shared answer neuron keeps every task** taught one after another,
   with a gate from -1 to +1, open weights and mixed lessons at a fixed
   size. It stores 0.4 times the numbers of separate networks and spends 10
   to 40 times the compute (`cmb001` to `cmb005`).
3. **The task ladder costs 1.6 times the compute of separate networks at
   best** (`l006` to `l009`). The three large bracket tasks are 99% of the
   compute and take about 8,000 training steps each with or without earlier
   neurons. Reuse saves neurons, not steps. Cross-entropy alone cut the
   climb from 99 hidden neurons to 30.
4. **With weights left open, an earlier task did cut steps**: B3 took 362
   steps after B1 and B2 against 1,300 alone. A control with shuffled B1
   answers took 788, so about half of that is a general warm start (`b003`).
5. **A gate set by the operators did not make the bracket tasks cheaper**,
   and the network did not choose the operators as gates (`b001`, `b002`).
6. **A skill can be mastered from instructions**: 0.99 on held-back tasks
   with 114 of 144 tasks trained. The network could not learn the structure
   of the instruction for itself, and node vectors used as keys did no
   better than a plain gate (`i002` to `i010`).
7. **A stored node vector is no better than recomputing it**, and watching
   which neurons are active is a coin toss in tanh networks, where no neuron
   is ever silent (coordinator's check, finding J2). In the gated networks of
   round five, 97 to 100% of hidden neurons fired for every task.
8. **The Connect Four champion fires sparsely without being asked** (12.6%
   of units per position, ReLU), and a network nine times smaller plays as
   well (finding J3).
9. **Mixed lessons hold a small game while Connect Four is learned, but
   slow Connect Four**, and the head start is not a saving (`exp-062` to
   `exp-065`).
10. **A reader that first finds the board reads it anywhere** (99% of boards
    from 100 pictures). A seeing curriculum of four easy patch tasks did not
    make board reading cheaper. Noise and lighting break the reader
    (`exp-075` to `exp-079`).

## The aim of this round

**The one-network milestone**: teach N skills to one network with less work
than N separate networks, every task still right. The project owner named
this a huge milestone and expects it to be reachable. Round five showed
where the cost is: training steps on the expensive tasks, and every neuron
firing for every task. So this round attacks both, and starts three longer
lines the owner asked for: tasks as streams of symbols (the road to
language), a learner that chooses its own next task, and a multiplying
circuit that could become attention.

## Defaults added in this round

All earlier defaults hold. In addition:

1. **Cross-entropy and the Adam optimiser are the defaults.** Squared error
   and plain steps are controls.
2. **Report the milestone ratio.** Any agent that puts several tasks on one
   network reports total compute (training, lessons and tests included) and
   memory against the same tasks on separate networks trained the same way,
   with the same optimiser and the same care in choosing sizes. Say plainly
   whether the ratio is below 1.
3. **Report firing.** A neuron fires on a question when its output is not
   zero (for tanh, when its size is above 0.05). Report the share of hidden
   neurons that fire per task, and the overlap between tasks of one skill
   and of different skills.
4. **Control for a warm start.** Any claim that an earlier task made a later
   one faster needs the control where the earlier task had shuffled answers.
5. **Baselines for mastery.** Any accuracy on held-back tasks is reported
   beside "always give the commonest answer" and "copy the nearest trained
   task".
6. **No recurrence by default.** Delayed connections are added only for a
   task that cannot be done without remembering earlier inputs, and the
   report says why it cannot.
7. **Words.** "Gate", not "steering". "The ladder" means the task ladder;
   the Connect Four yardstick is the "solver ladder". "Feeds" has the exact
   meaning in the Glossary.

## Reporting, git, the machine, ideas

Unchanged. Full sentences for a reader who was not there: what you did and
why, the result, what it means, what next. Say what every number counts.
Give the command for every headline. Agents in the main folder do not
commit. One thread per process, on your own logical cores only. Ideas go in
`python swarm/ideas.py`. Never write weight files into git.

Register each experiment before it runs, with a prediction. Say how sure
you are, and name the one command that would most quickly show you wrong;
it should run in under ten minutes and accept seeds you did not use.

## Who is doing what

| Agent | Question | Logical cores |
|---|---|---|
| `milestone` | Can B1 to B4 be taught to one network for less compute than four separate networks, with weights left open? | 0 |
| `sparse` | With neurons that can be silent and a cost on activity, does each task fire a small part of the network, and does compute fall? | 1 |
| `streams` | Taught as a stream of symbols, do the tasks reuse what was learned from numbers, and do the symbols' vectors take on meaning? | 2 |
| `chooser` | Does a learner that picks its own next task by learning progress master the task ladder with less work? | 3 |
| `pointer` | Does a true product of two signals, or a pointer task, produce a multiplying circuit that pays for itself? | 4 |
| `games` | Standard training curves for Connect Four, and a sweep over design choices including random moves for the whole game | 5, 6, 7, 13, 14, 15 |
| `perception` | A seeing ladder that joins the number tasks, and a reader that survives noise and lighting | 11, 12 |
