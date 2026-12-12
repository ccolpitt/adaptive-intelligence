# Round five: rules and direction

Read `swarm/README.md`, `swarm/ROUND3.md` and `swarm/ROUND4.md` first, then
this page. Where they disagree, this page wins. Then read
`wiki/Findings.md` and the "Round four in seven sentences" at the top of
`swarm/STATUS.md`.

## Where round four left us

Six things are now known, each from an experiment with a recorded verdict.

1. **One set of outputs can serve every task**, when the task multiplies
   each hidden neuron by a number from -1 to +1 (a **signed gate**). Extra
   inputs do worse, and a multiplier from 0 to 1 fails. (`s001`)
2. **Tasks never trained on can be answered** when each task is described by
   an instruction built from parts that tasks share: 83% to 86% right with no
   extra training. A free label per task carries nothing. (`s009`, `s010`,
   `s002`)
3. **At a fixed size, open weights with mixed lessons keep tasks that
   freezing cannot fit.** Each step trains the new task and the two old
   tasks doing worst; old tasks are tested every 5 to 10 steps. While the
   network may grow, freezing is cheaper. (`ow001`, `ow007`)
4. **Hidden neurons reading hidden neurons halve the neurons the bracket
   tasks need.** But compute stays 2.4 to 2.7 times that of separate
   networks, because every task reads every old neuron. (`l005`, `l001`)
5. **A record at every neuron of which tasks lean on it is accurate**, and
   in its simplest form using it did not improve growth or protection.
   (`v001` to `v006`)
6. **Re-teaching all tasks together now and then is the only thing that
   moved old tasks onto newer neurons** and shrank the network. (`ow004`)

## The aim of this round

**Put the pieces together.** Each round-four result was found alone, in a
different agent's private code. The question now is whether they add up: a
network with fixed inputs and outputs, steered by instructions, with open
weights and mixed lessons, where each task touches only the neurons it
needs, that keeps everything and costs less than separate networks.

## Defaults added in this round

All of `swarm/ROUND4.md` still holds. In addition:

1. **Shared outputs with a signed gate** are the default way to put several
   tasks on one network. A separate output per task is the control.
2. **Fixed size is the default setting for any test of forgetting.** Give
   the network the number of hidden neurons that teaching all tasks
   together needs, and let it grow only as a named arm.
3. **Mixed lessons with tests every 5 to 10 steps** are the default way to
   keep old tasks. Freezing is the control.
4. **Instructions are built from shared parts** wherever a skill's tasks
   have parts in common.
5. **Report mastery of a skill**, on tasks held back from training,
   whenever a skill is claimed. "All tasks learned" is not mastery.
6. **Hold the result against separate networks.** For any network holding
   several tasks, report compute and memory against the same tasks learned
   by separate networks.

## Reporting, git, the machine, ideas

Unchanged from `swarm/ROUND4.md`. In short: full sentences for a reader who
was not there (what you did and why, the result, what it means, what next);
say what every number counts; give the command for every headline; agents in
the main folder do not commit; one thread per process on your own logical
cores; ideas go in `python swarm/ideas.py`.

One addition. **Say how sure you are, and what the coordinator should
re-run.** In round four the coordinator's own repeat of one result agreed on
two runs of three, not the ten of ten reported. Name the one command that
would most quickly show you wrong.
