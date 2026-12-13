# Round eight: rules and direction

Read `swarm/README.md` and `swarm/ROUND3.md` to `swarm/ROUND7.md` first,
then this page. Where they disagree, this page wins. Then read section L of
`wiki/Findings.md` and the Glossary entries "task ladder", "gate", "feeds",
"fires" and "the one-network milestone".

## Where round seven left us

Each of these has a recorded verdict, and the coordinator repeated one
headline of each on seeds the agent did not use.

1. **The one-network milestone is reached on the whole task ladder,
   narrowly.** All 16 tasks on one network of 64 hidden neurons cost about
   0.85 times the compute of 16 separately tuned networks, below 1 on 33 of
   40 runs, with 0.35 times the stored weights. Easy-to-hard order, room to
   spare and shared answer neurons are what pay (`l16-001` to `l16-004`,
   finding L4).
2. **It holds only for nested tasks.** Different operations on the same two
   numbers cost 2.3 times separate networks at 2 tasks, 4.7 at 4, 13 at 8
   and 49 at 16. Four different skills cost 8.8 times. The cost of keeping
   old tasks right grows faster than the number of tasks (`ur001` to
   `ur005`, finding L6).
3. **Gates make silence free, but sparse is not shared.** A task can switch
   off 96% of a shared network before anything is computed, and regions
   then follow skills. Each task still keeps about as many neurons as it
   needs alone, so compute per question is 1.2 times separate networks.
   Freezing the incoming weights of neurons that old tasks use kept 16 of
   16 old tasks with no lessons (`r001` to `r005`, finding L5).
4. **Two layers of product neurons halve the large bracket tasks** (8, 10
   and 6 hidden neurons on B2, B3, B4 against 16, 24 and 16), and a growth
   rule scored on loss fall per unit of work chooses them by itself. In the
   one-layer ladder network they did not help (`pr001` onward, finding L2).
5. **A network with room memorises; a squeezed one finds a rule.** On a
   small language of arithmetic, 20 hidden neurons answered 0.04 of
   held-back sums and 4 hidden neurons with weight decay answered 0.42
   (`lg001` to `lg012`, finding L1).
6. **The form of the answer and of the input decides what can be answered
   unseen.** One number as the answer gives a count never shown (75.7%
   against 2.2%). A shape reader that cannot see colour names a
   shape-and-colour pair never shown (87% against 8%). That separation was
   designed, not found (`exp-096` to `exp-101`, finding L3).
7. **Connect Four sweeps are paused**: twice now, designs could not be told
   apart (finding L7).

## The aim of this round

**Make one network pay for tasks that are not nested.** Round seven showed
two extremes. Sharing everything is cheap for nested tasks and ruinous for
the rest. Separating everything with gates costs about 1.2 times separate
networks whatever the tasks. The learner the project needs does each where
it fits: it reuses neurons where a new task builds on old ones and takes
fresh, protected neurons where it does not. Two agents work on that, one
pushes the ladder further, two follow the road to language, and two widen
the senses.

## Defaults added in this round

All earlier defaults hold. In addition:

1. **Report the ratio as tasks are added**, not only at one number of
   tasks. A method that is below 1 at 4 tasks and rising is not a result.
2. **Report accuracy on held-back questions for every size tried**,
   wherever a task has questions to hold back. Small networks may answer
   what large ones memorise.
3. **Say what was designed and what was found.** If a result depends on a
   separation, a code or a circuit that a person chose, say so in the first
   paragraph.
4. **Both ways of keeping old tasks are allowed**: lessons with weights
   left open, and freezing the incoming weights of neurons old tasks rely
   on. Report which was used and what each costs. The project owner is
   undecided between them and wants the evidence.

## Reporting, git, the machine, ideas

Unchanged. Full sentences for a reader who was not there: what you did and
why, the result, what it means, what next. Say what every number counts.
Give the command for every headline. Register each experiment before it
runs. Agents in the main folder do not commit. One thread per process, on
your own logical cores only. Ideas go in `python swarm/ideas.py`. Never
write weight files into git. Say how sure you are, and name one command
under ten minutes, accepting other seeds, that would most quickly show you
wrong; it must not overwrite your registered result files. Keep a short
`notes.md` as you go.

## Who is doing what

| Agent | Question | Logical cores |
|---|---|---|
| `decide` | Can a learner that chooses, task by task, between reusing neurons and taking fresh protected ones stay at or below separate networks for every kind of task? | 0 |
| `scaling` | Why does the cost of keeping old tasks right grow faster than the number of tasks, and what makes it flat? | 1 |
| `deepladder` | With two layers of product neurons, tuned on both sides, does the whole ladder fall clearly below separate networks? | 2 |
| `squeeze` | Does minimising work make a network answer questions it has not seen, across kinds of task? | 3 |
| `stream` | Can the small language of arithmetic be learned one symbol at a time, and what does that cost? | 4 |
| `hearing` | A first ladder of hearing tasks, joined to the number tasks | 5 |
| `binding` | Can a network find for itself the separation that lets it name combinations never shown? | 6, 7 |
