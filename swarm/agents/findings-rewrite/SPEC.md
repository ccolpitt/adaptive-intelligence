# Rewriting `wiki/Findings.md`: the specification

The project owner has read `wiki/Findings.md` and asked for it to be
rewritten from start to end. This page is the specification every writer
follows. The coordinator assembles the parts.

## What the owner said (quoted)

- "For each finding, I want to see the hypothesis, a brief description of
  the situation in research (were we hitting a wall, were we making
  progress, what was the goal of research?), the experiment design, and
  results, and so what."
- "In this entire doc, do NOT rely on the user knowing terms in the
  glossary." The owner's example of what is wrong now: *"Evidence.
  Freezing alone: never (0 of 20 runs, gr009, gr012). A 'rethink' before
  adding a node (re-teach all tasks so far together): three nodes on 19 of
  20 runs..."* with the comment: "Freezing alone - freezing what? This is
  so jargon-ey, I can barely read."
- "Add date and time of the finding."
- "In new hypotheses, please cite the finding you use to defend your
  hypothesis."
- "Please make a distinction between what we really believe has to be
  true, and are not willing to un-believe despite experimental results."
- About a finding titled "Negative. One network climbing a ladder of 16
  tasks cost more than 16 separate networks": "this is defeatist thinking.
  Keep pressing here."
- "Every sentence needs to be a complete grammatical sentence. Add links
  within the document if they aren't there. Define all terms."

## What the project holds to be true

These are convictions. An experiment that goes against one of them is
read as "this way of doing it does not work yet", never as "the idea is
wrong". A finding that bears on a conviction must say so, by its number.

- **Conviction 1 (the project owner, 13 December 2026).** If several
  skills share one set of neurons, skills will be learned faster, and with
  fewer neurons, than if each had its own network.
- **Conviction 2 (the project's central hypothesis).** A network that has
  learned related tasks learns the next related task with less work than a
  network starting from nothing.

Everything else is a **working hypothesis**: something we test and will
drop if the evidence goes against it (for example: a vector stored at
every neuron helps; easier tasks first makes harder tasks cheaper;
freezing is better than leaving weights open).

## The words every writer must use the same way

Explain each of these in a few words the first time it appears **in each
finding**. A reader may open the document at any finding.

| Word | Meaning to give |
|---|---|
| network, neuron, hidden neuron | A network is made of neurons; a hidden neuron sits between the inputs and the answer. Network size is counted in hidden neurons. Use "neuron" throughout; older text says "node" |
| weight | The number on a connection between two neurons; training changes weights |
| skill, task, question | A skill is a family of related tasks. A task is one member. A question is one set of inputs with its right answer |
| learned | A task is learned when the network answers every one of its questions correctly. Never say a task was "mastered" |
| mastery | Belongs to a skill: accuracy on tasks of the skill that were held back from training |
| held back | Kept out of training and used only for testing |
| run, seed | A run is one training from one random start. A seed is the number that fixes the random start. Prefer "10 of 10 runs" and say "from different random starts" |
| compute | Multiplications and additions actually performed, in training and in tests |
| memory | The number of stored numbers needed to keep the network. Never use "memory" for anything else |
| work | Compute and memory together, weighted 60 to 40 |
| separate networks | One small network per task; what a shared network is compared with |
| the ratio | Compute of one shared network divided by compute of separate networks for the same tasks. Below 1 means the shared network was cheaper |
| weights left open | While a new task is learned, any weight may change, including those old tasks depend on |
| lessons (older text: mixed lessons) | Practice on old tasks while a new task is being learned |
| freezing | Locking the weights that lead into neurons old tasks depend on, so that learning a new task cannot change them. Always say what is frozen |
| growing | Adding a hidden neuron when learning has stopped improving |
| activation function | The curve a neuron applies to the sum of its inputs (tanh, ReLU, sigmoid) |
| gate | A switch on a neuron: its output is multiplied by a number set by something else, such as which task is being asked. A hard gate is exactly 0 or 1 (or -1) |
| product neuron | A neuron that multiplies two sums of its inputs, where an ordinary neuron only adds |
| softmax group | A group of neurons whose outputs are made to add up to one, so they act as shares of attention |
| nested tasks | Tasks where each contains the one before, such as the four bracket tasks |
| task ladder | The 16 tasks, easiest first: copy, not, and, or, same, different, a three-term expression, equal, less, one more, add, a calculator task, and four bracket tasks |
| bracket tasks | Four tasks of working out expressions with brackets, named bracket task 1 to 4. Write "bracket task 3", not "B3", because finding numbers also start with letters |
| agent | One AI session given one written question to investigate |
| coordinator | The AI session that briefs the agents and repeats one main result of each from random starts the agent did not use |

## The form of every finding

Keep each finding's existing number (A1, K4, and so on); other documents
cite them. Write each finding exactly in this form.

```
<a id="k4"></a>
### Finding K4. <One complete sentence that states what was found.>

| | |
|---|---|
| **When** | <date and time in UTC that the result was reported, e.g. "13 December 2026, about 14:40 UTC">; round <n> |
| **Outcome** | <one of: Supports conviction 1 / Not yet (conviction 1) / Supports the hypothesis / Against the hypothesis / Mixed / A fact about method> |
| **How sure** | <Solid / Fair / Thin>, with the reason in one sentence |

**Where the research stood.** Two to four sentences. What were we trying
to achieve at that point? Were we stuck, or making progress? Which earlier
finding led here? Link it, as [finding A3](#a3).

**Hypothesis.** One or two sentences: what we expected and why. Cite the
finding that the expectation rested on, with a link. If there was no
hypothesis (a measurement, a check), say "This was a measurement, not a
test of a hypothesis" and say what was being measured.

**Experiment.** What was done, in plain steps, so that a reader could
picture it: the tasks, the network, what was varied, what was compared
with what, how many runs. Every term explained in place.

**Result.** The numbers, each with what it counts. A small table is
welcome when two or more things are compared; every column header must
say what the cells hold. Include the coordinator's repeat if there was
one, and say whether it agreed.

**So what.** What this changed in what we believe or do. If the result
goes against conviction 1 or 2, say what was in the way and which later
finding moved it (with a link), or what should be tried next.

**Records.** Experiment identifiers and script paths, for someone who
wants to look them up. This is the only place identifiers such as `gr022`
or `exp-052` appear.
```

## Rules

1. **Every sentence is a complete grammatical sentence**, including in
   tables where a cell holds more than a number or a short label. No
   fragments such as "Freezing alone: never (0 of 20 runs)".
2. **No term without its explanation in the same finding.** If you write
   "frozen", say what was frozen. If you write "a rethink", say what was
   re-taught. If a term is not in the table above, explain it or do not
   use it.
3. **Keep every number that the present finding states.** Do not round
   differently, and do not add a number you cannot find in
   `wiki/Findings.md`, a handoff in `swarm/agents/*/`, `swarm/STATUS.md`,
   or the experiment records. If two sources disagree, say so in the
   finding.
4. **Get the design from the source.** The present findings often leave
   out how the experiment worked. Read the handoff of the agent that ran
   it (`swarm/agents/<name>/handoff*.md`, `notes.md`), the round rules
   (`swarm/ROUND3.md` to `swarm/ROUND9.md`), `wiki/The ladder climb.md`,
   `wiki/Tasks and skills.md`, `wiki/Connect Four.md`, and the script
   named in the finding.
5. **Date and time.** Look the experiment up in
   `growing_networks/records/experiments.jsonl` (search for its
   identifier and read the time fields), or in the board
   (`.venv/bin/python swarm/protocol.py read --last 400`), or, for game
   and picture experiments, `.worktrees/games/store/registry/experiments.jsonl`.
   If no time is recorded, give the round and its date from the table
   below and write "time not recorded".
6. **Framing of results that go against a conviction.** Title them as
   what was found and what was in the way, for example "One network taught
   16 tasks in turn cost 5.7 times as much as 16 separate networks,
   because every task was connected to every old neuron". Outcome: "Not
   yet (conviction 1)". Never "Negative" alone.
7. **Links.** Whenever a finding mentions another finding, link it:
   `[finding L4](#l4)`. The anchor is the finding number in lower case.
8. **Plain words.** No filler, no praise, no "robust", "leverage",
   "landscape", "key insight". Say "activation function". Say "neuron",
   not "node". Standard names are fine when explained: loss, accuracy,
   gradient, cross-entropy.
9. **Length.** As long as the form needs and no longer. Most findings
   will be 200 to 450 words.
10. **Do not edit any existing file.** Write only your own output file.

## When the rounds ran (UTC)

| Round | Started | Finished |
|---|---|---|
| One and two | 12 December 2026, 00:44 | 12 December, 05:10 |
| Three | 12 December, 10:28 | 12 December, 12:46 |
| Four | 12 December, 20:42 | 12 December, 23:07 |
| Five | 12 December, 23:20 | 13 December, 01:50 |
| Six | 13 December, 01:57 (stopped by a machine restart at 03:27; resumed 14:27) | 13 December, 15:45 |
| Seven | 13 December, 15:50 | 13 December, 17:55 |
| Eight | 13 December, 17:55 | 13 December, 19:50 |
| Nine | 13 December, 19:52 | 13 December, 21:25 |

Findings A1 to I3 and H1 to H3 come from rounds one to four; J from round
five; K from six; L from seven; M from eight; N from nine.

## The parts, and who writes each

Each writer produces one file in `wiki/findings-parts/`. A part file
starts with a `## Part N. <title>` heading and a short introduction (three
to six sentences): the question the part is about, where it stands today,
and which findings to read first. Then the findings, **in order of time**.

| Writer | File | Part and title | Findings |
|---|---|---|---|
| `fw1` | `part-01a.md` | Part 1. Sharing neurons between tasks (first half: rounds one to five) | A1, A2, A3, A4, A5, A6, B4, B5, B6, B7, J4, J7 |
| `fw2` | `part-01b.md` | Part 1, second half: the one-network milestone (rounds six to nine). No part heading or introduction; start with a `### ` sub-heading "The one-network milestone" and three sentences on what it is | K1, K4, L4, L5, L6, M4, M6, M7, N2, N4 |
| `fw3` | `part-02-07-08-09.md` | Part 2. Transfer: learning one task helps with a related one (B1, B2, B3, B8, J8). Part 7. Senses: seeing and hearing (I1, I2, I3, J9, K6, L3, M3, M5). Part 8. Toward language (K2, L1, M1, N1). Part 9. A model of the world (N5) | as listed |
| `fw4` | `part-03.md` | Part 3. How the network learns: loss, growing, removing, kinds of neuron | C1, C2, C3, C4, C5, C6, C7, C8, C9, J1, J2, J5, K5, L2, M2, N3 |
| `fw5` | `part-04-05-06.md` | Part 4. Telling the network which task is being asked (D1 to D7, J6). Part 5. What to practise, and when (E1, E2, E3, K3). Part 6. Searching for rules (F1, F2, F3) | as listed |
| `fw6` | `part-10-11.md` | Part 10. Connect Four and other games (G1 to G5, J3, K7, L7). Part 11. How we work (H1, H2, H3) | as listed |

Part 1 is where conviction 1 is tested, and Part 2 is where conviction 2
is tested. Their introductions must say so, and must say plainly how far
the evidence has come and what is still in the way.

## When you finish

Reread your file once as the owner would: is every sentence complete, is
every term explained where it is used, does every finding have all seven
blocks, does every number match its source, does every mention of another
finding have a link? Then write a short note,
`swarm/agents/findings-rewrite/<writer>-note.md`, listing anything you
could not find (a date, a design detail) and any place where sources
disagreed.
