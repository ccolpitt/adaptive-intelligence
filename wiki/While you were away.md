# While you were away

This page is for the project owner to read first after a break. The newest
period is at the top. Every entry is written to be understood by itself:
it says what we wanted to know, why, what was done, what happened, and what
it means. Decisions the coordinator took, and decisions waiting for the
owner, are listed separately.

The coordinator adds an entry whenever a round of experiments closes, and
whenever something happens that the owner should know about (a mistake, a
machine problem, a change of plan).

## Words used on this page

These are explained again where they first matter, but here they are in one
place.

| Word | What it means here |
|---|---|
| Network, neuron | A network is made of neurons. A **hidden neuron** sits between the inputs and the answer. The number of hidden neurons is how we say how big a network is |
| Task, question | A **task** is one small exact job, such as "add two numbers from 0 to 3". A **question** is one set of inputs with its right answer, such as "2 and 3 gives 5". Every task has a complete list of questions |
| Learned | A task is learned when the network gets every one of its questions right |
| Held back | Kept out of training and used only for testing, to see whether the network can answer something it was never shown |
| Run, seed | A network starts from random numbers. A **seed** is the number that fixes which random numbers it starts from. A **run** is one training from one seed. "10 of 10 runs" means the experiment was repeated ten times from ten different random starts and worked every time |
| Agent | One AI session given one written question to investigate for about two and a half hours |
| Round | A group of six or seven agents working at the same time on different questions |
| The coordinator's rerun | After an agent reports, the coordinator repeats one of its main results on seeds the agent did not use, to check it |
| Compute | The number of multiplications and additions the computer actually does, in training and in testing |
| Memory | The number of numbers that have to be stored to keep the network |
| Separate networks | The simple alternative to one shared network: give every task its own small network. This is what one shared network has to beat |
| The ratio | Compute of one shared network, divided by compute of separate networks for the same tasks. Below 1 means the shared network was cheaper. 2 means it cost twice as much |
| The one-network milestone | Getting that ratio below 1 with every task still learned. The owner named this as a major goal |
| Weights left open | While a new task is being learned, any part of the network may change, including parts old tasks depend on |
| Lessons | Practice on old tasks while a new task is being learned, so the old tasks are not lost |
| Freezing | Locking the parts of the network that old tasks depend on, so learning a new task cannot change them |
| Nested tasks | Tasks where each one contains the one before it. The four bracket tasks are the example: working out `(a op b) op c` contains working out `a op b` |
| Gate | A switch on a neuron. Something else in the network multiplies the neuron's output by a number: 1 leaves it alone, 0 switches it off, -1 turns it upside down. A **hard gate** can only be exactly 0 or 1 (or -1) |
| Product neuron | A neuron that multiplies two sums together instead of only adding things up |
| Softmax group | A group of neurons made to share out a total of 1 between them, so they act as "how much attention to give each item" |

---

## 16 December 2026, 09:30 UTC: your rulings of 09:10 UTC are recorded. Round fourteen needs nothing more from you

Nothing is running. No experiment was run for this entry; it records
what you ruled and what the coordinator changed in the documents.

| Your point | What is now written | Where |
|---|---|---|
| Connect Four: parity with a program that plays perfectly looking 8 moves ahead | That is the definition of Connect Four mastery: a share of points of 0.5 (a win counts 1, a draw a half), with one look and no search, against the perfect player looking 8 single moves ahead. "8 of the network's own" is dropped | `wiki/Glossary.md`; note in finding R9 |
| Separate channels for different meanings are allowed, not required | Rewritten so. One whole-number output for every whole-number answer is the preferred end if it works | `wiki/Formal definitions.md`, section 2b and the rulings table |
| A float; more answer neurons later | Output types are an open list. Today: whole number, yes or no, one of n. A decimal number is added when a true task needs it (estimating pi) | Section 2b, the table of output types |
| The task must not tell the network which output neuron to use | Written as not allowed | Section 2b, the table on outside hands |
| The evaluator expects a type or set of types, never a neuron | Acceptable forms are now a set of output types. Your Connect Four example (one whole number, or seven booleans) is the example | Section 2b |
| The network says which channel is its output; explore the protocol and whether it can be learned | The protocol as it stands today is written down. The open question goes to a round fourteen agent, `protocol` | Section 2b; `swarm/ROUND14-plan.md` |
| Right channel with a wrong answer is better than a wrong channel | Written as the reward's ranking. Finding R5 already tested a reward of this kind: no task ended on a wrong channel in 44 runs, against 8 of 44 runs without it | Section 2b |
| A new output type may be added by an outside hand | Written as an allowed outside hand, with the aim that the network adds it by a rule | Rulings table, section 0 |
| Locking: you do not like it | Locking is a comparison arm only in round fourteen, and every arm reports network size | Rulings table; agent `protect` |

**One correction the coordinator made to finding R5** (labelled "the
agent made an assumption that does not hold, and more investigation is
needed"). Finding R5 said its result showed that different meanings need
different channels. It does not show that. The experiment compared a
game move written on the same whole-number neuron as sums (24% of
held-back positions given a perfect-play move; higher is better) with a
move written on one of nine booleans (84%). A move on a whole-number
neuron of its own was never tried. So we do not know whether sharing the
neuron did the harm, or writing a move as a number did. Your ruling does
not depend on it, and the missing arms are in the brief of `protocol`.

**Where Connect Four stands against your target.** The champion alone
scores 0.448 against the perfect player looking 8 single moves ahead
(0.5 is level; below is losing). Networks taught only the wins and
losses a deeper search can prove score 0.50 to 0.54 on the agent's
games and 0.49 to 0.52 on the coordinator's check, with noise of about
0.04 and two random starts. That is level within noise, not yet
confirmed. The agent `breadth` is to confirm it and go further.

**Decisions waiting for you.** None. Round fourteen starts by itself at
22:00 Pacific time on 16 December (06:00 UTC on 17 December).

**The push to `main`.** Only you can do it:
`git push origin research:main` from
`/local/home/cmcol/projects/adaptive-intelligence`.

---

## 16 December 2026, 04:25 UTC: round thirteen is closed. Connect Four with no search (finding R9). The plan for round fourteen

Round thirteen is closed: ten agents, none failed, about 290 credits.
Nothing is running. The summary table of the round is in the entry just
below this one. Round fourteen is scheduled for 22:00 Pacific time on
16 December (06:00 UTC on 17 December). Its plan is
`swarm/ROUND14-plan.md`; change anything in it before then.

### How far Connect Four sees with no search (agent `lookahead`, finding R9)

**What you asked.** "The NN can look ahead magically N moves... see how
far that is, and report back. See whether there is a limit."

A note on words first, so the numbers cannot be misread. "Looking 8
ahead" below means 8 single moves, counting both players' moves in
turn. If you meant 8 of the network's own moves, that is 16 single
moves, and it has not been tested. Please say which you meant.

The champion picks each move with one look and no search. Share of
points: a win is 1, a draw a half; 0.5 is level. 268 games each.

| Perfect player looks ahead by | Champion's share of points | Verdict |
|---|---|---|
| 2 single moves | 0.636 | Ahead, but less than expected |
| 4 | 0.618 | Ahead |
| 6 | 0.524 | Level |
| 8 | 0.448 | Behind |
| 10 | 0.427 | Behind |

So the network alone plays like a perfect player looking 6 to 7 single
moves ahead.

**Training it to see further, still with no search when it plays.**

| What the champion was taught | Share of points against the player looking 8 ahead (before: 0.448) | Good or bad |
|---|---|---|
| Every move a deeper search prefers | Fell | Bad |
| Only the wins and losses the deeper search can prove | 0.50 to 0.54 | Good: now level |
| With a small part that predicts the next board (a small world model) | No gain | No help |

The coordinator's check on the other half of the openings: the champion
0.474, the four trained networks 0.49 to 0.52. Same direction, a
smaller gain than the agent saw, close to the noise.

**What it means.**

1. Not mastered yet by your definition. Level with 8 single moves is
   the best so far, and it came from one cheap change.
2. **Teach only what is true.** Proven results helped. The deeper
   search's guesses beyond its own horizon hurt. That is your rule that
   tasks must be true, in a game.
3. The gap is breadth more than depth. On easy positions it rarely
   meets, the champion took an immediate win only 47% of the time.
4. The world model tried here was a small add-on. Practising inside a
   learned model, as in the Dreamer work you named, was not tried. That
   is still the real test of your hypothesis.

All 348 tests of the games code pass. The new games code is on the
`research` branch.

---

## 16 December 2026, 03:58 UTC: round thirteen is in, except one write-up. Start here.

All ten agents of round thirteen have reported. None failed. Nine are
written up as findings R1 to R8 and a literature note. The tenth,
`lookahead` (Connect Four with no search), stopped with a progress
report; the coordinator has sent it back to finish its last check and
write up. The round cost about 265 credits so far. Every main result
was repeated by the coordinator on random starts the agent did not use,
and every repeat agreed.

### The last result: a search over the learner's rules (agent `searchrules`, finding R8)

**What you asked.** "I want this to be an evolved rule... heat seek on
what we empirically see works."

**What was done.** The learner's rules were written as 20 parts that can
each be swapped: how to pick the next task, when to test, what to show
again, when to add neurons, and so on. A search changed a rule a little,
kept the best, and repeated, on 50 random starts. The best rule it found
was then tested against the best hand-written rule on 20 random starts
the search never saw. An **exposure** is one showing of one question.

| Measure | Rule found by the search | Best hand-written rule | Good or bad |
|---|---|---|---|
| Exposures to learn the 16-task ladder, in thousands | 99 | 245 | Good: 0.40 times |
| Exposures to learn 24 tasks of the task bank, in thousands | 139 | 268 | Good: 0.52 times |
| Share of early questions still right after more tasks | 0.96 and 0.86 | 0.90 and 0.78 | Good: more is kept |
| Compute | 1.24 times | 1 | A little worse |
| Hidden neurons at the end | about 165 | 61 to 92 | Bad: about twice as many |

It won on 20 of 20 random starts on both sets of tasks. The
coordinator's check on ten others: 0.43 and 0.59 times the exposures,
and a win on 19 of 20. That agrees.

**What the search did to your three core ideas.**

| Core idea | What the search kept |
|---|---|
| Pick the next task by progress | Kept, but with a random pick 40% of the time |
| Add neurons when stuck | Kept, but sooner and more at a time |
| Go back only to a task that slipped | Replaced: show every learned task again at regular intervals |

**Two cautions.** When the search was charged for neurons, most of the
gain went (0.83 to 0.92 times the exposures). So what it finds depends
on what the score charges for. And it did not measure accuracy on
held-back questions, so it does not say the learning is deep.

### Round thirteen in one table

| Agent | What it found | For your aims | Finding |
|---|---|---|---|
| `hardware` | Our way of switching neurons off costs about twice the time at our sizes, and pays from about 256 neurons wide | A design to build | R1 |
| `callon` | When a later task can read earlier answers, the simpler task informs the complex one on 13 of 51 pairs, against 5 | Good where the simple answer is a step of the complex one | R2 |
| `embeddings` | Number vectors line up by value when tasks need order; but the space did not speed learning | Half of conviction 3 | R3 |
| `recheck` | Six old findings rebuilt under your rule: "one network is cheaper" does not hold; four others hold in part | The milestone is corrected | R4 |
| `channels` | Three output channels, 14 answer neurons, serve 37 tasks and a game | A formal proposal for you | R5 |
| `deepshallow` | Learning that both learns the rule and lasts: reached in 60% of runs with two outside hands | Conviction 4 is reachable | R6 |
| `adversarial` | Spaced revisits keep four games on one network; random opening moves help | Mixed | R7 |
| `searchrules` | A search halved the exposures and kept more | Search works | R8 |
| `sources` | The literature on your new convictions | Three conditions for "simple first" | |
| `lookahead` | Connect Four with no search plays like a perfect player looking 6 to 7 moves ahead | Not finished | pending |

**The four things most worth your attention.**

1. **Forgetting happens at the outputs** (R6). A later task erases the
   answers an earlier task wrote. Protect those, and the rule that was
   learned also lasts. This joins up with the output channels (R5).
2. **"Simple first" works when the simple answer is a step of the
   complex one, and the complex task can read it** (R2). That more than
   doubled the pairs of tasks that are informed.
3. **Under your rule of no outside hands, one network is not yet
   cheaper than separate networks** on any comparison (R4). The
   milestone table is corrected.
4. **Search finds better rules than we write** (R8), if the score
   charges for the right things.

**Waiting for you.**

1. Whether the channels proposal (`swarm/agents/channels/proposed_2b.md`)
   replaces the present text of section 2b.
2. To update `main` on GitHub, run `git push origin research:main`
   yourself; the coordinator is blocked from pushing to `main`.

**Reminder, as you asked.** The demonstrations are in `demos/README.md`
and the pitch is idea i369.

---

## 16 December 2026, 03:52 UTC: deep learning reached, with two outside hands (finding R6); and rules for games (finding R7)

### Which rules of teaching give deep learning? (agent `deepshallow`, finding R6)

**Your conviction 4.** Deep learning over memorising. Here a run counts
as **deep** when it does two things: it answers questions it was never
shown (held-back accuracy well above always giving the commonest
answer), and it still answers the task after two other tasks are taught
with no practice (durability well above the same mark).

**What was done.** 27 rules of teaching, six tasks, ten random starts
each, then two more experiments on other random starts: 2,340 runs.

| Rule of teaching | Learns the rule | Keeps it with no practice | Share of runs that were deep |
|---|---|---|---|
| Large fixed network | Sometimes | No | 0 |
| Grown from one neuron with weight decay | Yes, in 82% of runs | No: nothing is kept | 0 |
| Any of the 27 rules the network follows by itself | | | At most 7% (bad) |
| Grown with weight decay, plus the two additions below | Yes | Yes | 60% (good) |

Weight decay is a small pull of every weight toward zero.

**The two additions.**

1. **Later tasks leave other answers alone.** When a later task is
   taught, it is scored only on the answer values it uses. It stops
   pushing down the answer neurons of values it never gives.
2. **The earlier task's neurons are locked.** Only new neurons learn the
   later tasks.

Neither worked alone. The coordinator's check on five other random
starts: 10 of 10 runs deep with both, 1 of 10 with the first alone, 0 of
10 with neither. That agrees.

**What it means.** Deep learning in your sense can be reached on these
tasks. It also shows where forgetting comes from. Locking hidden neurons
alone did nothing. The damage is done at the outputs: a later task
pushes down answers it never gives, and so erases what the earlier task
wrote there. This fits the channels result (finding R5).

**Two cautions.** Both additions are outside hands for now: the teacher
supplies each task's range of answers, and says when a later task
starts. And you dislike locking as a method. Here it is a diagnosis: it
shows what must be protected, and the next step is a rule by which the
network protects it for itself. It failed on two of six tasks, where
later tasks give the same answer values as the first.

### Rules for learning games (agent `adversarial`, finding R7)

**What you asked.** Do rules from small tasks hold in games, such as
interleaving? And what general rules make adversarial learning fast and
resilient?

| Question | Result | Good or bad |
|---|---|---|
| Does going back to learned games at growing intervals keep all four games? | Yes: all four held at once on 3 of 4 runs, against 0 of 4 without | Good |
| Does it make learning faster than four separate networks? | No: 32,480 games against 16,960 | Not yet |
| Does interleaving (one game in turn) speed learning? | No: all four held on 1 of 4 runs | Your guess is not supported here |
| Starting each training game from a few random moves | Reached the target in 1,600 games against 2,400 | Helps |
| An exploration rate that falls over time; learning from the end of the game backward | Tic-tac-toe never reached the target | Hurt |
| Playing against older copies of itself | No change | No effect |

The coordinator's check on four other random starts: random opening
moves were faster on 4 of 4 (1,280 to 1,920 games against 1,600 to
2,240). That agrees.

**One caution it found.** The score we train to is not the same as
strength. A network that plays 90% of positions correctly still took
only 0.26 to 0.38 of the points against a perfect player.

---

## 16 December 2026, 03:40 UTC: a formal answer on output channels (finding R5), and a first report on how far Connect Four sees without search

### Output channels (agent `channels`, finding R5)

**What you asked.** Answer neurons as few as possible. Different
meanings of output on different outputs, even when both are whole
numbers. A formal way for the evaluator to know which output is in use.
"Please experiment with this and propose a good answer."

**The proposal.** Every answer is of one **kind**, and each kind has
one **channel** (a group of output neurons with one way of being read):

| Kind of answer | Example | Channel |
|---|---|---|
| A quantity | A sum, a count, a remainder | One number neuron |
| A verdict | "Is a less than b?" | One yes-or-no neuron |
| A choice | Push left or right; which cell to play | Nine option slots (nine cells in three in a row) |

Three more neurons, one for each channel, say "I am answering here".
The channel in use is the one whose neuron is highest. The evaluator
reads only that channel, and marks the answer right only if it is the
channel of the task's kind and the value is true. That is 14 answer
neurons for everything.

| What was measured, on 37 tasks and one game taught to one network | Result | Good or bad |
|---|---|---|
| Runs in which every taught question went to the right channel, with no program naming it | 10 of 10 | Good |
| Runs in which all 37 tasks were fully right at once | 9 of 10 | Good |
| Unseen game positions played perfectly, with a separate choice channel | 84% | Good |
| The same, when a board move and a sum share one number neuron | 24% | Bad: your tenet holds |

The coordinator's check on ten other random starts agreed on the one
thing it tested: which training signal keeps a task off the wrong
channel (0 of 10 runs with a wrong channel against 2 of 10).

**Open.** For a kind of question never taught, the network matches the
words of the instruction, and can pick the wrong channel: untaught
yes-or-no questions about arithmetic went to the number neuron. And one
network cost 9 to 56 times the compute of 37 separate networks to teach,
counted by formula.

**Waiting for you.** The agent's full text is
`swarm/agents/channels/proposed_2b.md`. Its rules are added to section
2b of `wiki/Formal definitions.md` as amendments. Say if you want it to
replace the earlier text.

### How far Connect Four sees with no search (agent `lookahead`, not finished)

The agent stopped to report while two of its training runs were still
going. Its figures so far, which the coordinator has not yet repeated:

| The champion, one look and no thinking ahead, against a perfect player that looks | Share of points (0.5 is level) |
|---|---|
| 2 moves ahead | 0.636 |
| 4 moves ahead | 0.618 |
| 6 moves ahead | 0.524 |
| 8 moves ahead | 0.448 |
| 10 moves ahead | 0.427 |

So the network on its own plays like a perfect player looking about 6
to 7 moves ahead. It is also weaker than expected against shallow
players: it takes an immediate win only 47% of the time on positions it
rarely meets. Two ways of training it toward depth 8 made it worse, and
a third was still running. The coordinator will have the agent finish
and write up once the rest of the round has reported.

---

## 16 December 2026, 03:35 UTC: six old findings re-tested under your rule (finding R4). Please read this one: the milestone is corrected again

**What you asked.** "Please continue to be paranoid and revisit what we
think was true."

**What the agent named `recheck` did.** It took six older findings that
other results lean on, and rebuilt each in the one program that meets
your rule of no outside hands (finding Q3): the task arrives only as a
sentence on input neurons, all tasks share the same answer neurons, and
time is measured in seconds as well as counted by formula.

**The learning compute ratio** is the cost of teaching one shared
network divided by the cost of teaching separate networks, one for each
task. Below 1 means sharing was cheaper.

| Old finding | What it claimed | Rebuilt under your rule | Verdict |
|---|---|---|---|
| K1: four bracket tasks on one network | Ratio 0.71 to 0.85 (sharing cheaper) | 1.3 to 1.5 in seconds; cheaper on 0 of 40 runs | Does not hold |
| L4: the 16-task ladder on one network | Ratio about 0.85 | 1.65 in seconds; cheaper on 0 of 10 runs | Does not hold |
| K3: a learner that picks its next task | Cheaper than a fixed order, by skipping learned tasks | Cheaper by formula (0.83 times), dearer in seconds (1.16 times); nothing was ever skipped | Holds in part |
| E1: go back only to a task that slipped | As many tasks learned, for a fifth of the compute | As many tasks learned, for half the compute | Holds in part |
| C2: add a neuron when stuck, then remove | Learns what a small fixed network cannot; ends smallest | Growth holds (20 of 20 runs against 0 of 20). Removal reached the smallest size on 40% of runs | Holds in part |
| M2: small grown networks answer unseen sums | 0.3 more of unseen sums right than a large network | 0.155 more (0.43 against about 0.22) | Holds in part |

The coordinator repeated the first row on five other random starts:
every task learned, 1.23 to 1.63 times in seconds, cheaper on none.
That agrees.

**Why the two cost findings fail.** The old count charged the shared
network only for the inputs and answer neurons of the task in hand. A
program that obeys your rule computes every input and every answer
neuron on every question. In your two kinds of correction, all six are
"the agent made an assumption that does not hold, and more investigation
is needed". None is "the agent was wrong": no original number was shown
false under its original conditions.

**What this does to the milestone.** This is the third correction, and
each one came from making the comparison fairer.

| When | What we said about one network against separate networks, in the cost of teaching |
|---|---|
| 13 December | Cheaper: 0.71 |
| 13 December, later | 0.85 after fair tuning; then 2.0 to 2.64 against separate networks grown from small |
| 14 December | 0.85 to 0.88 with a rule for when to share, on four tasks (finding P1) |
| 16 December | Under your rule of no outside hands, and in seconds: not yet cheaper on any comparison we have |

Memory too: under your rule the one network stores 1.6 to 2.1 times the
numbers of separate networks on the bracket tasks, where we had said a
quarter to a third.

**What still stands.** Every task is learned on one network. Going back
only to what slipped loses nothing. Growing when stuck learns what a
fixed small network cannot. A bad order costs more.

**Not yet, and what is in the way.** A shared network pays for every
input and every answer neuron on every question, and nearly half of what
it stores is the record of which neurons are on (finding R1). The two
results that came out ahead, sharing by a quick test (finding P1) and
reading an earlier answer (finding R2), have not yet been rebuilt in the
program that meets your rule. That is the next thing to do.

**Decided by the coordinator.** The convictions table in
`wiki/Findings.md` and the milestone table on `wiki/Home.md` now carry
this correction.

---

## 16 December 2026, 03:28 UTC: an embedding space that emerges (finding R3). Half of your conviction holds; the other half is not yet

**Your conviction.** "Emergent embedding spaces are a form of world
model, and we need to encourage these spaces to emerge organically." An
**embedding** is a list of numbers that stands for a thing, so that
things with similar meanings get similar lists.

**What the agent named `embeddings` did.** It built one network in which
every symbol (each number, each word of the instruction, each answer)
has its own learned list of numbers, which starts short and grows. It
taught 37 tasks from the task bank, simple ones first, on 30 random
starts in all.

**The main measure.** The **order score** asks: are the lists for 3 and
4 closer together than the lists for 3 and 7? It runs from -1 to 1. A
score near 0 means the lists show no order of value.

| What was compared | Order score of the number lists | Good or bad |
|---|---|---|
| Lists the network learned | 0.55 | Good: the numbers lined up by value |
| The same list used whether a value is read or given as an answer | 0.64 | Best |
| Random lists that were never trained | -0.02 | None, as expected |
| Network taught only "are the two numbers the same?" | 0.04 | None: this task does not need order |
| Network taught only "is the first smaller?" | 0.76 | Strong: this task needs order |

The coordinator's check on five other random starts gave 0.55, 0.64 and
-0.20 for the first three rows. That agrees.

**What holds.** Structure that mirrors a true property of the world
does emerge by itself, and only when the tasks call for it. That is the
first half of your conviction, at small scale.

**What does not hold yet.**

1. The learned lists did not make learning faster. Random, untrained
   lists needed no more showings of questions.
2. Closeness in the space did not predict which task informs which. The
   link was slightly negative (-0.13, then -0.16). Tasks that share
   words but want different answers to the same inputs got in each
   other's way.
3. "True" and "on" did not end up alike.
4. The shared network cost more than separate networks: 2.1 times the
   showings and 1.6 times the stored numbers. Every run hit its limit of
   256 neurons, so it may simply have been too small.

**What it points to.** Using one list for a value whether it is read or
answered helped the network learn the rule (accuracy on held-back
questions rose on 16 of 20 random starts). And the result of finding R2
suggests what makes earlier learning useful to a later task: being able
to read an earlier answer, not merely being nearby in the space.

---

## 16 December 2026, 03:01 UTC: letting a later task read earlier answers (finding R2). Your "simple first" works where the simple answer is a step of the complex one

**Why this was run.** Last night's two-arm test (finding Q1) found that
the simpler task first helped on only about one pair of tasks in five.
The obstacle it named: the learner could not use the simpler task's
answer. The agent named `callon` removed that obstacle.

**What was built.** A network made of blocks, one block of neurons for
each task. A new block may read the question and the answers of earlier
blocks. Learning decides which earlier answers it uses; nothing outside
chooses. A block is locked once its task is learned.

**Your definition, as tested.** A informs B when B takes fewer
exposures after A than alone. An exposure is one showing of one
question. Two controls: an unrelated true task first, and a random
untaught block of the same size first (to measure what spare room alone
gives). A pair counts only if the simpler task clearly beats both.

| Measure, over the same 51 pairs as finding Q1 | Later task reads earlier answers | Last night's learner, which reads nothing | Good or bad |
|---|---|---|---|
| Pairs where the simpler task informs the complex one | 13 | 5 | Better |
| Pairs made clearly dearer by the simpler task | 2 | 17 | Much better |
| Pairs where the simpler task pays for itself in exposures | 20 | 7 | Better |
| Learning compute ratio against separate networks (below 1 is good) | 1.10 | not measured | Slightly bad |

**Where it worked.** Where the simpler task's answer is a step inside
the complex task's answer:

| Simpler task, then complex task | Exposures for the complex task, as a share of learning it alone (40 new random starts) |
|---|---|
| Count four inputs, then "is the count odd?" | 0.21 (good) |
| Which of two numbers is bigger, then "are they equal?" | 0.31 (good) |

The coordinator's check on twelve other random starts: the simpler task
clearly beat both controls on 8 of 9 pairs. That agrees.

**What it did not do.**

1. It is not yet a snowball. Along chains of three to seven tasks, the
   saving was no better than what unrelated tasks gave.
2. It did not make learning deeper. Accuracy on held-back questions was
   0.57 alone and 0.60 after the simpler task.
3. When the new block could also read earlier hidden neurons, the saving
   looked larger (0.71 of the exposures), but a random untaught block
   gave 0.84. Most of that was spare room, not knowledge.
4. Locking earlier tasks keeps them (durability 1.00) but they cannot be
   adapted, and three pairs that helped last night stopped helping.

**What it means.** The obstacle was real, and removing it more than
doubled the pairs that are informed. "Simple first" works when the
simple answer is a step the complex task would otherwise have to work
out for itself. That is the first of the three conditions the
literature names.

---

## 16 December 2026, 02:36 UTC: what our methods cost on real hardware (finding R1)

**What you asked.** "GPUs are optimized for matrix multiplies.
Everything we're doing deviates from matrix multiplies. What do we give
up? What do we gain? How much less efficient are we?"

**What the agent named `hardware` did.** It timed each of our operations
on one processor core of this machine against one plain multiplication
of the same layer. A **gate** switches a neuron on or off for a task, so
a task runs only its own small set of neurons. No graphics processor is
on this machine, so its figures for one are estimates.

| Width of the layer, with a tenth of the neurons on | Time for picking out the switched-on neurons, against computing them all (below 1 is faster) | Good or bad |
|---|---|---|
| 64 neurons | 1.52 | Bad: skipping is slower |
| 128 neurons (our size) | 0.99 | No gain |
| 512 neurons | 0.41 | Good |
| 4,096 neurons, a twentieth on | 0.11 | Very good |

On the trained network of finding Q3 (about 90 neurons, 16 tasks):

| Way of answering | Against computing every neuron | Good or bad |
|---|---|---|
| As our program is coded | 1.9 times slower | Bad |
| A compact copy for each task | 0.46 times | Good |

The coordinator's check on another random start gave 0.99, 0.11, 1.75
and 0.49 for these four figures. That agrees.

**The answer to your three questions.**

1. **What we give up today:** about a factor of two in answering time.
   It comes from how the program is written, not from the idea of gates.
   At our size most of the time goes on calling the code, not on
   arithmetic.
2. **What we gain later:** once a network is a few hundred neurons wide
   and a task's neurons are kept together, answering takes a tenth to a
   quarter of the time.
3. **How to build it:** give neurons to tasks in blocks; keep spare room
   when growing; keep each gate as one bit; batch tasks together; make a
   compact copy of a task once it is learned.

**Three other things it measured.**

- The curvature method of finding Q5 saves exposures, not time. One of
  its steps took about 2,700 times an ordinary step as coded, or about
  96 times when written another way.
- One shared network, with questions batched, was 6.6 times faster than
  16 small networks called one by one. That favours your first
  conviction on hardware grounds.
- 43% of the numbers our trained network stores only say which neurons
  are on for which instruction.

**What it means for our own numbers.** "A switched-off neuron costs
nothing" is true on paper only, at our sizes. From now on a compute
figure counted by formula must say what layout it assumes.

---

## 16 December 2026, 02:32 UTC: what published work says about your three new convictions

The first agent of round thirteen has finished. It only reads and
writes. Nine agents are still running experiments.

**What the agent named `sources` did.** It set your three new
convictions, and the methods we began using in round twelve, beside
published work. Its note is `swarm/agents/sources/round13.md` (about
9,900 words), and `docs/related-work-draft.md` has six new topics. It
read most papers at the level of their summary only, and marks each one.
It could not open *A Thousand Brains* itself. The coordinator opened
four of its references, among them the newest, and all four say what the
note says they say.

| Your conviction | What published work shows for it | What it shows against it, or as a condition |
|---|---|---|
| 5, simple first, then complex | Teaching a skill that the next one needs lets the next one be learned from less data. Ordering from simple to complex helps when training time is short | A plain easy-to-hard order sometimes did worse than no order at all, and a random order did as well on standard tests. It helps only when the later task really uses the earlier one, when some hard cases stay mixed in, and when earlier tasks keep being practised |
| 3, embedding spaces that emerge are a world model | A network that first learned an embedding by predicting its inputs forgot less afterwards. A small model of the world, learned first, lets each task be handled by a tiny extra part | A model can pass the usual tests for "having a world model" while its picture of the world is incoherent. So the claim needs a test that can fail; one hand-picked number, as in finding Q7, is too weak |
| 4, deep learning over memorising | Small networks under weight decay move from memorising to the rule, within a narrow range of settings | A network can fit everything it is shown and have learned nothing general. Fast fitting, as in finding Q5, is known to bring no gain on unseen questions |

**What this means for our own results.** The conditions under "simple
first" are the ones we met by experiment last night: the simpler task
helped where the complex task used it (findings Q1 and Q8), and tasks
faded without practice (findings Q2 and Q3). Showing learned tasks again
at growing intervals is known in people and in networks as the spacing
effect. The agent's verdict on findings Q1 to Q8: each is known in some
form; what is ours is the measurement on exact small tasks and the
accounting of compute.

**Ten things to try**, each with its source and a control, are in
section 6 of the note. The three the coordinator would take first:

1. Learn a small model of true hidden quantities first, with no task
   answers, then give each new task only a tiny extra part. This is the
   nearest published design to your snowball.
2. Stages that are mixed, not sorted: keep some complex questions in
   every stage.
3. A test for a world model that can fail.

**Decided by the coordinator.** Nothing in your convictions was
reworded. The conditions for conviction 5 will go into the next round's
briefs as things to test, not as limits on the conviction.

---

## 16 December 2026, 02:15 UTC: round thirteen has started

Ten agents started at 02:14 UTC on 16 December. They are due by about
04:45 UTC. The rules are `swarm/ROUND13.md`; every brief carries your
rulings of 16 December and the five convictions.

| Agent | What it is asked |
|---|---|
| `searchrules` | Can a search over the learner's rules beat the hand-written ones on compute, exposures and durability? |
| `deepshallow` | Which rules of teaching give learning that both learns the rule and lasts? Can we tell early? |
| `callon` | If a later task can call on what an earlier task learned, does simple-first then work on most pairs of the task bank? |
| `embeddings` | Can an embedding space emerge and grow, and does its shape predict which tasks inform which? |
| `channels` | The fewest output channels, different meanings kept apart, with a formal rule for which is in use |
| `lookahead` | How far ahead does the Connect Four network see with no search? Can it reach depth 8 without search at play time? |
| `adversarial` | Do spaced revisits and cheap parts first make one network learn several games? General rules for adversarial games |
| `recheck` | Do older headline findings hold when rebuilt in the one program that meets your rule? |
| `hardware` | How much do our methods give up against plain matrix multiplies, and how would one build them to run fast? |
| `sources` | What the literature says on your new convictions, world models (Dreamer, *A Thousand Brains*) and our new methods |

**One thing for you to do.** The branch `research` is pushed to GitHub.
Pushing to `main` is blocked for the coordinator by a safety rule. To
update `main` on GitHub, run this yourself:

```
cd /local/home/cmcol/projects/adaptive-intelligence
git push origin research:main
```

---

## 16 December 2026, 02:10 UTC: round twelve is closed. Start here.

All ten agents of round twelve have reported. None failed. The round
cost about 269 credits. Every main result was repeated by the
coordinator on random starts the agent did not use, and every repeat
agreed. Round thirteen is being written now.

### The last result: games (agent `games`, finding Q8)

**Connect Four mastery, by your definition.** The champion chose each
move with no thinking ahead, against a perfect player. Share of points:
a win is 1, a draw a half; "beats" means more than half. 268 games each.

| Champion, no thinking ahead, against | Share of points | Verdict |
|---|---|---|
| Perfect player looking 6 moves ahead | 0.524 | A tie |
| Perfect player looking 8 moves ahead | 0.448 | Loses |

So the network on its own sees about as far as a perfect player looking
6 moves ahead. With thinking ahead it beats both (0.716 and 0.659), but
you called that cheating. Not mastered yet.

**Simple parts first, then the game.** The game was four in a row on a
small board. The parts were true, exact tasks: "is there a line of
four?" and "can the player to move make four?".

| Arm | Positions shown in the game, to 90% exact play | Positions shown in all | Verdict |
|---|---|---|---|
| Game from nothing | 105,600 | 105,600 | The baseline |
| True parts first, then the game | 6,960 | 310,100 | Game 15 times cheaper (good); whole 3 times dearer (bad) |
| Coin-flip parts (a control, thrown away) | 143,500 | 446,600 | No help, as it should be |

The coordinator's repeat on another random start: 4,544 against 168,646
in the game. That agrees. The game was relearned twice as cheaply after
the parts, but it lasted no better.

**Four games in one network.** Tic-tac-toe and three sizes of line game.
Four separate networks needed 14,400 games in all to get every game to
90%. One network in a fixed order, small to large, forgot the early
games. One network choosing its own next game needed 36,480, and 2 of 4
runs never finished. Not yet.

### Round twelve in one table

| Agent | What it found | For your aims | Finding |
|---|---|---|---|
| `stepping` | Your two-arm test on 51 pairs of tasks: the simpler task first helped on about one pair in five | Not yet: the learner cannot use the simpler task's answer | Q1 |
| `durable` | Showing learned tasks again cut forgetting (slips 88 to about 20); spaced showings are the best value | Good | Q2 |
| `oneprogram` | One PyTorch program that meets your rule of no outside hands learns every task | A base to build on; not yet cheap | Q3 |
| `outputs` | A network chose its own form of answer, with an evaluator that knows only what is acceptable | Good, at small scale | Q4 |
| `exposures` | A better training method reached tens of showings on every task, adding included | Fast, but it memorises | Q5 |
| `frequency` | The cost to answer stayed level from 2 to 32 tasks | A measurement; now parked | Q6 |
| `qualities` | No link yet between holding a true quantity and helping later tasks; the qualities of learning come apart | Not yet | Q7 |
| `games` | Connect Four not yet mastered; parts first made the game 15 times cheaper | Not yet in total | Q8 |
| `terms` | One name for each thing, in 17 documents | Done | |
| `report` | 22 marked corrections to your report draft | Done | |

**The one lesson that runs through Q1, Q3, Q7 and Q8.** A later task
cannot yet call on what an earlier task learned: it is trained over the
same neurons, and earlier tasks fade unless they are practised. Where
the simpler thing was used directly (the parts of four in a row),
learning was much faster. Round thirteen starts there.

**Reminder, as you asked.** The eleven demonstrations are in
`demos/README.md`, and the pitch (idea i369) is waiting for when you
want it.

---

## 16 December 2026, 02:02 UTC: the first test of your world-model hypothesis (finding Q7). Not yet, and what was in the way

**Your hypothesis.** "Learning that helps create a world model is the
definition of learning that helps with future tasks."

**How the agent named `qualities` tested it.** For each set of tasks it
named one true quantity of the world that is not itself the answer: the
inner sum inside a longer sum, the number of lit cells in a picture, the
inner value of a bracket. The **world-model score** is how well that
quantity can be read from the network's hidden neurons by the simplest
kind of reader, above what the same reader gets from an untaught
network. It then taught the tasks in 9 to 11 different ways, taught four
new tasks afterwards, and measured **forward help** (how many fewer
exposures a new task needs because of what came before) and
**durability** (how much of a task is still right after later tasks with
no practice). 1,200 runs in all.

| What was looked for | What was found | Good or bad for the hypothesis |
|---|---|---|
| Does a higher world-model score go with more help to later tasks? | No. The link was near zero inside every set of tasks (-0.07, 0.02, 0.14, -0.07 on a scale from -1 to 1) | Bad |
| If the network is made to hold the quantity, does it help later tasks more? | No. The score rose from 0.16 to 0.72 on arithmetic. Help to later tasks and durability did not rise | Bad |
| Does a higher score go with relearning more cheaply? | A little (0.40, 0.15, 0.30, 0.02) | Slightly good |

The coordinator's repeat on five other random starts: score 0.75 against
0.20, help to later tasks no higher. That agrees.

**Why this is "not yet" and not "no".** Four things were in the way.

1. Every network had one layer of hidden neurons. A later task had no
   way to call on what was learned; it trained over the same neurons.
   The two-arm test (finding Q1) hit the same wall.
2. All tasks shared the answer neurons, so later tasks wiped earlier
   ones. Durability fell to the level of guessing on two of the four
   sets, which hides any benefit.
3. The "world model" here was one number picked by hand. An embedding
   space that emerges by itself, your third conviction, was not built.
4. In networks that grow, having spare neurons helped later tasks as
   much as having learned something true.

**Two things it did establish.**

- **"Deep learning" is not one thing.** Learning the rule, lasting, and
  helping later tasks did not rise together:

| Way of teaching | Learns the rule (accuracy on held-back questions) | Lasts (durability) | Exposures needed |
|---|---|---|---|
| Large fixed network | 0.44 to 0.88 | 0.06 to 0.67 | 215 to 550 |
| Grown from one neuron with weight decay | 0.63 to 0.92 (best) | 0.01 to 0.33 (worst) | 1,650 to 2,485 (worst) |
| Related tasks taught together | about as the large network | 0.10 to 0.77 (best) | 234 to 565 |

- **A warning about our own earlier results.** A grown network that was
  first taught false, shuffled answers helped later tasks as much as one
  taught true related tasks (0.59 against 0.43). So some "help to later
  tasks" in grown networks was spare room, not knowledge. Every such
  claim now needs a control. The false answers were taught only in
  throwaway networks, labelled as controls.

**Decided by the coordinator.** The definitions in
`wiki/Formal definitions.md`, section 2a, were tightened as the agent
proposed: the world-model score is taken above an untaught network; help
to later tasks is always reported beside a control; the qualities are
reported separately and none stands for another.

---

## 16 December 2026, 01:37 UTC: how few exposures (finding Q5), and the cost to answer as skills grow (finding Q6)

### How few exposures can a learner need? (agent `exposures`, finding Q5)

**What you asked.** "See how low a learner can get: the fewest number
of exposures to get the answers right." An **exposure** is one showing of
one question with its right answer.

**What was done.** Thirty tasks from the task bank: 12 easy, 12 middle,
6 hard (among them adding, the calculator and two bracket tasks). The
agent changed one thing at a time in how the network is trained and
counted the showings of each question until every question was right.

| Group of tasks | Showings of each question, today's learner | With the best method found | Good or bad |
|---|---|---|---|
| 12 easy tasks | 20 | 3 | Good |
| 12 middle tasks | 417 | 24 | Good |
| 6 hard tasks | 1,683 | 33 | Good |

The best method is called Levenberg-Marquardt. It takes each training
step using the curvature of the error as well as its slope, so it gets
more out of every showing. Adding two numbers went from 900 showings to
30. Bracket task 2 went from 1,290 to 53. The coordinator's repeat on
three other random starts gave 3, 27 and 41 against 20, 362 and 855,
which agrees.

**The catch, and it matters for your conviction about deep learning.**

1. This is fast memorising. The network still has to be shown nearly
   every question. Shown only part of a task, it answered the questions
   it was not shown no better than before.
2. Each step does much more arithmetic. On the hard tasks it saved about
   50 times in exposures but only about 2.5 times in compute. Its cost
   grows quickly with the size of the network.
3. Learning from a part of the questions worked only for comparison
   tasks such as "is a less than b": shown 30% to 50% of the questions,
   the network got 80% to 97% of the rest right. For adding two numbers
   it got 0% of unshown sums right at every share shown.

**What it means.** "Tens of showings" can be reached for every task we
tried, adding included, by using each showing better. But few exposures
is not a sign of deep learning. The number that tells memorising from
learning the rule is how many different questions must be shown, with
the accuracy on the rest. Both are now in the definition of how to count
exposures (`wiki/Formal definitions.md`, section 2).

### The cost to answer as skills are added (agent `frequency`, finding Q6)

**What you asked.** Measure the expected cost to answer, weighted by how
often each task is asked, and see whether it grows like a logarithm as
skills are added. You have since put this third in priority.

**What was done.** One network of 128 neurons that sets its own gates (a
gate switches a neuron on or off) was taught 2 to 64 tasks.

| Tasks on the one network | Multiplications to answer one question (a separate network needs about 50) | Good or bad |
|---|---|---|
| 2 | 66 | A little dearer than separate |
| 8 | 61 | The same |
| 16 | 58 | The same |
| 32 | 62 | The same: no growth |
| 64 | Not all learned (50 to 57 of 64 tasks right) | Bad: 128 neurons were not enough |

The coordinator's repeat on one other random start gave 64, 66, 52 and
63 for the first four rows, which agrees.

**What it means.** Adding skills did not make each answer dearer, up to
32 tasks. That part of your picture holds. The cost is level, so a
logarithm cannot be told from a straight line. Two things did not go
our way. When the network had to grow to 256 neurons for 64 tasks, its
gates stopped closing and the cost jumped to 1,441. And rules that make
frequent tasks cheaper lowered the expected cost by only 3% to 6%,
against the 15% the agent predicted. One of those rules learned by
itself which tasks were asked most, on six of six runs, and lost no
task.

**Decided by the coordinator.** Following your ruling, this line now
waits behind the cost of learning and memory.

---

## 16 December 2026, 01:10 UTC: your second set of directions, and where each went

You read the recap and sent twelve points. Nothing new was started yet:
round twelve still has four agents running (`exposures`, `qualities`,
`frequency`, `games`), and new agents are not started until a round is
fully reported. Round thirteen is planned for when it is.

| Your point | What was done |
|---|---|
| Convictions: keep track; you agree with them | The convictions section of `wiki/Findings.md` now lists five. Your new ones: 3, emergent embedding spaces are a world model; 4, deep learning over memorising; 5, simple first, then complex. Each has a row in the table of where it stands |
| "Teach four in a row first" is wrong | Struck as a method. Finding P7 (four helped three, not the reverse) is now read as "not yet" for conviction 5, not as advice |
| The three core ideas may be replaced by a search | Written down as not a conviction. Idea i361: search over the learner's rules |
| Tens of exposures is not realistic for adding | Withdrawn in `wiki/Formal definitions.md` section 2. The aim is the fewest we can reach, compared from learner to learner |
| What to optimise | Learning compute ratio and exposures first, memory ratio second, expected cost to answer later (section 2). Answering cheaper than single-task networks: dropped for now |
| "A informs B" if B takes fewer exposures after A | Your definition is in section 2, made exact, and kept apart from "builds on". "Builds on" is how tasks are written. "Informs" is measured. Finding Q1: of 51 pairs where B builds on A, A informed B on about ten |
| A task is not a hand of god; the system needs the task's description to build a picture of the world | The ruling table now says an instruction must describe the task. A bare number is not an instruction |
| Answer neurons: as few as possible, one for each different meaning of output; a formal way to know which is in use | In the ruling table. Idea i371. Section 2b (finding Q4) is the first proposal |
| Outside hands may be used at first, then removed | In the ruling table: allowed if declared, with what would remove it named |
| Randomness neurons (a repeatable random subset; true noise) | Idea i364, with the parked kinds of neuron |
| Separate areas for unrelated skills, found by search | Idea i365, medium priority, after learning efficiency |
| A hardware agent (what do we give up against matrix multiplies?) | Idea i366. An agent in round thirteen |
| Connect Four: how far from depth 6 or 8 with no search? | See the table below. Ideas i367 and i368 |
| The pitch: 30 minutes, idea first, then proof | Idea i369. I will remind you. Every learning is being kept for it |
| Be paranoid; revisit what we thought was true | Idea i370: each round re-tests older findings in the one program that meets your rule |

**Connect Four with no search, today.** The agent `games` played the
champion, thinking one look only, against a perfect player that looks 6
or 8 moves ahead. Each opening was played from both seats. Share of
points: a win is 1 and a draw is a half. By your definition, "beats"
means more than half.

| Perfect player looks | Standard openings (28 games) | Fresh openings (240 games) | All 268 games | Verdict |
|---|---|---|---|---|
| 6 moves ahead | 0.482 | 0.529 | 0.524 | Just over half: level, not clearly mastered |
| 8 moves ahead | 0.571 | 0.433 | 0.448 | Below half. Ahead on the openings it was chosen on, behind on fresh ones |

This is the agent's own number. The coordinator has not repeated it. The
agent is still running; its other tests (two-arm test, several games at
once) are not in yet.

**Decided by the coordinator.** Round thirteen will be spawned as soon as
round twelve has fully reported, which should be tonight. A second round
follows at 22:00 Pacific time tomorrow, which is 06:00 UTC on 17
December, as you asked.

---

## 16 December 2026, 00:58 UTC: a network that picks its own form of answer (finding Q4), and one program that meets your rule (finding Q3)

### The network chooses how to give its answer (agent `outputs`, finding Q4)

**What you asked for.** "The network itself recommends which output
should be used... The evaluator will need to know the set of semantic
forms an acceptable answer can take."

**What was built.** A network with four **channels**. A channel is a
group of output neurons with one way of being read.

| Channel | How it is read |
|---|---|
| Number | One neuron; its value is the answer |
| Fingers | Ten neurons; the answer is how many are on |
| Yes-or-no | One neuron |
| Action | Two neurons: left or right |

Beside each channel is one "answering here" neuron. The network's answer
is whatever is on the channel whose "answering here" neuron is highest.
The **evaluator** knows, for each task, which channels are acceptable. It
marks an answer right only if the channel is acceptable and the value is
true. It never says which channel to use. The task is told to the network
by a written instruction.

| Measure | The network chooses | The program fixes the channel (a control) |
|---|---|---|
| Runs with all 11 taught tasks learned | 4 of 6 (the other 2 learned 10 of 11) | 6 of 6 |
| Showings of each question to learn a task (fewer is good) | 46.5 | 60.5 |
| Tasks never taught: share of questions answered on an acceptable channel | 0.80 | |
| The same, with the instruction's words blanked out | 0.42 | |
| Tasks never taught: share of questions with the right value | about 0.3 (bad) | |

The coordinator's repeat on three other random starts: 11, 11 and 10 of
11 tasks learned, and an acceptable channel on every question of the
untaught tasks. That agrees.

**What it means.** Your goal can be met in a first, small form, at no
extra cost in exposures. Three things are open. The choice of channel
follows the words of the instruction, so it is not yet shown that the
network understands what kind of answer a question calls for. A task with
only one acceptable channel ("a minus b", which can be negative) stuck in
2 of 6 runs. And where a number or fingers would both do, the network
chose one for all such tasks, and which one varied from run to run.

**Decided by the coordinator.** The agent's exact definitions of channel,
acceptable form and evaluator are now section 2b of
`wiki/Formal definitions.md`.

### One program that meets your rule of no outside hands (agent `oneprogram`, finding Q3)

**What was asked.** Last round, three pieces each worked in their own
code: a quick test of when to share neurons, a learner that runs its own
practice, and gates set by neurons (a gate switches a neuron on or off).
Each still looked something up by task name. Do they work together in
one plain PyTorch program that meets your rule?

**What was built.** One program. The task reaches the network only as
its own sentence, on input neurons. All tasks answer on the same answer
neurons. Nothing is looked up by task name. Every decision is a rule
inside the loop. The network is saved, loaded, and gives identical
answers.

A ratio is the one program's figure divided by the figure for separate
networks, one for each task. Below 1 is good.

| Measure | Four bracket tasks | Task ladder, 16 tasks | Six counting tasks |
|---|---|---|---|
| Runs with every task learned | 10 of 10 (good) | 10 of 10 (good) | 10 of 10 (good) |
| Learning compute ratio, in measured seconds | 1.4 (bad) | 2.5 (bad) | 2.0 (bad) |
| Memory ratio | 2.4 (bad) | 6.1 (bad) | 2.3 (bad) |
| Exposures to learn, as a ratio | 1.00 | 0.95 | 1.11 |
| Durability of an old task with no practice | | 0.47 (bad) | |

It meets nine of the ten questions of your rule. The coordinator's
repeat on three other random starts: every task learned, identical after
loading, 2.3 to 3.2 times in seconds. That agrees.

**What it means.** There is now a base that meets your rule, and later
work on sharing should start from it. It is not yet cheap. It also shows
two problems the earlier code hid. With shared answer neurons, tasks
disturb each other, so shared tasks are half forgotten once practice
stops. And the quick test that made sharing cheaper last round did not
fire here for the bracket tasks. Taking practice out was the one change
that stopped the program learning all tasks.

---

## 16 December 2026, 00:47 UTC: does showing learned tasks again stop forgetting? Yes (finding Q2)

**What you asked.** "See whether exposing the network to already-mastered
tasks makes the network less likely to forget." And: "There are a lot of
magic numbers in the self-paced agent. Did you test the hyperparams?"

**What the agent named `durable` did.** It took the self-paced learner of
finding P2 and gave it different rules for practice. A **slip** is a task
that was fully right and is found wrong again. **Durability** is the
share of the first tasks' questions still right after later tasks are
taught with no practice of the first. The tasks were the task ladder (16
tasks from easy to hard) and 24 tasks of the task bank. Ten random starts
each.

| Rule for practice | Slips on the task ladder (fewer is good) | Durability, first 8 ladder tasks (higher is good) | Verdict |
|---|---|---|---|
| Today's rule: practise only a task found wrong | 88 | 0.79 | The baseline |
| Show every learned task again every 25 steps | 19.5 | 0.90 | Good |
| Show again at intervals that double while the task stays right | 36 | 0.89 | Good, and the best value |
| Show again every 100 steps | 55.5 | 0.79 | A little better on slips |
| 30 extra steps after "every question right" | 77.5 | 0.97 | Most durable, but 10 to 100 times dearer for each exposure |
| No tests and no practice at all | (little left to slip) | 0.75 | Very bad: 4 of 16 tasks still right at the end |

The coordinator's repeat on five other random starts gave slips of 91,
21, 34, 58 and 79 for the first five rows, and 3 of 16 tasks right for
the last. That agrees.

**What it means.**

1. Yes: showing learned tasks again protects them. Spacing the showings
   out, further apart each time the task is still right, gets most of the
   gain for about half the extra cost.
2. With all practice stopped, a network forgot three quarters of its
   tasks. Learning that lasts with no practice is still an open problem.
3. Over-practising a task when it is first learned makes it last, but is
   a poor use of exposures.

**The hand-set numbers.** Each was halved and doubled on the task ladder.

| Effect of changing the number | Which numbers |
|---|---|
| Changes the cost much | The step size; the number of steps without progress before neurons are added |
| Changes exposures and slips | The number of neurons added at a time; the steps between tests (testing every 12 steps, not 25, halved the slips for no more compute) |
| Changes nothing, within about 10% | Six others, among them the share of random choices and the starting size |
| Never came into play | The cap on neurons and the two give-up numbers |

One number was replaced by something the learner measures: add as many
neurons as there are unfinished tasks, in place of "add 4". That cost
0.94 times the compute and 0.80 times the exposures on the task ladder.

**One thing not settled.** The agent found that showing tasks again cost
8% to 15% more compute. The coordinator's repeat found no extra cost. The
difference is inside the spread between random starts.

---

## 16 December 2026, 00:44 UTC: your two-arm test on 51 pairs of tasks (finding Q1)

**What you asked for.** "In test A we single-shot train the complex
task, and in test B, first train on a simple but related task, then the
more complex task later. See if the tests to get the more complex task
reduce. Also see whether the durability of learning of the complex task
improves."

**What the agent named `stepping` did.** The task bank records which task
builds on which. The agent took 70 such pairs. For each pair it ran three
arms on one small network that grows when stuck:

| Arm | What is taught |
|---|---|
| A | The complex task, from nothing |
| B | The simpler task first, then the complex task |
| C | An unrelated task of about the same length first, then the complex task (to show what mere earlier training gives) |

It counted **exposures**: one exposure is one showing of one question.
It also measured **durability**: the share of the complex task's
questions still right after three other tasks are taught with no practice
of it. Nineteen pairs were too easy to measure, which left 51. Each had
12 random starts, and the best 17 had 40 more.

**The result over all 51 pairs.** The ratio is exposures for the complex
task after the simpler one, divided by exposures from nothing. Below 1
means the simpler task helped.

| Measure | Figure | Good or bad |
|---|---|---|
| Middle ratio, simpler task first | 1.11 | Slightly bad |
| Middle ratio, unrelated task first | 1.07 | About the same, so most "help" is not from relatedness |
| Pairs with a clear saving (ratio below 0.8) | 10 of 51 | Good on those |
| Pairs made clearly dearer (ratio above 1.25) | 17 of 51 | Bad |
| Durability, arm A / arm B / arm C | 0.41 / 0.42 / 0.42 | Poor in all: more than half is lost |
| Complex tasks that were memorised, not learned as a rule | 33 of 51 | Bad |

**Where the simpler task did help** (40 new random starts each):

| Simpler task, then complex task | Exposures: A / B | Ratio |
|---|---|---|
| "Is any of three inputs on?", then of four | 44 / 11 | 0.33 (good) |
| Largest of three numbers, then of four | 6,925 / 3,163 | 0.52 (good) |
| Count four inputs, then "is the count odd?" | 110 / 55 | 0.52 (good) |
| Which number is bigger, then "are they equal?" | 1,075 / 666 | 0.57 (good) |
| Where a ball is after two steps, then after three | 9,180 / 6,910 | 0.68 (good) |

**Where it did not:** adding two numbers before adding three (ratio
1.00), and bracket task 1 before bracket task 2 (1.01). The
coordinator's repeat on ten other random starts gave 0.25, 0.42 and 0.69
on three helpful pairs and 1.00 and 1.01 on these two, which agrees.

**What the helpful pairs share.** The complex task is the simpler task
again with more items, or asks about the same inputs. A small easy task
followed by a long new calculation gave nothing.

**Durability.** It rose on two pairs only (by 0.14). Your picture of
piano theory making the piece held "at a deeper level" is not seen with
this learner.

**What it means: not yet, and here is what is in the way.** A complex
task builds on a simpler one when its answer can be made from the simpler
task's answer plus one small rule. This learner never gets to use the
simpler task's answer. It learns the complex task as a fresh job on the
same neurons. Earlier results show the other way works: a new task that
could read an old task's answer was learned about twenty times faster
(finding B1), and reading old answers cost 0.18 times separate networks
on a chain (finding M6). Also, most tasks here were memorised, and a
memorised list has nothing in it for a later task to use.

**What should be tried next (not started).** Give the complex task a way
to call on the simpler task's answer. Use a learner that learns rules.
Work on durability directly; the agent `durable` is doing that now.

---

## 16 December 2026, 00:25 UTC: one set of terms, and your report draft corrected

Round twelve has ten agents. The two that only write have finished. The
other eight are running experiments.

**The agent `terms`: one name for each thing.** You asked that terms
match across documents. This agent found 556 places where two names were
used for one thing, and fixed 547 of them in 17 documents. The most
common fixes:

| Was written as | Is now always |
|---|---|
| "node" | "neuron" |
| "unseen", "share right on unseen questions" | "held-back", "held-back accuracy" |
| "the ratio" | "learning compute ratio" |
| "switches" | "gates" |
| "ladder" alone | "task ladder" or "solver ladder" |
| "seeds" | "random starts" |

The source is a new table of 43 terms at the top of `wiki/Glossary.md`,
headed "One name for each thing". Each row gives the term, its meaning,
its symbol, the name the field uses, and names not to use.

How the coordinator checked it: every word swap in `wiki/Findings.md` was
listed and read (63 swaps of 33 kinds, none changing a number or a
result); the page still has 92 findings and no broken links. The agent
also found five letters used for two things each in
`wiki/Formal definitions.md`. Those were the coordinator's own, from the
sections added on 15 December, and are fixed. The program that writes the
task bank page was changed to say "neuron" too.

Not fixed, for you to decide: about 400 places use the plain words
"cost", "score" and "practice" in more than one sense. The agent's list
is `swarm/agents/terms/divergences.md`.

**The agent `report`: your report draft, corrected.** You said the
coordinator may correct agents' findings, and asked that "the agent was
wrong" be kept apart from "the agent made a false assumption and we need
more investigation". `docs/findings-report-draft.md` now carries 22
corrections, each marked in italics as one of those two kinds.

| Kind of correction | How many | Main examples |
|---|---|---|
| The agent was wrong (a fairer comparison or a repeat gave a different result) | 8 | "One network costs about a third less compute than separate networks." It costs 2.0 to 2.64 times as much against the cheapest separate networks, and 0.85 to 0.88 times only with a rule for when to share, on four bracket tasks |
| The agent made an assumption that does not hold, and more investigation is needed | 14 | Every compute figure was added up by a formula and never timed. Answer neurons were picked by the program. "A task switches off 96% of the network" rested on a table outside the network |

Your title and structure are kept. Two sections were added at the end:
what is new since 13 December, and what is already published by others.
The full list, one row for each correction, is
`swarm/agents/report/changes.md`. The coordinator read all 22 and
reworded one: the draft had called random truth tables "false answers".
They are arbitrary, not false.

**A third default for you to overrule.** A task whose answers are an
arbitrary table drawn by chance is not false, but it describes nothing
real. Until you rule, such tasks are used only as a stress test in a
network that is thrown away.

---

## 16 December 2026, 00:13 UTC: your rulings are recorded, and round twelve has started

**Your rulings of 15 December, and where each is written down.**

| You decided | Where it is now |
|---|---|
| Tasks must be true: no wrong math, wrong physics or false facts | `wiki/Formal definitions.md`, section 0a; in every brief |
| The program may say when a task begins and ends, for now | Section 0 of the same page |
| The network must choose how it gives its answer | Section 0; the agent `outputs` |
| Answering more cheaply than single-task networks is not required. Measure the expected cost to answer over how often each task is asked, and how it grows with the number of skills | End of section 2; the convictions table in `wiki/Findings.md`; the agent `frequency` |
| Learning must be durable and help later learning; you asked for formal definitions | Section 2a, "Qualities of learning": six measures and a world-model score |
| Your hypothesis: learning that builds a model of the world is the learning that helps later tasks | Section 2a, as a working hypothesis; the agent `qualities` tests it |
| Few exposures: aim for tens of showings on easy tasks | End of section 2; the agent `exposures` |
| The two-arm test: complex task alone, against a simple related task first | Section 2a; the agents `stepping` and `games` |
| One set of terms across all documents | The agent `terms` |
| The coordinator may correct agents' findings, marking "the agent was wrong" apart from "the agent made an assumption that does not hold" | The agent `report` corrects your report draft this way; the coordinator checks it |
| Connect Four is "mastered" when the network, with no thinking ahead, beats a player that thinks perfectly 6 or 8 moves ahead | The agent `games` measures it first |
| Kinds of neuron: parked, to be brought back when tasks have several input and output channels | Idea i335 |
| Merge the branch `research` into `main` | Done on 16 December |

**Two defaults the coordinator chose, which you can overrule.**

1. A bare task number does not count as an instruction. An instruction
   must describe the task.
2. A control with made-up answers (for example, game winners decided by a
   coin flip, to show what mere training gives) is allowed only in a
   network that is thrown away, and is labelled as a control.

**Round twelve: ten agents, started 00:10 UTC on 16 December, due by
about 02:40 UTC.** Its rules are `swarm/ROUND12.md`.

| Agent | What it is asked |
|---|---|
| `exposures` | How few showings of a question can a learner need, and what lowers the number? |
| `durable` | Does showing learned tasks again protect them from being forgotten? Which hand-set numbers of the self-paced learner matter? |
| `stepping` | On which of the task bank's 77 links does a simple task first make the complex task cheaper and more durable? |
| `qualities` | Can we measure which quality of learning is occurring? Does a better world model go with more help to later tasks? |
| `oneprogram` | Do last round's three working pieces work together as one PyTorch program that meets your rule of no outside hands? |
| `frequency` | How does the expected cost to answer grow with the number of skills? Can frequent tasks be made cheap? |
| `games` | Is Connect Four mastered by your definition? Do simpler parts of four in a row help it? Do several games at once help? |
| `outputs` | Can a network choose its own form of answer, with an evaluator that only knows which forms are acceptable? |
| `terms` | One name for each thing, in every document |
| `report` | Corrections to your report draft, each marked as one of the two kinds |

---

## 15 December 2026, 23:42 UTC: five new goals from the owner, filed for the next round

The owner read this page and set new directions. Nothing has been
started. Each is filed as a high-priority idea, to go into the next
round's briefs.

| Idea | The goal, in the owner's sense | Where we are today |
|---|---|---|
| i330 | **Fewest exposures.** An exposure is one showing of one question. A baby learns an easy task from tens of showings. Find the fewest showings at which a learner gets every answer right, and report that number in every experiment | A task learned alone: 15 of 100 tasks need 10 to 30 showings of each question (good). The middle task needs 295. The calculator and bracket tasks need 500 to 1,450 (bad) |
| i331 | **Does showing a learned task again protect it?** Test whether extra showings of tasks already learned make them less likely to be forgotten | Not tested directly. We only know that practising what slipped is enough to keep tasks (finding E1) |
| i332 | **The network chooses its own output.** The network, not the task, decides how to give the answer. The evaluator knows which forms of answer are acceptable (a number on one neuron first; later fingers, speech, writing) | Today the program picks the answer neurons from the task's name. That is the commonest break of the rule of no outside hands (finding P4) |
| i333 | **Fewer hand-set numbers in the self-paced learner.** Sweep each one, then replace fixed numbers by things the learner measures | About ten numbers are hand-set. Growth size, window, test period and step size were tried at two or three values. The give-up numbers were not varied |
| i334 | **Can the network tell which tasks are related?** Check the network's own quick test against the task bank's map of which task builds on which | Both exist. They have not been compared |

---

## 14 December 2026, 01:39 UTC: round eleven is closed. Start here.

All ten agents of round eleven have reported. None failed. The round cost
about 302 credits. **Nothing has been started since, and nothing will be
until we have talked.** No process of ours is running on the machine.

**Two documents are ready for our talk.**

- `docs/20261214-recap.md`: what we have learned, where your two
  convictions stand, what does not work yet, what we got wrong, and the
  decisions waiting for you. It can be shared.
- `demos/README.md`: eleven demonstrations. Each is one command
  (`demos/run.sh <name>`), takes under two minutes, and was run by the
  coordinator on 14 December. The page shows what each prints and how to
  read it.

**Round eleven in one table.** The entries below this one give each in
full. A ratio is the cost of one shared network divided by the cost of
separate networks (one small network for each task). Below 1 is good.

| Agent | What it found | Good or bad for your aims | Finding |
|---|---|---|---|
| `joinsmall` | Sharing neurons only where a quick test says to cost 0.85 to 0.88 times the cheapest separate networks to teach, on 30 of 30 runs | Good, narrowly: the first time sharing was cheaper | P1 |
| `selfpaced` | Your three core ideas ran as one learner: about 0.7 times the work of practice laid out by hand; 0.58 times separate networks on 16 unrelated tasks | Good; answering is not cheaper | P2 |
| `experts` | A network switched itself down to 6% of its neurons for a task, with nothing reaching in from outside. Answering still cost 1.13 to 1.29 times | Your rule is met; the cost is not yet | P3 |
| `nohands` | 20 of 85 findings break your rule when the network answers. No compute figure had been timed. Three of four main results did not carry over into one plain PyTorch program | A hard check on our own work | P4 |
| `kinds` | Four kinds of neuron cover eight of nine tasks. A cost on extra kinds did nothing. Bundles of two neurons did not help | A short alphabet: yes. Bundles: not yet | P5 |
| `growrules` | Grow-then-remove matched the smallest known network on bigger tasks. About 0.7 of unseen sums right. The calculator and bracket tasks were memorised | Good on size; a wall on meaning | P6 |
| `linelength` | Three in a row does not carry over to four in a row in any of five designs. Four helps three | Not yet | P7 |
| `taskbank` | The task bank grew from 61 tasks to 130, with 69 checked "builds on" links | Done | the task bank page |
| `clarity` | Eleven wiki pages rewritten, dated, with terms explained in place | Done | |
| `sources` | Our results set beside 138 published papers. Much is known under other names; five things are possibly new | Tells us what we may claim | `docs/related-work-draft.md` |

**The three things most worth your attention.**

1. **Sharing was cheaper to teach for the first time (P1), and your three
   core ideas work as one learner (P2).** Both are narrow or carry a
   caution, and both still pick answer neurons by task name.
2. **Answering is not cheaper anywhere.** You said cheap answering is
   what matters. Every measure is at or above separate networks, from
   1.02 to 5.5 times. The reason found: a task needs about as many
   neurons on a shared network as alone.
3. **The audit (P4).** Our sharing numbers are counts by formula, mostly
   with answer neurons picked by the program. The next step should be one
   program that meets your rule and holds the pieces that worked.

**Decisions waiting for you** (in full in the recap, section 8):

1. Three rulings on your rule of no outside hands: may the program say
   when a task begins; is a bare task number an instruction; may each
   task have its own answer neurons if a switch inside the network
   selects them.
2. Whether "cheaper to answer" becomes part of your first conviction.
3. Whether shared documents use the field's names.
4. Whether the coordinator may edit your report draft, which needs
   corrections.
5. Connect Four: resume or not, and what mastery means.
6. Whether to merge the branch `research` into `main`.

**Housekeeping.** The games code passed its 346 tests and is on the
`research` branch. Everything is committed and pushed. No network weights
are in git.

---

## 14 December 2026, 01:35 UTC: three in a row still does not carry over to four in a row (finding P7)

**What we wanted to know.** Round ten found that a network which knows
one small game learns a second quickly when the two share the rule for
winning, and gets no help when the winning rule changes from three in a
row to four. You hold that related tasks must make the next one cheaper.
The agent named `linelength` was asked to make three carry over to four.

**The setting.** A 4 by 4 board; the first player to get k in a row
wins. The **exact score** is the share of positions where the network's
move keeps the best result perfect play allows. 1.0 is perfect. Random
play scores 0.769 on four in a row. The aim was 0.90 on four in a row
before the network had played it at all.

| Network, taught two and three in a row first | Exact score on four in a row before playing it | Good or bad |
|---|---|---|
| Taught nothing | 0.77 | Same as random play |
| Plain network | 0.816 | Bad |
| Told the winning length as an input | 0.836 | Bad |
| Pattern detectors applied repeatedly | 0.812 | Bad |
| A layer that counts unbroken runs | 0.818 | Bad |
| That layer, also comparing the run with the length | 0.815 | Bad |

None reached 0.90, and none needed fewer games on four in a row than a
network started from nothing. Six runs each. The coordinator's run on
another random start gave 0.830 against 0.771, which agrees.

**Two things were learned.**

1. **The networks ignore the length they are told.** Telling a network
   "three" or "four" changed its play by less than 0.01. It learned "a
   line of at least three" as one thing.
2. **Carry-over runs the other way.** A network that had learned four in
   a row reached 0.90 on three in a row in 320 games, against 1,920 to
   3,200 from nothing. Four in a row contains three in a row, so four
   helps three.

**What it means.** "Not yet" for your second conviction when the winning
rule changes. What the network learns on three in a row is "three is
enough", which is wrong for four and has to be unlearned. The lesson is
to teach the task that contains the others first, or to find a way of
learning "a line" with its length truly separate. That has not been
found.

**Also done.** All 346 tests of the games code pass. The games code is
now on the `research` branch.

---

## 14 December 2026, 01:32 UTC: growing then removing, on bigger tasks (finding P6)

**What we wanted to know.** Your third core idea is a rule that adds a
neuron when learning stalls. Round ten showed that "grow from one neuron,
then remove what is not needed" reaches the smallest possible network,
but only on tasks needing one hidden neuron. The agent named `growrules`
asked two things. Does it work on tasks that need several neurons? Does
a small grown network learn the rule, or only memorise?

**Size of the network** (10 runs each; a product neuron multiplies two
sums of its inputs):

| Task and kind of neuron | Runs that learned every question | Hidden neurons at the end | Smallest fixed-size network known | Good or bad |
|---|---|---|---|---|
| Calculator, product neurons | 10 of 10 | 4 | 4 | Good: matches |
| Bracket task 1, product neurons | 10 of 10 | 3 | 3 | Good: matches |
| Bracket task 2, product neurons | 10 of 10 | 8 | 8 | Good: matches |
| Bracket task 1, ordinary neurons | 10 of 10 | 5 | 6 | Good: one fewer |
| Calculator, ordinary neurons | 6 of 10 | 8 | 8 | Poor: 4 runs failed |
| Bracket task 2, ordinary neurons | 0 of 10 | none | 16 | Bad: never learned |

**Questions never shown in training** (a third of each task was held
back; "share right" is the share of those answered correctly):

| Task | Best share right on unseen questions | Share from always giving the commonest answer | What the network did |
|---|---|---|---|
| Comparing two numbers | 0.88 to 0.90 | 0.36 | Learned the rule |
| Sums and differences | 0.71 (the coordinator's repeat: 0.67) | 0.03 | Learned much of the rule |
| Sums, with a fixed network of 20 neurons | 0.03 | 0.03 | Memorised |
| Calculator and both bracket tasks | 0.00 to 0.30 | 0.19 to 0.33 | Memorised, every time |

**What it means.**

1. The growth rule holds up on tasks needing up to 8 neurons, when the
   right kind of neuron is on offer.
2. About 0.7 on unseen sums is the best so far. It beats the shortcut of
   knowing only that "a + b equals b + a" (0.38 to 0.46). It needs both
   weight decay (a small pull of every weight toward zero) and a long
   wait before adding a neuron.
3. There is a wall. Where one sum of the inputs expresses the rule, a
   small grown network finds much of it. Where an operator must choose
   which arithmetic to do, every network memorised, however small. Your
   point that a constrained network is forced to learn meaning holds for
   the first kind of task and not yet for the second.
4. Removal is the costly part. Testing every removal by retraining gives
   the fewest connections but costs 42 times the compute of growing. The
   cheap way costs 0.7 times and leaves a third to a half more
   connections.

**The coordinator's repeats.** Calculator 4 neurons and bracket task 1
3 neurons, on 3 of 3 other random starts. Unseen sums on six other
random starts: 0.67, with a wide spread (0.36 to 0.85).

---

## 14 December 2026, 01:07 UTC: how few kinds of neuron do we need? (finding P5)

**What you asked for.** More kinds of neuron, then a cost on having too
many ("DNA has 4 types"), and dense general-purpose bundles of neurons.
A kind of neuron is a rule for what a neuron computes from its inputs.
The ordinary neuron adds its weighted inputs.

**What the agent named `kinds` did.** It defined nine kinds and tried
them on nine tasks. A third of each task's questions were held back,
which means never trained on, and used only to test.

**Each kind tried alone.** "Share right" is the fraction of held-back
questions answered correctly; higher is better. "Connections per answer"
is the arithmetic one answer costs; lower is better.

| Kind | Where it wins | Figures | Verdict |
|---|---|---|---|
| Softmax group (neurons whose outputs add to one, so they weigh items) | Give the item a pointer names | Share right 1.00; every other kind 0.00 to 0.01 | Keep |
| Maximum neuron (new: passes on its largest input) | Largest of four numbers | 18 connections per answer; ordinary neurons need 85 | Keep |
| Product neuron (multiplies two sums) | Sums; bracket task 2 | Sums: 2 neurons against 6, share right 0.73 against 0.15 | Keep |
| Ordinary adding neuron | Everything else | | Keep |
| Hard gate on each input (a switch, exactly 0 or 1) | Comparing two numbers | 11 connections against 19 | Useful on one task |
| Running-total neuron (new) | Counting | Same size, a third of the learning work | Useful on one task |
| Hard gate from a neuron, equality neuron, division neuron | Nowhere | | Drop |

So four kinds cover eight of the nine tasks, and a fifth covers the
ninth. That fits your picture of a short alphabet.

**When a growth rule had to choose the kinds itself** (it tries each kind
for 150 training steps when learning stalls, and keeps the best):

| Menu given to the rule | Connections per answer (lower is better) | Runs that learned every training question | Share right on held-back questions |
|---|---|---|---|
| Ordinary neurons only | 63 | 54 of 54 | 0.56 |
| All nine kinds | 50 | 84 of 90 (worse: some runs failed) | 0.65 to 0.68 |
| The four kinds | 44 (best) | 54 of 54 | 0.69 (best) |

**Three things went against what we expected.**

1. **A charge for each extra kind did nothing.** With charges of 0.5, 3
   and 10, a network held 1.67, 1.59 and 1.54 kinds on average, against
   1.69 with no charge. What kept the number of kinds down was offering a
   shorter menu.
2. **No bundle helped.** Six bundles of two neurons, taken from networks
   the rule had built, were each chosen on 3 to 7 tasks. Networks with
   bundles were larger: 57 to 65 connections per answer against 44.
3. **The growth rule does not make the most of the kinds.** Task by task,
   the best menu came close to the smallest known network on seven of
   nine tasks. Ordinary neurons alone also did on seven. The agent thinks
   150 steps is too short a trial to judge a kind.

**The coordinator's repeat** on four other random starts: the four-kind
menu got 1.00 of held-back pointer questions right (ordinary neurons
0.00), and built "largest of four" in 18 connections (ordinary neurons
55). Both agree with the agent.

**One breach of your rule of no outside hands.** The softmax group and
the running-total neuron were offered only on tasks where the agent
wrote down by hand which inputs are the items.

**What it means.** Keep the list short by offering few kinds, and make
each new kind earn its place on a task nothing else can do. Bundles of
two neurons are not the dense units you asked for. One form is untried:
one small circuit repeated at many places with the same weights.

---

## 14 December 2026, 00:31 UTC: the audit against your rule of no outside hands (finding P4). Please read this one.

**What you asked for.** You ruled that nothing may reach into the network
from outside, that every change while learning must be a rule that runs
by itself, and that it must all run as ordinary PyTorch with savings
shown in running code. The agent named `nohands` checked every finding
against that rule, then rebuilt four main results as one plain PyTorch
program that meets it.

**The audit of 85 findings.** Part 1 of your rule says the network must
answer by itself.

| Verdict on "the network answers by itself" | Findings, of 85 |
|---|---|
| Meets it | 37 |
| Breaks it | 20 |
| Meets it only if a bare task number counts as an instruction | 25 |
| Could not tell | 3 |

- **The usual break:** each task has its own answer neurons, and the
  program picks them from the task's name. The task-ladder results, the
  reuse results and the round-six chooser (finding K3) all do this.
- **The worst break** is finding L5 ("a task switches off 96% of the
  network"). Its switches were a table kept by the program.
- **Your three core ideas are not what breaks the rule.** Choosing the
  next task, going back only to what slipped, and adding a neuron when
  stuck all ran as rules inside the one program.
- **No compute figure in the project had ever been timed.** Every one was
  added up by a formula. "A silent neuron costs nothing" was true on
  paper while the code still did the arithmetic.

**Four results rebuilt in one PyTorch program, ten runs each.** A ratio
is the shared network's cost divided by the cost of separate networks,
one per task. Below 1 is good.

| Result rebuilt | Before | In the one program | Carried over? |
|---|---|---|---|
| 32 unrelated true-or-false tasks kept on one network (finding J4) | All 32 kept on 10 of 10 runs | All 32 kept on 7 of 10 runs. Teaching cost 16 times separate networks in seconds | No (bad) |
| Four bracket tasks on one network (findings K1, N4, O1) | 0.71 to 0.85, later 2.0 to 2.64 | All tasks right on 10 of 10 runs. Teaching cost 2.1 times in seconds, 8.8 times by formula. Answering cost 5.5 times | Tasks kept (good). Not cheaper (bad) |
| A network grown from one neuron answers unseen sums (finding M2) | 35% to 46% of unseen sums right | 93% right with 3 neurons when a number is given as one value. A fixed 64-neuron network got 90% | In direction only |
| Switched-off neurons as a real saving (finding L5) | 4% of neurons left on | With a cost on open switches, 0 of 10 runs learned every task. With no cost, 39% stay on and skipping them saved no time | No (bad) |

The coordinator ran the bracket test on three other random starts. All
tasks were right, and teaching cost 5.9, 8.6 and 6.2 times by formula.
That agrees with the agent.

**How to read this without over-reading it.**

1. The rebuilt program is a first design, tuned on two random starts. It
   has no rule for when to share neurons. That rule is what made sharing
   level or cheaper in findings O1 and P1. A worse number here means the
   result does not carry over by itself. It does not mean the idea is
   wrong.
2. The formula and the stopwatch disagree by up to forty times on these
   tiny networks. Neither is the true ratio at this size.
3. In this same round the agent `experts` (finding P3) did switch off
   neurons from inside the network, with every task right and 6% of
   neurons left on. So the last row can be done. This program's way of
   doing it failed.

**What it means.** Our numbers on sharing are counts by formula, mostly
with answer neurons picked by the program. The next step for your
conviction is one program that meets your rule and holds the three
pieces that worked this round: the test of when to share (P1), the
learner that runs its own practice (P2), and switches set by neurons
(P3). Nothing has been started.

**Decided by the coordinator.** A ten-question check for any experiment
is now in section 0 of `wiki/Formal definitions.md`. The full audit, one
row for each finding, is `swarm/agents/nohands/audit.md`.

**Waiting for you: three rulings that decide 25 findings.** The other six
grey areas are in `swarm/agents/nohands/handoff.md`, section 4.

1. The program says when a new task begins. Is that a teacher (allowed)
   or an outside hand?
2. Is a bare task number a valid instruction, or must an instruction
   describe the task?
3. Each task having its own answer neurons: allowed if the instruction
   selects them through a switch, or never?

---

## 14 December 2026, 00:22 UTC: the task bank is doubled, with a map of which task builds on which

**What you asked for.** Double the number of skills and tasks. Make them
related, so that they build on each other.

**What the agent named `taskbank` did.**

| | Before round eleven | Now |
|---|---|---|
| Tasks | 61 | 130 |
| Skills (a skill is a family of related tasks) | 12 | 24 |
| Tasks that build on another task, checked on every question | 3 | 69 |
| Longest chain of tasks, each building on the one before | 2 steps | 6 steps |

"Task B builds on task A" means this: to answer a question of B, you can
first answer a question of A, then apply one small finishing rule.
Example: `add3` asks "what is a + b + c?". It builds on `n_add`, which
asks "what is a + b?". The finishing rule is "add c". The code checks
this on every question of every task, and 77 such links hold.

**The twelve new skills.** Counting switches. Logic on more inputs.
Longer arithmetic. Yes-or-no tests on arithmetic. Ordering several
numbers. Counting on. Other bracket shapes. Rules of motion. Grid
pictures (a 3 by 3 grid of lit or dark cells). Clips of beeps (8 time
slots). Remainders. Take-away games. Some picture and beep tasks feed a
number task, which joins a sense to symbols.

**Where to look.** The page is `wiki/The task bank.md`. It lists every
task, shows the map, gives three teaching orders (easiest first;
following the arrows; mixed across skills) and says how to run the bank.
The code that writes every question is
`growing_networks/work/taskbank/bank.py`.

**How the coordinator checked it.** Ran the bank's own check: all seven
checks pass (101 tasks and 13,920 questions written out by code, no two
tasks the same, every link holds, no loops). Counted the bank separately:
69 new tasks, 12 new skills, 58 new tasks that build on another. Trained
an ordinary 16-neuron PyTorch network on the new task `add3`; it got
every question right after 610 training steps.

**Limits, stated by the agent.**

1. The code checks that each link holds. It does not measure that the
   finishing rule is simpler than the task. That is judged, not measured.
2. 29 older tasks (games, the ball world, noisy pictures, sounds) live in
   other code. They are listed, and 15 of their links are stated from
   their design without being rechecked.
3. The new pictures and beeps are exact toy versions with no noise.
4. A rough measure found that a one-layer network of at most 64 neurons
   learns each of 100 tasks. It is a guide, not an experiment.

**What the bank is for.** Until now, almost every result about sharing
rested on three bracket tasks. The same question can now be asked on 69
tasks in 15 skills. No experiment has been run on the new bank yet.

---

## 14 December 2026, 00:05 UTC: a network that switches its own parts off, with no outside hand (finding P3)

**What we wanted to know.** You asked for a mixture of experts that
arises by itself: a task should use only the neurons it needs, as you do
not use smell neurons when typing. You also ruled that nothing may reach
into the network from outside. The agent named `experts` was asked
whether both can hold at once, and whether answering then gets cheaper.

**The design.** The task is told to the network by a written instruction
on ordinary input neurons. A small group of 16 neurons reads the
instruction and computes a switch for every hidden neuron: exactly 1 (the
neuron runs) or exactly 0 (the neuron is skipped). Neurons set the
switches. No table and no program does. The answering code really skips
the switched-off neurons. The tasks are 24 small true-or-false tasks in
three skills, each with 256 questions.

**The number.** The answering compute ratio: multiplications to answer
one question on the shared network, divided by the same on separate
networks, one per task. Below 1 is good.

| What was measured, on a network of 128 hidden neurons | Result | Good or bad |
|---|---|---|
| Tasks with every question right, of 24 | 24, on 3 of 3 random starts | Good |
| Neurons a task leaves switched on | About 8 of 128, which is 6% | Good |
| Neurons shared by two tasks of the same skill | 16% | Good: parts formed by skill |
| Neurons shared by two tasks of different skills | 1.7% | Good: unrelated tasks stay apart |
| Tasks served by each used neuron | 2.35 (round seven: 1.4) | Better than before |
| Answering compute ratio | 1.13, or 1.29 with the cost of the switches | Bad: not below 1 |
| Stored numbers, shared over separate (memory ratio) | 3.0 | Bad |
| Unseen tasks: share of questions right | 70%; copying the nearest known task gets 75% | Bad: no rule learned |

The coordinator ran the whole experiment on one other random start and
got the same: 24 tasks right, 8.1 neurons on, ratio 1.14 and 1.29.

**What it means.** Your rule can be met. A network can decide for itself
which parts run, and related tasks do come to share parts without being
told to. But answering is not cheaper yet, for a plain reason: a task
switches on about 8 neurons, and a separate network for that task needs
about 7. Sharing made some of a task's neurons the same neurons as
another task's. It did not make a task need fewer neurons.

**What was tried to push sharing further, and failed.** A smaller network
(48 neurons) shared much more, but each task then needed 14 neurons, and
answering cost twice as much. An extra cost on neurons ever used did
nothing, or broke down. Teaching one skill at a time left a third of the
tasks wrong.

**What comes next (not started).** Make a shared neuron do more for each
task than a private one, and train on many more tasks per skill.

---

## 13 December 2026, 23:52 UTC: your three core ideas work as one learner (finding P2)

**What we wanted to know.** You named three ideas as the core of the
project: a learner that picks its own next task and leaves learned tasks
alone; going back only to a task that has slipped; adding neurons when
learning stalls. Each had been shown alone. The agent named `selfpaced`
was asked to put all three into one learner that is handed tasks and a
small network and nothing else.

**The learner follows five written rules.** The cost of following them
is counted.

| Rule | What it does |
|---|---|
| Choose | Train the unfinished task whose loss (how wrong its answers are) is falling fastest |
| Test | Every 25 training steps, test every task believed right |
| Practise | A task a test finds wrong is trained again. Nothing else is practised |
| Grow | Add 4 neurons when the unfinished tasks have stopped improving |
| Give up | Drop a task after 3 additions of neurons that did not help it |

**Result on the task ladder** (16 tasks from easy to hard, one shared
network of 40 neurons). Work is the count of multiplications and
additions done, in billions. Less is good. Every learner got every task
right on all 10 runs.

| Learner | Work (less is good) | Good or bad |
|---|---|---|
| Fixed order, every earlier task practised at every step | 4.11 | Worst |
| Fixed order, practice only on tasks found wrong | 3.76 | |
| The self-paced learner | 2.91 | Good: about 0.7 times the two above |
| The round-six chooser (finding K3) | 2.71 | Best |

The coordinator repeated the comparison on five other random starts and
got 0.68 times the second learner, which agrees.

**Result on unrelated tasks.** These are 16 different operations on the
same two numbers. They were the worst case for sharing: one network cost
2 to 49 times separate networks (finding L6). The number here is the
learning compute ratio: work to teach one shared network divided by work
to teach separate networks. Below 1 is good.

| Learner on 16 unrelated tasks | Learning compute ratio (below 1 is good) | Good or bad |
|---|---|---|
| Practice laid out by hand, round seven | 2 to 49 | Bad |
| The same network as below, practice laid out by hand | 1.54 to 1.80 | Bad |
| The self-paced learner, 32 neurons, no growth | 1.03 | Level |
| The self-paced learner, grown from 8 neurons | 0.58 (the coordinator's repeat: 0.59) | Good |

**What it means.** The three ideas work together with no outside
schedule, and the growth rule is needed for the saving.

**Cautions.**

1. It is not better than the round-six chooser. It used 7% more work. So
   the saving comes from leaving learned tasks alone, not from the way
   the next task is chosen.
2. On the unrelated tasks the comparison favours the shared learner. Its
   answer neurons have direct links from the inputs, which the separate
   networks did not have, and it was tuned more.
3. Answering is not cheaper. On the task ladder one question costs 3.34
   times what it costs on separate networks, which is bad. Every question
   still runs every shared neuron.
4. A task that cannot be learned is given up on 9 of 10 runs, but it
   costs 22% of the work first.
5. Your rule of no outside hands is met while learning. It is not met
   while answering: the task's number picks which answer neurons respond.

---

## 13 December 2026, 23:48 UTC: sharing came out cheaper than the best separate networks for the first time, narrowly (finding P1)

**What we wanted to know.** You hold that skills sharing neurons should be
learned faster. Round ten got sharing level with the cheapest separate
networks we know (one small network per task, grown only when needed).
The agent named `joinsmall` was asked to make sharing clearly cheaper.

**The setting.** Four bracket tasks: small sums with brackets, such as
(2 - 1) x 2, where each task contains the one before. The learner keeps
tasks in groups of neurons. Before teaching a new task it runs a quick
test of how well an existing group already answers it. If the group
answers it well, the task joins the group and shares its neurons. If not,
the task gets a small network of its own.

**The number.** The learning compute ratio: the multiplications and
additions spent teaching the tasks to the sharing learner, divided by the
same count for separate networks. Below 1 is good.

| What was tried | Learning compute ratio (below 1 is good) | Good or bad |
|---|---|---|
| Round ten's sharing learner, rebuilt | 0.97 | Level |
| The same, but a task that joins a group skips its warm-up (10 training steps on 32 questions) | 0.85, then 0.88 on ten more random starts; below 1 on 20 of 20 runs | Good, narrowly |
| The coordinator's repeat of that on ten other random starts | 0.87, below 1 on 10 of 10 runs | Good, narrowly |
| A task that joins reads only part of the group | 1.01 to 1.29 | Worse |
| The shared neurons are locked | 1.81 | Bad |

**What happened.** The idea we set out to test was wrong. Letting a
joined task read only part of the group made teaching dearer, because the
task then needed two to four times as many training steps. Something else
worked. A task that joins a group already answers almost every question.
The warm-up pulled it away from that good start. Skipping it cut bracket
task 3 from about 115 training steps to 70 (separate networks need 180).

**What it means.** This is the first time sharing was cheaper to teach
than the cheapest separate networks on every run. It is narrow: about 14%
cheaper, on four nested tasks. On the task ladder of 16 tasks the ratio
was 0.95, which is only slightly good. On unrelated tasks nothing joined
(which is right) and the ratio was 1.01 to 1.06.

**Three cautions.**

1. The agent tuned the sharing learner harder than the separate networks.
   It says this may favour sharing by a few percent.
2. Your rule of no outside hands is not fully met. A question finds its
   group because the program looks up the task's name in a table held
   outside the network.
3. Answering a question is not cheaper (ratio 1.02, level). Bracket tasks
   2 and 4 never pass the quick test, and they are 61% of the bill.

**Decided by the coordinator.** Written up as finding P1 and added to the
milestone table on the Home page as "Yes, narrowly", with the cautions.

---

## 13 December 2026, 23:36 UTC: the two writing agents have finished

Round eleven has ten agents. Two of them only write. Both are done. The
other eight are still running experiments.

**The agent `clarity`: eleven wiki pages rewritten.** You asked for
documents that cannot be misread. This agent rewrote eleven pages in the
`wiki` folder: Home, Glossary, Tasks and skills, The ladder climb, How a
network is taught here, Connect Four, From skills to language, Node vectors
and steering, Channels and shared outputs, Representations, and Theory
notes. Each page now has a date in its title, one line saying what the page
is for, and every term explained where it is used. "Node" is now "neuron".
"Mastered" is now "learned" for a task. "Ladder" is always "task ladder"
(the 16 tasks) or "solver ladder" (the Connect Four yardstick). The Home
page and the Glossary now state the one-network milestone exactly as the
findings page does.

The coordinator read the new Home page in full, checked the numbers in the
new tables against the findings page, and fixed one sentence on Home that
still gave an old range. The agent's list of statements it could not
confirm is in `swarm/agents/clarity/note.md`. The main ones are two old
figures about the stall test (a test of whether learning has stopped
making progress) that are not in the findings page, and statements on the
Connect Four page dated 12 December that may be out of date.

**The agent `sources`: our results set beside published work.** You asked
whether neurons that multiply are in the literature. This agent opened 138
papers and wrote `docs/related-work-draft.md`, a draft of about 8,000
words on eleven topics. The coordinator opened four of its references,
including the two newest, and all four say what the draft says they say.
Twenty-one more papers could not be opened and are listed as not checked.

| Our result | What the agent found in published work | What it means for us |
|---|---|---|
| Neurons that multiply (findings K5, L2) | Published since 1989 under the names product units, sigma-pi units and quadratic neurons | Not ours. What is ours is how much smaller our networks got, and a growth rule that picks them |
| A learner that picks its own next task (finding K3) | A 2017 paper, "Teacher-Student Curriculum Learning", describes nearly the same thing | Not new. Cite it |
| Going back only to a task that slipped (finding E1) | Known as practice triggered by measured forgetting | Known in another form. What we add is charging for the tests |
| Grow a network, then remove what is not needed (findings C2, O2) | Published as grow-and-prune | The method is known. Possibly new: we checked the result against a proven smallest network, 360 of 360 runs, on very small tasks only |
| The quick test of whether to share neurons (finding O1) | Close to a 2020 measure called LEEP | Possibly new: using it as the switch between "join the others" and "start fresh" inside a growing network |
| Counting the compute of one shared network against separate networks grown from small | Not found in what the agent read. Published work compares accuracy and memory | Possibly new |
| Game transfer vanishing when the winning rule changes (finding O3) | Transfer between board sizes is known. This point was not found | Possibly new |
| Small networks with weight decay answer more unseen questions (finding M2) | Known, under the name grokking | A small confirmation. See the caution below |

A caution about finding M2, which the agent raised and the findings page
already showed in its table. The grown network answered 35% to 46% of
unseen sums. A person who knows only that "a + b equals b + a" would get
38% to 46%. So that result does not show the network found the rule of
addition. The coordinator added that sentence to finding M2.

All three of the findings you called golden (K3, E1, C2) are known in the
literature in some form. That does not make them wrong. It means we should
cite the earlier work, use the field's names when we share, and claim only
the parts above marked "possibly new". The agent's list of fourteen claims
to reword, most important first, is in `swarm/agents/sources/note.md`.

**Waiting for you.** Whether to adopt the field's names (for example
"continual learning", "rehearsal", "forgetting") in documents we share
outside. The coordinator changed no names.

---

## 13 December 2026, 23:20 UTC: the next round has started

This is the round you approved before sleeping, and the last before our
recap. Its rules are in `swarm/ROUND11.md`, and every brief carries your
rule that nothing may reach into the network from outside. Two agents
that were waiting on round ten now have their questions.

| Agent | What it is asked |
|---|---|
| `selfpaced` | Can one learner run all of its own practice: choose the next task, leave alone what it has learned, return only to what has slipped, and add neurons when stuck? |
| `growrules` | Does "grow from small, then remove" find a small network that has learned the rule on tasks that need several neurons, and how far past half of unseen questions can it get? |
| `kinds` | What is the smallest set of kinds of neuron that covers our tasks, and are there small bundles of neurons worth reusing? |
| `experts` | Can parts of one network come to serve different tasks by themselves, so that answering a question costs less than on a separate network? |
| `joinsmall` | Round ten got sharing level with separate networks. If a task that joins a group starts on only the part it needs, does sharing become clearly cheaper? |
| `linelength` | Round ten showed that three in a row does not carry over to four in a row. Can it be made to? |
| `nohands` | Which findings break your rule, and do the main results survive being rebuilt as one ordinary PyTorch program? |
| `taskbank` | A bank of skills and tasks about twice the present size, with a map of which task builds on which |
| `clarity` | Bring the other wiki pages to the standard of the rewritten findings page |
| `sources` | Set our main results beside published work, with references that were actually opened |

It started at 23:20 UTC on 13 December and should finish at about 01:50
UTC on 14 December. After it, nothing is started until we have talked.

---

## 13 December 2026, 23:13 UTC: transfer between games, settled (finding O3)

You called this a key milestone and asked whether we had hit it, and what
its limits are. The agent named `transfer` tested pairs of small games,
six repeats each, with exact scores. The exact score is the share of all
positions where the network's move keeps the best result that perfect
play allows; 1.0 is perfect.

**The answer: yes, when the two games share the rule for winning. No,
when the rule for winning changes.**

| Second game, and what came before | Exact score before playing it at all | Games needed on it to reach an exact score of 0.95 (fewer is better) |
|---|---|---|
| Three in a row on a 4 by 4 board, from nothing | about 0.80 | 5,920 |
| The same, after learning the same game on a smaller board | 0.92 to 0.97 (good) | 320 (very good) |
| The same, after learning tic-tac-toe | 0.92 to 0.97 (good) | 640 (very good) |
| The same, after a "first game" with random winners (the control) | about 0.80 | 6,560 (no gain, as it should be) |
| Four in a row, after three in a row on the same board | 0.81 | no gain |

The coordinator repeated it from two other random starts and got the
same: 0.95 before playing on the bigger board, 0.83 on four in a row.

- **It is real transfer.** The control shows it is not just a warmed-up
  network.
- **It is a gain in speed, not in final strength.** After about 10,000
  games every network is equally good.
- **If only the second game is wanted, there is no saving** once the
  games spent on the first are counted. If both games are wanted, one
  network needs 0.42 to 0.74 times as many games as two separate ones.
- **What carries over is in the early layers**, the ones that look for
  patterns of pieces.
- **This explains the Connect Four result.** A small game teaches three
  in a row; Connect Four needs four. That is a change of winning rule,
  which is exactly what does not carry.

*Meaning: your second conviction holds between games, with a clear
limit. The next question is how to make "a line of my pieces" carry over
when its length changes.*

**Round ten is finished.** Three experiments and the rewrite of the
findings page. It cost about 242 credits.

---

## 13 December 2026, 23:00 UTC: two of the three experiments you asked for have reported

**"Keep pressing on one network being cheaper" (agent `growshared`,
finding O1).** We gave the shared network the treatment that had made
separate networks cheap: start small, add neurons only when a task
stalls, begin each task with a short warm-up. The measure is the
learning compute ratio: the arithmetic spent teaching the shared network
divided by the arithmetic spent teaching separate networks, one per task.
Below 1 is good.

| Learner | Learning compute ratio on the four bracket tasks |
|---|---|
| One shared network that grows | 2.64. Bad: more than twice the cost of separate networks |
| Sharing only where a quick test says it will help | 0.98. Level with separate networks (the coordinator's repeat: 0.89) |

So growing the shared network was not enough. But one new thing worked:
a nearly free test of whether to share. Before training a new task, the
network answers 32 of its questions once inside each existing group of
neurons. If it already does well there, the task joins that group. If
not, it gets its own small network. That test put the third bracket task
with the second, where it was learned in 105 steps instead of 180, and
kept the fourth apart, with nobody telling it which tasks are related.
This is the first time the choice of what to reuse has been made cheaply.
*Meaning: not yet cheaper, but level, and the choice problem has its
first good answer.*

**"Explore growing and removing" (agent `growprune`, finding O2).** The
agent wrote down the exact policy from the code and tested each choice in
it. On 360 new repeats on small tasks the policy ended at the smallest
possible network every time, which is as good as it can be. What matters:
a new neuron should first be trained briefly to line up with the error
that remains; neurons should be added one at a time; and a removal
should be kept only if the network gets every question right again after
a little training. What does not matter: how many candidate neurons are
tried, and the order of removal. Two gaps: it has not been shown on a
task that needs several neurons, and removing costs several times the
arithmetic of training. *Meaning: reliable where tried; not yet proven
at size.*

The third experiment, on transfer between games, is still running.

---

## 13 December 2026, 22:15 UTC: the plan you set before sleeping

**After the next round of agents we stop and talk.** You asked for a
recap of what we have learned and a reminder of where we want to go, and
you want to be able to give demonstrations and share a document. So the
next round is the last before that conversation, and nothing is started
after it.

**Two things you added to the next round.**

- **Double the bank of skills and tasks.** The new ones should be related
  and build on each other. For every task we will record which tasks it
  builds on, so the bank can be drawn as a map (idea i286).
- **Make every document impossible to misread**: dates, terms explained
  inside each document, every number labelled. An agent is given to this
  each round from now on (idea i287).

**When the next round starts.** When the three agents still running have
reported, because two of the new agents depend on their results, and when
the credits spent in the last 24 hours leave room under the limit of
1,500. That will be between about 00:00 and 02:00 UTC on 14 December.

**The next round, as it now stands (ten agents).** The first eight are in
the table further down this page, with these two added:

| # | Agent | What it would work on | Which of your directions it serves |
|---|---|---|---|
| 9 | `taskbank` | About twice as many skills and tasks, related and building on each other, with a record of which task builds on which, every question listed, and the smallest network known for each | Double the task bank |
| 10 | `clarity` | Go through the wiki, the status page and the documents and make each clear by itself: dates, terms explained in place, numbers labelled, complete sentences | Documents that cannot be misread |

**What the coordinator will prepare for the conversation**, after the
round: one dated recap document, a short list of demonstrations that can
be run on the remote machine, and the findings report brought up to date
(only with your say, since you are editing it).

---

## 13 December 2026, 22:08 UTC: a rule you set, "no acts of god", and where we break it

You wrote that the system must work by itself in an ordinary framework
such as PyTorch: once the network and its rules exist, nothing from
outside may reach in. A neuron may switch another neuron off; we may not.

This is now the first section of `wiki/Formal definitions.md`, as a rule
every experiment must meet. Checked against what has been done:

| Experiment | Meets the rule? | Why |
|---|---|---|
| The switches that let a shape reader ignore colour (finding M5) | Yes | The switches are ordinary learned numbers in the network, trained in PyTorch with a small cost |
| The switches computed from a written instruction (part of finding L5) | Yes | The instruction comes in as an input and the network's own connections work out the switches |
| The switches per task that turned off 96% of a network (the main result of finding L5) | No | Each task had its own table of on-or-off settings, looked up by the task's number, and a program outside the network decided which to close |
| One answer shared by 32 tasks, and the 8%-active network (findings J4, K4) | Partly | The task's number came in as an input and learned weights set the switches, which is allowed; but a bare task number is a label, not a description the network could have worked out |
| The compute "saved" by switched-off neurons (findings K4, L5) | Not shown | We counted the saving on paper. The code still did the arithmetic |
| Locking old weights, adding neurons, removing neurons, lessons (many findings) | Mostly | They are rules that run by themselves, but several were written as private code and not in the project's rule language, and the program is always told when a new task begins |

An audit of every finding against this rule is added to the proposed next
round as agent 8.

---

## 13 December 2026, 22:05 UTC: three core ideas named, and a proposed next round (not started)

**You named three findings as core ideas to keep working on.**

| Core idea | Finding |
|---|---|
| A learner that picks its own next task, and does not train tasks it has already learned | [[Findings]], finding K3 |
| Going back only to a task that has slipped, instead of practising everything | finding E1 |
| Adding a neuron when learning stalls, which learns tasks that ordinary training cannot | finding C2 |

**The proposed next round. Nothing below has been started; it waits for
your word.** Three agents from the present round are still running
(`growshared`, `growprune`, `transfer`), and the plan for agents 5 and 6
depends on what they report.

| # | Agent | What it would work on | Which of your directions it serves |
|---|---|---|---|
| 1 | `selfpaced` | One learner that runs its own practice: it chooses the next task by where it is improving fastest, never trains what it has learned, and goes back to an old task only when a test shows that task has slipped. Tested on the 16-task ladder, on unrelated tasks, and on a mix that includes tasks too hard for it | Core ideas 1 and 2 |
| 2 | `growrules` | Make "start small, add a neuron when stalled, remove what is idle" the standard learner, using whatever `growprune` finds. Map where a grown network finds the rule and where it still memorises, and try to get past half of unseen questions right | Core idea 3; rules that find what a large network does not |
| 3 | `kinds` | More kinds of neuron (largest-of, comparing, power, running total, look-up), each defined exactly and offered to a growth rule that is judged on questions it has not trained on. With a cost for every distinct kind a network uses, so that a kind must earn its place, and a search for the smallest set of kinds that covers all our tasks. Then small bundles of neurons that work together and can be added as one unit and reused | More kinds of neuron, but few of them; general-purpose bundles (your note of 22:10 UTC: "DNA has 4 types") |
| 4 | `experts` | Parts of one network that switch on only for the tasks that need them, arising without being designed, with related tasks sharing neurons. Judged by the cost of answering a question, not only the cost of teaching | Emergent mixture of experts |
| 5 | (depends on `growshared`) | If growing the shared network brings the cost of teaching below separate networks: extend it to all 16 tasks and to unrelated tasks. If not: find what is still in the way | Keep pressing on one network being cheaper |
| 6 | (depends on `transfer`) | If learning one game helps the next: take it up to Connect Four. If not: find out why, starting with which layers carry anything over | Transfer between games |
| 7 | `sources` | Check our main results against published work, with references: neurons that multiply, small networks finding rules, growing networks, choosing tasks by learning progress, keeping old tasks while learning new ones, mixtures of experts | Needed before the report is shared |
| 8 | `nohands` | Check every finding against the rule of no outside hands. Rebuild the main results as one ordinary PyTorch program in which switches are connections from neurons, the task arrives only as an input, every change in training is a rule that runs by itself, and the compute saved by silent neurons is measured, not only counted | Your rule of 13 December: no acts of god |

Expected cost: about 230 credits, the same as earlier rounds.

---

## 13 December 2026, 21:55 UTC: your direction after reading the report

- **No new agents until you say so.** You need time to take in what has
  happened. The three experiment agents that were already running
  (`growshared`, `growprune`, `transfer`) will finish by about 23:55 UTC.
  Their results will be written up here and in the findings page, and
  nothing new will be started.
- **Lean in on rules that find what a large network does not.** You read
  the result that a network squeezed to a few neurons answers sums it has
  never seen, where a network with room only memorises, as one of the best
  results so far: a constrained network is forced to learn the meaning.
  This is now filed as a main direction (idea i281).
- **An emergent mixture of experts, judged by the cost of answering.**
  You pointed out that the brain does not use its smell neurons when
  typing, and that cheap answering forever may matter more than slightly
  dearer teaching. Filed as idea i280, with a new measure, the answering
  compute ratio.
- **Be open to more kinds of neuron.** You asked whether product neurons
  exist in the literature. They do, under names such as sigma-pi units
  and pi-sigma networks, and multiplying is also what gates and attention
  do. You then said to widen the set of neuron kinds we try. Filed as
  idea i282, with a first list of candidates.
- **Say whether a number is good or bad, and what kind of number it is.**
  A line in the report said "answered at 0.03". That is an accuracy: 3 in
  100 right, which is as bad as guessing. From now on every number says
  what it is (an accuracy, a ratio of costs, a count) and whether it is
  good or bad.
- **Three ratios now have names**: the learning compute ratio (cost of
  teaching one shared network against separate networks), the answering
  compute ratio (cost of answering one question), and the memory ratio.
  "Builds on" and "nested" now have exact definitions in
  `wiki/Formal definitions.md`.

---

## 13 December 2026, 21:22 UTC: round ten started, on your instructions

You read the results and asked for four things. All four are under way.

| What you asked for | What is being done |
|---|---|
| Keep pressing until one shared network is the cheaper way | An agent named `growshared` is giving the shared network the tricks that made separate networks cheap: start small, grow as tasks arrive, warm up on a few questions |
| Know for certain whether learning one game helps with the next, and where that stops | An agent named `transfer` is testing pairs of small games, six repeats each, with exact scores, counting the cost of the first game |
| Explore "grow a network when learning stalls, then remove what is idle": how new neurons are started, what is removed and by what test | An agent named `growprune` is writing down the exact policy and testing each choice in it |
| Rewrite the findings page so each finding gives the situation, the hypothesis, the experiment, the result and the meaning, with every term explained and a date and time | Six writers are rewriting `wiki/Findings.md`. The specification they follow is `swarm/agents/findings-rewrite/SPEC.md` |

**Update, 21:45 UTC: the findings page is rewritten.** `wiki/Findings.md`
is now the new page: 82 findings in eleven parts, each with the date and
time, where the research stood, the hypothesis, the experiment, the
result, what it means, and the records. It opens with the purpose of the
document, the two convictions and where each stands today, the working
hypotheses, and an index with a link to every finding. The page as it was
before is kept at `wiki/archive/Findings-20261213-before-rewrite.md`. The
writers found several places where the old page disagreed with the
experiment records; the new text follows the records and says so.

The findings rewrite also separates what the project holds to be true
whatever one experiment says (your conviction that skills sharing
neurons will be learned faster and with fewer neurons) from working
hypotheses that we drop when the evidence goes against them.

---

## 12 to 13 December 2026: rounds five to nine

The owner went to sleep at 00:32 UTC on 13 December. Round five was running.
Since then rounds five, six, seven and eight have finished and round nine
is running.

### The short version

1. **The one-network milestone was reached against one kind of separate
   network, and not against a better kind.** One network taught 16 tasks
   one after another costs about two thirds of the compute of 16 separate
   networks of fixed size, with every task still learned. Four rounds
   earlier it cost 5.7 times as much. But the separate networks have kept
   getting cheaper as we learned to train them better. Given a better kind
   of neuron (product neurons) they are about even with the shared
   network. Grown from small with a short warm-up they are about half the
   cost, and the shared network then costs 2 to 2.5 times as much (round
   nine, finding N4). What holds in every comparison: on the shared
   network, later tasks that build on earlier ones need a fifth to a third
   of the training steps. It also only works for nested tasks.
2. **For tasks that are not nested, sharing does not pay yet.** With
   weights left open, 16 unrelated tasks on one network cost about 50
   times separate networks. Giving each new task its own fresh neurons and
   freezing the old ones costs about the same as separate networks. So we
   can now avoid losing, but not yet win, on unrelated tasks.
3. **The open problem is the choice.** Reuse old neurons where a new task
   builds on old ones; use fresh, protected neurons where it does not.
   Nothing we have tried makes that choice well yet, including three
   attempts in round nine.
4. **Small networks find rules; networks with room memorise.**
5. **New senses plug into the number tasks.** Counting lines in a picture,
   or beeps in a sound, immediately gives "which has more" without any new
   examples.
6. **A first step toward language**: one network predicts the next symbol
   of small arithmetic sentences.
7. **A first model of a world**: a network that predicts a bouncing ball
   lets a learner solve a control task with about twenty times fewer
   attempts, and new goals with almost none.

### Things that happened that you should know

- **The machine restarted by itself at 03:27 UTC on 13 December.** It does
  this every Sunday at that time. It stopped four round-six agents half
  way and stopped the coordinator for eleven hours. Nothing on disk was
  lost. The four agents were started again at 14:27 UTC and finished.
- **GitHub now works.** Everything is pushed to the branch `research`
  after each result.
- **A correction to something reported to you.** Round seven's headline
  was "16 tasks on one network for 0.85 times the compute of separate
  networks". Round eight tuned both sides more carefully. Like for like
  (the same kind of neuron on both sides) it is better, about 0.65. But
  against the best separate networks we know how to build, it is about
  even. The wiki, the README and the report say this.
- **A mistake by the coordinator, caught before it mattered.** When round
  nine started, the coordinator wrote six invented agent identifiers into
  the status page before the real ones had come back. They were replaced
  with the real ones before anything was pushed.
- **Connect Four experiments are paused.** Two rounds of comparing
  training designs could not tell any design from another, because two
  runs of the same design differ from each other by more than the designs
  differ. They were using a third of the machine.

### Decisions the coordinator took

- Started rounds six, seven, eight and nine without asking, under the
  standing permission to keep agents running, staying under 1,500 credits
  in any 24 hours.
- Paused the long Connect Four training run named `head` at 54,000 games,
  to free processor cores. It had stopped improving at about 32,000 games.
- Stopped using the word "steering" (now "gate"), and made "the ladder"
  mean only the 16-task ladder.
- Rewrote the top of the README, because it is now public on GitHub and
  was out of date.
- Asked one agent to draft a findings report and a new vision document.
  They are drafts in `docs/`; nothing of yours was replaced.

### Decisions waiting for you

- Whether to start a round ten, and on what. The last 24 hours stand at
  about 1,390 credits against the limit of 1,500. The coordinator's
  suggestion is at the end of the round-nine entry below.
- Whether the draft report and draft vision are going in the right
  direction.
- Still open from before: what "mastering" Connect Four should mean, and
  whether to merge the branch `research` into `main`.

---

### Round nine (19:52 to 21:25 UTC, 13 December; finished)

**The aim.** Let the network itself choose what to reuse from earlier
tasks.

| Agent | What we want to know | Why |
|---|---|---|
| `gatedreuse` | If a new task can read old neurons only through switches (hard gates) that cost something to leave on, does it leave them on only where the old neurons help? | A hard gate with a cost learned by itself which inputs to ignore in round eight. The same trick might make the reuse-or-not choice |
| `copyadapt` | If a new task gets its own copy of old neurons, which it may change, does it learn as fast as with weights left open, without damaging old tasks? | Open weights give the saving on nested tasks but damage old tasks. A copy might give the saving without the damage, at a cost in memory |
| `parts` | Can one rule for growing a network pick, for each kind of task, the kind of neuron that task needs? | So far a person found by trial which kind of neuron each task wants |
| `attend` | If the network can spread its attention over the last few symbols (a softmax group), can it answer longer arithmetic sentences than it was trained on? | Round eight's network could not. This is the building block language models use |
| `world` | Can a small network learn to predict what a ball will do next, and then use that prediction to steer the ball with far fewer attempts? | The owner asked for a model of the world that makes new skills need less trial and error |
| `writeup` (finished) | Draft a findings report and a new vision document | The owner wants a document to share |

**What the coordinator would do next, for you to accept or change.**

1. *Give the shared network the tricks the separate networks got.* Start
   it small and grow it as tasks arrive, with a warm-up. This is the
   direct answer to the second correction of the milestone.
2. *Make the reuse-or-not choice from the task's description, before any
   training.* Three attempts to make it by trying things out all cost
   more than they saved.
3. *Judge growth rules on questions they have not trained on*, since
   "learns fastest" picked a shortcut.
4. *Take the world model one step up*: a second dimension, a constant
   pull, and a network (not a table) as the trial-and-error learner.
5. *Leave attention and copying for now*: neither earned its cost.

**Results of round nine.**

**`attend`: attention over the recent symbols.** In round eight a network
that read arithmetic sentences one symbol at a time, trained on two-number
sums such as `3 + 4 = 7`, could answer no three-number sums such as
`3 + 4 + 2 = 9`. We guessed that attention would fix that. Attention means
the network gives each earlier symbol a score, turns the scores into
shares that add up to one, and takes in the earlier symbols in those
shares. Result: it did not fix it. With no three-number sums shown, the
network answered 7% of them, which is what guessing gives. But when one
three-number sum in eight was shown, the network with attention answered
37% of the rest, against 14% for the network without (the coordinator's
repeat from other random starts: 41% against 13%). Attention cost three
times the arithmetic on these short sentences. *Meaning: attention can be
built from this project's parts and it learns longer sentences faster,
but it does not answer them unseen, and it has not yet earned its cost on
a language this small.* (Finding N1.)

**`gatedreuse`: can costly switches decide what to reuse?** A new task can
either read what old neurons compute (cheap if it builds on old tasks) or
ignore them and use fresh neurons (about the cost of a separate network).
We need the network to choose. The idea: let the new task read each old
neuron through a switch that is exactly on or off, and charge a small cost
for every switch left on, so it keeps only the useful ones. Result: it did
not work. With a small charge, nested tasks cost 0.69 times separate
networks but unrelated tasks cost 1.95 times, because switches stayed on
and wasted arithmetic. With a large charge, unrelated tasks cost 1.00 but
nested tasks cost 2.14, because the switches closed. No charge was good
for both. *Meaning: the choice is still unsolved. Testing whether old
neurons are useful costs about as much as learning a small task from
nothing, so the choice has to be made almost for free, from something
known about the task before training.* (Finding N2.)

**`parts`: can one rule pick the right kind of neuron for each task?**
Tasks have needed different building blocks, found by a person each time.
The agent wrote one rule that, whenever learning stalls, tries each kind
for a short while and keeps the one that learns fastest for its cost.
Result: for the task "pick the item being pointed at" it chose the right
block on 10 of 10 repeats and then answered 98% of questions it had never
seen. For the calculator it chose the block people had chosen. For "name
the shape and colour of a pair never shown" it chose a block that learns
fastest by cheating (using colour as a hint for shape) and answered 53%
against 91% for plain neurons. *Meaning: a rule can choose building
blocks, but "learns fastest" is the wrong test whenever the fastest way is
a shortcut.* (Finding N3.)

**`copyadapt`: a private copy of old neurons for each new task.** Leaving
weights open lets an earlier task speed up a later one, but damages old
tasks. The idea: give the new task its own copy of the old neurons, which
it may change, and lock the originals. Result: it does what was hoped in
training steps (the third bracket task was learned in 160 steps against
475 for a separate network, with old tasks untouched), but each step runs
a much larger network, so it cost 10 times the arithmetic and 7.4 times
the storage. Copying less removed the cost and the gain together.
*Meaning: not a way forward as it stands.* More important is what this
agent's comparison showed about the milestone. Its separate networks were
grown from small with a short warm-up, which makes them about half the
cost of the fixed-size ones used in rounds six to eight. Against those,
the open-weights recipe behind the milestone costs 2.0 times as much
(the coordinator's repeat: 2.55). *Meaning: the saving in training steps
is real; the saving in arithmetic depends on comparing with separate
networks that were not trained as cheaply as they could be. The next step
is to grow the shared network from small too.* (Finding N4.)

**`world`: a first model of how a world works.** You asked for a system
that learns how the world behaves, so that a new skill needs less trial
and error. The agent built the smallest world with real motion: a ball on
a line of 16 positions that moves, bounces off the ends, and can be pushed
left or right. A small network (about 10 hidden neurons) was taught to
predict where the ball will be next. Then the task: bring the ball to one
position and stop it there, from any start. A learner using trial and
error needed 2,660 moves in the real world. A learner that first watched
the ball, learned to predict it, and then planned by trying pushes in its
head needed 150 (the coordinator's repeat: 100 against 3,120). When the
goal was then changed, the planner needed almost no new moves; the
trial-and-error learner needed over 2,000 again. Two limits: simply
remembering what it watched, with no network, did nearly as well on the
first task; and planning used about nineteen thousand times more
arithmetic. *Meaning: your idea holds in the smallest world we could
build. A model of the world saves attempts, not arithmetic.* (Finding N5.)

**One thing that may have gone wrong.** At about 20:08 UTC the agent
`gatedreuse` ran a command that stops every program named `python`, to
stop its own run. That could have stopped other agents' runs. The
coordinator checked: the other agents' logs kept being written after that
time, and the two that have since finished report complete results, so no
damage is visible. The last two agents also finished with complete
results. Future briefs will forbid stopping programs by name.

---

### Round eight (17:55 to 19:50 UTC, 13 December)

**The aim.** Make one network pay for tasks that are not nested.

**`decide`: three ways to add a new task.** We wanted one learner that
reuses old neurons when that helps and avoids them when it does not. The
agent built three ways of adding a task and measured the ratio for each.
(a) *Share everything*: weights left open, with lessons on old tasks. (b)
*Fresh and protected*: the new task gets new neurons, old neurons are
frozen and ignored. (c) *Read old answers*: the new task may look at the
answers old tasks give. Result: each way wins on one kind of task. On 8
unrelated tasks the ratios were 18 for (a), about 0.7 for (b), and 1.2 to
3 for (c). On a chain of tasks where each builds on the last, (a) failed,
(b) cost 1.9 and (c) cost 0.18. A rule that tried each way briefly could
not tell which kind of task it was looking at. The "about 0.7" should be
read as "about 1": part of it came from a head start the separate networks
were not given. *Meaning: the pieces exist; the choice between them does
not.* (Finding M6.)

**`scaling`: why open weights get so expensive.** We wanted to know why
the cost of keeping old tasks grows faster than the number of tasks.
Result: old tasks keep getting broken by new learning and have to be
re-taught. When the 4th task was being learned, old tasks broke about 8
times; when the 16th was, about 100 times. The best fix found brought the
ratio at 16 tasks from 57 down to 13, still rising. *Meaning: weights left
open is the wrong tool for unrelated tasks.* (Finding M7.)

**`deepladder`: the milestone, checked harder.** We wanted to know whether
product neurons would push the 16-task ladder clearly below separate
networks. Result: against separate networks made of ordinary neurons, one
network costs 0.62 to 0.68 times as much, on every one of 50 runs. But
product neurons make the separate networks much cheaper and do not help
the shared one, so against those it is 0.95 to 1.01. *Meaning: sharing
saves about a third for a given kind of neuron; it has not beaten the best
separate networks.* (Finding M4.)

**`squeeze`: do small networks find rules?** We wanted to know whether the
smallest network that fits its training questions also answers the most
held-back questions. Result: on sums, a network grown from one neuron
answered 35 to 46% of sums it had never seen, against 3 to 5% for a
network with 20 neurons. On tasks where no simple rule was within reach of
ordinary neurons (the calculator), nothing helped. *Meaning: keep networks
as small as possible, and give them the right kind of neuron.* (Finding
M2.)

**`stream`: reading one symbol at a time.** We wanted to know whether a
network can read an arithmetic sentence such as `3 + 4 = 7` one symbol at
a time and predict the next symbol, the way language models work. Result:
yes. Remembering the last four symbols it was shown was enough and cost
almost nothing extra. Keeping memory inside the neurons cost five to seven
times more. *Meaning: next-symbol prediction is now one of the things the
system can do, on a toy language.* (Finding M1.)

**`hearing`: a second sense.** We wanted to start hearing as seeing was
started. The agent made one-second sounds by program and taught: sound or
silence, loud or soft, high or low, one tone or two, rising or falling,
then counting beeps. Result: all learned from 50 to 400 examples. A reader
that judges how fast beeps come, placed in front of the part of the
network that already knows "less than" for numbers, answered "which sound
is faster" 97.9% of the time with no examples of pairs of sounds. *Meaning:
a second sense joins the number tasks the same way seeing did.* (Finding
M3.)

**`binding`: recognising a combination never seen.** Pictures show one
object with a shape and a colour. Some pairs, such as a red triangle, are
never shown in training. We wanted the network to name such a pair
anyway. A plain network got 0.2% right, because it used colour as a hint
for shape. Result: with a hard gate on each of its inputs, and a small
cost for each gate left on, the shape-reading part switched off its colour
inputs by itself and got 82.8% right. *Meaning: the hard gate is the first
building block that found a useful structure without being told.*
(Finding M5.)

---

### Round seven (15:50 to 17:55 UTC, 13 December)

**The aim.** Take the milestone from four tasks to many.

**`ladder16`: all 16 tasks on one network.** Result: about 0.85 times the
compute of 16 separate networks, below 1 on 33 of 40 runs, every task
learned. What mattered: teaching the tasks from easy to hard, giving the
network room, and letting the four bracket tasks share the same answer
neurons. Corrected in round eight, see above. (Finding L4.)

**`unrelated`: does that hold for tasks that are not nested?** The agent
built groups of tasks that have different amounts in common. Result: only
nested tasks came in below 1 (0.83). Different operations on the same two
numbers cost 2.3 times separate networks with 2 tasks, 4.7 with 4, 13
with 8 and 49 with 16. *Meaning: this is the main open problem.* (Finding
L6.)

**`router`: can unused neurons cost nothing?** With a hard gate per task
on every neuron, a task switched off 96% of a shared network before any
arithmetic was done, and every task stayed learned. But each task kept
about as many neurons switched on (9) as it would need in a network of its
own (7), so nothing was saved: 1.2 times separate networks. *Meaning: using
little of the network is not the same as sharing it.* (Finding L5.)

**`products`: neurons that multiply.** Two layers of product neurons
learned the three large bracket tasks with half as many neurons as
ordinary ones (8, 10 and 6 against 16, 24 and 16). (Finding L2.)

**`language`: a small language of arithmetic.** One network learned five
kinds of sentence (`a < b`, `a + b`, `a - b`, `next a`, `max a b`). With
room, it memorised: it answered 4% of sums it had not seen. Squeezed to 4
hidden neurons it answered 42%. (Finding L1.)

**`perception`: answering what was never shown.** If the count is given as
one number instead of one output per possible count, a count never shown
in training is given correctly 75.7% of the time, against 2.2%. (Finding
L3.)

**`games`: Connect Four designs.** With four runs per design, still no
design could be told apart. Paused. (Finding L7.)

---

### Round six (01:57 to 03:27 UTC, then 14:27 to 15:45 UTC, 13 December)

**The aim.** Attack the milestone directly.

**`milestone`: four bracket tasks on one network.** Result: 0.71 times the
compute of four separate networks (0.85 after the coordinator gave each
side its own best settings). This was the first time the ratio went below
1. What changed from earlier rounds: weights were left open instead of
frozen, so learning one bracket task shortened the learning of the next.
(Finding K1.)

**`chooser`: a learner that picks its own next task.** The owner asked for
a system that wants to learn and picks problems a little harder than it
can do. The agent let the learner choose the task whose loss was falling
fastest. Result: about 0.7 times the work of a fixed easy-to-hard order.
Most of the saving came simply from not practising tasks already learned.
(Finding K3.)

**`streams`: numbers shown as symbols.** Digits were given as symbols with
a learned list of numbers each, as in a language model. Result: for tasks
that need order ("less than", "add"), the symbols' lists lined up in order
of value without being told to. (Finding K2.)

**`sparse`: making neurons fall silent.** With a kind of neuron that can
output exactly zero, a gate per task, and a small cost on activity, only
about 8% of the shared network was active for any one question, against
99% before. (Finding K4.)

**`pointer`: a task that is pure selection.** The input is several items
and a pointer; the answer is the item pointed at. Product neurons needed
half as many neurons as ordinary ones. A softmax group answered
combinations never shown, where everything else scored zero. (Finding K5.)

**`perception`: counting from pictures.** A reader that counts lines,
placed in front of the part that knows "less than", answered "which
picture has more lines" 93.5% of the time with no examples of pairs.
(Finding K6.)

**`games`: Connect Four designs.** Could not tell designs apart. (Finding
K7.)

---

### Round five (23:20 UTC 12 December to 01:50 UTC 13 December)

**The aim.** Put the pieces found in round four into one learner.

**`combine`: one shared answer for many tasks.** The owner asked that all
tasks share the same outputs instead of each task having its own. The
tasks here were 32 small yes-or-no puzzles on five true-or-false inputs.
The network had **one** answer neuron for all 32. It was told which
puzzle was being asked by a gate on each hidden neuron. The 32 puzzles
were taught one after another, with lessons on the two old puzzles doing
worst. Result: after the last puzzle was taught, the network still got
every question of all 32 puzzles right, on 10 of 10 runs. Without the
lessons it kept only 1 puzzle of 32. With freezing instead of lessons it
kept 20 to 23, because it ran out of free neurons. Against 32 separate
small networks, the shared network stored 0.4 times as many numbers but
did 10 to 40 times as much arithmetic in training. *Meaning: sharing one
answer works and nothing is forgotten, but it was far from cheaper.*
(Finding J4.)

**`brackets`: does a multiplying switch help on arithmetic?** In a
calculator task ("3 + 2" or "3 x 2") the operator decides what is done
with the numbers, which looks like a job for a switch. The agent let the
operator inputs set a gate on hidden neurons and asked whether the
network could then be smaller. Result: no. The same size or larger.
*Meaning: a switch on a whole neuron was the wrong form of multiplying.
Rounds six and seven found the right form, the product neuron.* (Finding
J5.)

**`core`**: one shared network program that has every feature the agents
had been building privately. **`ladder`**: the 16-task ladder still cost
1.6 times separate networks, because old neurons were frozen and that
saved neurons, not training time. **`instructions`**: a network told what
to do by a structured instruction answered tasks it was never trained on
99% of the time, but only when a person wrote the instruction.
**`games`**: one network can keep a small game while learning Connect
Four, but Connect Four then learns more slowly. **`perception`**: a reader
that first finds the board reads it wherever it is in the picture.
(Findings J1, J7, J6, J8, J9.)
