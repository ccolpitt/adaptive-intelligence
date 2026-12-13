# Round nine: rules and direction

Read `swarm/README.md` and `swarm/ROUND3.md` to `swarm/ROUND8.md` first,
then this page. Where they disagree, this page wins. Then read section M of
`wiki/Findings.md` and the Glossary entries "task ladder", "gate", "feeds",
"fires" and "the one-network milestone".

## Where round eight left us

Each of these has a recorded verdict, and the coordinator repeated one
headline of each on seeds the agent did not use.

1. **Three ways of putting a new task on a network each win on one kind of
   task.** Weights left open with lessons: 0.65 times separate networks on
   the nested bracket tasks, 57 times on 16 unrelated tasks. Fresh neurons
   with old ones frozen: about even with separate networks on unrelated
   tasks, flat from 2 to 16 tasks. Reading the frozen answers of old tasks:
   0.18 times on a chain where each task builds on the last, 1.2 to 3 times
   on unrelated tasks. A short trial could not tell which kind of task it
   was facing (`d001` to `d006`, finding M6).
2. **Open weights fail on unrelated tasks because old tasks slip again and
   again** (`sc001` to `sc007`, finding M7).
3. **On the whole task ladder, one network costs about 0.65 times separate
   networks of the same kind of neuron, and about the same as separate
   networks that may use product neurons** (`dl-001` to `dl-004`, finding
   M4).
4. **A hard gate with a cost on open gates learned by itself which inputs
   to ignore**, and the network could then name combinations never shown.
   Soft gates, squeezing and penalties did not (`exp-110` to `exp-118`,
   finding M5).
5. **Growing from one neuron with weight decay, stopping at the first size
   that fits, answers about ten times more unseen questions** than a
   network with room, where a rule is within reach of the parts. Where it
   is not, nothing helps (`sq001` to `sq009`, finding M2).
6. **The arithmetic language is learned one symbol at a time.** A window
   of the last few inputs costs almost nothing extra; memory inside
   neurons costs five to seven times more. Longer sentences than those
   trained are not answered (`sm001` to `sm006`, finding M1).
7. **Hearing joins the number code as seeing did**, and easier tasks first
   made a harder one quicker for the first time (`h001` to `h008`, finding
   M3).

## The aim of this round

**Let the network choose what to reuse.** The parts exist: protection, open
weights, reading old neurons, the hard gate, product neurons, the softmax
group. What is missing is the choice among them, made by the learner and
paid for in work. Three agents work on that choice from different sides.
One takes the road to language a step further, one starts the world model
the project owner asked for, and one drafts the report for sharing.

## Defaults added in this round

All earlier defaults hold. In addition:

1. **Grow with weight decay on, wait before adding, stop at the first size
   that fits.** This is the default way to size a network wherever unseen
   questions matter.
2. **A gate means a hard gate** (exactly 0 or 1, or -1, 0, +1) wherever its
   job is to close something. Soft gates did not close.
3. **Give the separate networks every trick the shared learner gets**
   (warm-up, kinds of neuron, size search). A ratio is only reported
   against a baseline that had the same tools.
4. **A choosing rule is charged for choosing**: its trials, tests and any
   old network it runs are in the bill.

## Reporting, git, the machine, ideas

Unchanged. Full sentences for a reader who was not there. Say what every
number counts, what was designed and what was found, and how sure you are.
Register each experiment before it runs. Agents in the main folder do not
commit. One thread per process, on your own logical cores only. Ideas go in
`python swarm/ideas.py`. Never write weight files into git. Name one
command under ten minutes, accepting other seeds, that would most quickly
show you wrong and that does not overwrite registered result files. Keep a
short `notes.md` as you go. Write only inside your own folders: two agents
in round eight wrote into another agent's folder by mistake.

## Who is doing what

| Agent | Question | Logical cores |
|---|---|---|
| `gatedreuse` | If a new task reads old neurons through hard gates that cost something to keep open, does it reuse where that helps and not where it does not? | 0 |
| `copyadapt` | Does giving a new task its own copy of useful old neurons, free to change, get the benefit of open weights without disturbing old tasks? | 1 |
| `parts` | Can one growth rule with a menu of parts, scored partly on held-back questions, pick the right part for each kind of task? | 2 |
| `attend` | Does a softmax group over the recent symbols let the arithmetic language answer longer sentences than it was trained on? | 3 |
| `world` | Can a small network learn to predict what happens next in a tiny physical world, and does that prediction make a control task need less trial and error? | 4 |
| `writeup` | A draft report of the findings so far, for sharing, and a draft of the next revision of the vision | none |
