# 20261213 Adaptive intelligence: the project wiki

*This page is the front door of the wiki. It says what the project is trying
to do, where that stands, and which page to read next. Read it first if you
are new, or if you have been away. Brought up to date on 13 December 2026,
after round ten, and again on 14 December 2026 after round eleven.*

This folder is a wiki for people. It explains what the project is doing, what
every term means, and what has been found, in full sentences. It is plain
Markdown with `[[links]]`, so it opens as a vault in Obsidian (open the
`wiki` folder as a vault) and also reads fine on GitHub. It is kept in the
same repository as the code, so a result and its explanation do not drift
apart. The coordinator (the AI session that briefs the agents and repeats
one main result of each) updates it at the end of every round.

## Coming back after a break? Start here

[[While you were away]] says, newest first, what was asked, what was done,
what happened and what it means, in plain words, with every term explained
on the page. It also lists the decisions that are waiting for the project
owner.

Two documents were written on 14 December 2026 for the talk the owner
asked for after round eleven. `docs/20261214-recap.md` says what we have
learned, where the two convictions stand, what does not work yet and
which decisions are waiting. `demos/README.md` lists eleven
demonstrations, each one command, with what each prints and how to read
it.

## The project in a paragraph

We want a network that keeps learning new tasks, learns each one faster
because of the ones before, keeps what it already knows, and stays as small
and cheap as the tasks allow. (A network is made of artificial neurons wired
together; a task is one exact job, such as "are these two inputs equal?".)
Two lines of work run side by side. One trains real game-playing networks,
starting with Connect Four. The other starts from almost nothing: networks of
a few neurons and tasks like "are these two inputs equal?". It looks for
rules that tell a network when to add a neuron, what to protect and what to
practise. The long-term direction is in `docs/vision.md`.

## What the project holds to be true

The project owner holds two convictions. A conviction is something the
project will not give up because one experiment went against it. An
experiment that goes against a conviction is read as "this way of doing it
does not work yet", never as "the idea is wrong". The full wording and the
evidence are in [[Findings]].

- **Conviction 1.** If several skills share one set of neurons, the skills
  will be learned faster, and with fewer neurons, than if each skill has its
  own network. (A skill is a family of related tasks.)
- **Conviction 2.** A network that has learned related tasks learns the next
  related task with less work than a network that starts from nothing.

## The milestone the growing-networks line of work is aiming at

**The one-network milestone: teach several tasks to one network using less
compute than teaching the same tasks to separate networks, one small network
per task, with every task still answered correctly on every question.**
Compute means the multiplications and additions the computer actually
performs, in training and in tests. The project owner named this a huge
milestone on 13 December 2026.

The measure is the **learning compute ratio**: the compute spent teaching
all the tasks to one shared network, divided by the compute spent teaching
the same tasks to separate networks. A ratio below 1 is good, because the
shared network was cheaper to teach. A ratio of 2 is bad, because the shared
network cost twice as much. It is a ratio of two costs. It has nothing to do
with the share of questions a network answers correctly, and nothing to do
with a Connect Four score.

Where it stands depends on how good the separate networks are, and they have
kept getting better as we learned to train a single task more cheaply. This
table is the one in [[Findings]], under "Where the convictions stand".

**Correction of 16 December 2026 (finding R4 in [[Findings]]).** Every
row of the table below was counted by formula, in programs that pick each
task's answer neurons by the task's name. When the first row was rebuilt
in one program that meets the rule of no outside hands, with shared
answer neurons and timing in seconds, one network cost more to teach than
separate networks on every run: 1.3 to 1.65 times in seconds, where the
row says 0.62 to 0.85. The original count charged the shared network only
for the inputs and answer neurons of the task in hand, which the running
program does not do. So no row of this table is yet reached under the
rule. The rows stand as a record of what was measured, and the convictions
table in [[Findings]] has the present state.

| Separate networks the shared network is compared with | Learning compute ratio of one shared network (below 1 is good) | Reached? | Findings |
|---|---|---|---|
| Fixed size, tuned for each task, ordinary neurons (a neuron that only adds its inputs) | 0.62 to 0.85 on nested tasks, tasks where each contains the one before | Yes | [[Findings]]: findings K1, L4 and M4 |
| The same, but the separate networks may use product neurons (a neuron that multiplies two sums of its inputs) | about 1 (0.95 to 1.01) | Level, not cheaper | [[Findings]]: finding M4 |
| Grown from small with a short warm-up (the cheapest separate networks known) | 2.0 to 2.64 on the four bracket tasks, even when the shared network is also grown from small | No | [[Findings]]: findings N4 and O1 |
| The same, but the shared network joins a group of neurons only where a quick test (32 questions answered once, with no training) says it will help | 0.89 to 0.98 on the four bracket tasks | Level, not cheaper | [[Findings]]: finding O1 |
| The same again, and a task that joins a group skips its warm-up (10 training steps on 32 questions) | 0.85 to 0.88 on the four bracket tasks, below 1 on 30 of 30 runs; 0.95 on the task ladder of 16 tasks | Yes, narrowly. The separate networks were tuned a little less hard, and a question still finds its group through a table outside the network | [[Findings]]: finding P1 |
| Any of the above, for tasks that are not nested | 2 to 49 with weights left open; about the cost of separate networks with fresh, protected neurons | No | [[Findings]]: findings L6 and M6 |
| Fixed size, tuned, for 16 tasks that are not nested; the shared network runs its own practice and grows from 8 neurons | 0.58 | Yes, but the comparison favours the shared network (it has direct links from inputs to answers, and more tuning) | [[Findings]]: finding P2 |

Two things hold in every row. The first is that on one shared network the
later nested tasks need a fifth to a third of the training steps they need
alone. The second is that the shared network stores about a third of the
numbers that 16 separate networks store. Neither is a saving in compute yet,
because each training step on the shared network costs more: the network is
larger and pays for practice on old tasks. The 2.0 to 2.64 in the
table is bad, in the sense above. On the whole task ladder of 16 tasks, the learning
compute ratio against fixed-size separate networks fell from 5.7 in round three (counted the older way,
which overstated cost by about half) to about 0.65 in round eight, which is good. It then rose again once the
separate networks were improved ([[Findings]]: findings B4, M4, N4).

The three ratios to report whenever several tasks share one network are in
[[Glossary]]: the learning compute ratio, the answering compute ratio and the
memory ratio.

## Start here, in this order

1. [[Glossary]]. Every term, in plain words.
2. [[Tasks and skills]]. What the network is asked to learn.
3. [[How a network is taught here]]. The network, how it grows, how old tasks
   are protected, what is practised, and how it knows which task is asked.
4. [[Findings]]. What we now believe, whether it went our way or not, with
   the evidence, grouped into eleven parts.

## Then, by interest

- [[The task bank]]. All 130 tasks in 24 skills, with a map of which task
  builds on which, and the code that writes out every question. Added in
  round eleven, when the bank was doubled.
- [[Formal definitions]]. The mathematics, and section 0, the rule of no
  outside hands: once a network has its rules, nothing may reach into it from
  outside to switch parts off when it is given a task.
- [[Node vectors and steering]]. The hypothesis that every neuron should
  carry a vector saying what it is for, how meaning arises in a language
  model, and what was found.
- [[From skills to language]]. How the vector at a neuron relates to the
  vector of a word piece in a language model, and whether attention and
  language can grow out of this network.
- [[Channels and shared outputs]]. How one fixed set of inputs and outputs
  can serve every skill, and first lessons for seeing, hearing and physics.
- [[Representations]]. Every way a task has been shown to the network, and
  what each did to the results.
- [[The ladder climb]]. One network taught 16 tasks in order, with a drawing.
- [[The formal language]]. How a teaching recipe is written as data.
- [[Theory notes]]. Why the results came out as they did.
- [[Connect Four]]. How strong the game-playing networks are, and how to
  play one.
- [[Experiments]]. Every recorded experiment and its computed verdict
  (generated by a program).

## How the work is done

A swarm of AI agents runs experiments in rounds of about two and a half
hours. An agent is one AI session given one written question to
investigate. Every experiment is written down before it runs, with a
prediction that a program can check. A coordinator assigns the work,
repeats one main result of each agent from random starts the agent did not
use, and writes this wiki. Rounds one to four were run on 12 December 2026,
with twenty-six agent runs and more than 130 recorded experiments. Rounds
five to ten followed on 12 and 13 December. Round eleven ran from 23:20
UTC on 13 December to 01:20 UTC on 14 December, with ten agents. Nothing
has been started since.

## Other places to look

| For | Where |
|---|---|
| The terse running log of each round | `swarm/STATUS.md` |
| Ideas not yet tested | `python swarm/ideas.py list` |
| Each agent's own closing notes | `swarm/agents/<name>/handoff*.md` |
| Every working part and its version | `docs/components.md` |
| The long-term direction | `docs/vision.md` |

## Does all of this fit in a repository?

For now, yes. The text, the records and the code are a few tens of megabytes.
Trained weights and resume files are hundreds of megabytes and do not belong
in git. They stay on the machine and only their records are committed. If
the wiki is later to be searched by many people or agents at once, it can be
published from this folder without changing how it is written.
