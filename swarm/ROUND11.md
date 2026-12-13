# 20261214 Round eleven: rules and direction

Read `swarm/README.md` and `swarm/ROUND3.md` to `swarm/ROUND10.md` first,
then this page. Where they disagree, this page wins. Then read the opening
of `wiki/Findings.md` (down to the index), section 0 of
`wiki/Formal definitions.md`, and `wiki/While you were away.md`.

This is the last round before the project owner and the coordinator stop
to take stock. The owner wants to come out of that with demonstrations
that can be shown and a document that can be shared. Work that ends in a
clear, checkable statement is worth more this round than work that opens
new questions.

## What the project owner decided on 13 December 2026

These are instructions, in the owner's words where quoted.

1. **No acts of god.** "The whole system needs to work in PyTorch, or a
   framework like that. Once we have an artifact with rules and inference
   rules, there should be no additional interventions. We can have a
   neuron that inhibits another neuron, but we can't reach into the
   network and turn parts of it off when we give the network tasks." The
   exact rule is section 0 of `wiki/Formal definitions.md`. Every
   experiment this round must meet it, and every handoff must say, in a
   short section headed "The rule of no outside hands", how it is met.
2. **Three core ideas, to be used by default and built on.** A learner
   that picks its own next task and does not train tasks it has already
   learned (finding K3). Going back to an old task only when a test shows
   it has slipped (finding E1). Adding a neuron when learning stalls
   (findings C2 and O2).
3. **Lean in on rules that find what a large network does not.** A
   network kept small is forced to learn the rule instead of memorising
   (findings M2, L1, M1, O2).
4. **Kinds of neuron: be open to more, but punish having many.** "I want
   a simple encoding of operations. DNA has 4 types." And look for "dense,
   extremely general-purpose bundles of these neurons that work together".
5. **An emergent mixture of experts.** "I think the human brain doesn't
   utilize all its neurons when operating. I don't use my smell neurons
   when I'm typing." Cheap answering for ever may matter more than
   slightly dearer teaching.
6. **Keep pressing on one network being cheaper than separate ones.** The
   owner holds as a conviction that skills sharing neurons will be learned
   faster and with fewer neurons. A result against it is "not yet".
7. **Double the bank of skills and tasks**, related and building on each
   other.
8. **Make every document impossible to misread.**

## Where round ten left us

1. **One shared network, even grown from small, costs 2.64 times as much
   to teach as the best separate networks on the four bracket tasks.**
   Sharing only where a quick test says it will help came level (0.89 to
   0.98). The quick test: answer 32 of the new task's questions once
   inside each existing group of neurons, with no training; join the group
   if the loss is already low (finding O1).
2. **Grow-then-remove reaches the smallest possible network on small
   tasks**, and the choices that matter are known: line the new neuron up
   with the remaining error, add one at a time, keep a removal only if the
   network is right again after a little training. Not shown on tasks that
   need several neurons (finding O2).
3. **Transfer between games is real when the two games share the rule for
   winning, and absent when it changes** (finding O3).

## The three ratios

Report all three whenever several tasks are put on one network. Each is
the shared network's figure divided by the figure for separate networks,
one per task, that were given every trick the shared learner had. Below 1
is good.

- **Learning compute ratio**: multiplications and additions spent in
  teaching, tests and practice included.
- **Answering compute ratio**: multiplications and additions to answer
  one question after training, for each task.
- **Memory ratio**: stored numbers.

Say also how many questions would have to be answered before a dearer
teaching is repaid by cheaper answering, if it ever is.

## Rules for every agent this round

1. **The rule of no outside hands**, as above.
2. **Never stop programs by name.** No `pkill`, no `killall`; `kill` only
   on a process number you started and wrote down.
3. **Write only inside your own folders.** Check that code you import
   does not write caches elsewhere.
4. **Register each experiment before it runs**, with a prediction written
   before any result is seen. If you tuned first, say so.
5. **Give the separate networks every trick** the shared learner gets,
   including growing from small and the warm-up.
6. **Write for a reader who was not there.** In the handoff and in your
   final message: full sentences; name the thing tested, never "it";
   explain each technical word in a few words where you use it, even if a
   glossary has it; say what kind of number each number is (a share of
   questions right, a ratio of two costs, a count) and whether it is good
   or bad; state the hypothesis, and the finding it rests on, before the
   result; give table columns headers that describe the cells; put the
   date in the title of every document as `YYYYMMDD`.
7. **Say what was designed and what was found.**
8. **Name one command**, under ten minutes, that accepts other random
   starts, overwrites no registered result file, and would most quickly
   show you wrong.
9. **Keep a short `notes.md` as you go**, so a restart loses little.
   Leave nothing running when you finish. Never put weight files in git.

## Who is doing what

| Agent | Question | Logical cores |
|---|---|---|
| `selfpaced` | Can one learner run its own practice (choose the next task, skip what it knows, return only to what has slipped, ask for room when stuck) and beat a learner that is told what to do? | 0 |
| `growrules` | Does growing from small, then removing, find the rule on tasks that need several neurons, and how far past half of unseen questions can it get? | 1 |
| `kinds` | What is the smallest set of kinds of neuron that covers our tasks, and are there small bundles of neurons worth reusing? | 2 |
| `experts` | Can parts of one network come to serve different tasks by themselves, so that answering a question costs less than on a separate network? | 3 |
| `joinsmall` | When a new task joins a group of neurons, can it start on only the part it needs, and does sharing then become cheaper than separate networks? | 4 |
| `linelength` | Can what a network learned about three in a row be made to carry over to four in a row? | 5, 6 |
| `nohands` | Which findings break the rule of no outside hands, and do the main results survive being rebuilt as one ordinary PyTorch program? | 7 |
| `taskbank` | A bank of skills and tasks about twice the present size, with a record of which task builds on which | 8 (light use) |
| `clarity` | Make the wiki pages and documents clear by themselves | none |
| `sources` | Check our main results against published work, with references | none |
