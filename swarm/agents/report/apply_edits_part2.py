# ---------------------------------------------------------------- Result 1, L4, M4
ins("""then 1.03, then 0.85.""",
    W + """ Finding O1 (13 December 2026, about 22:55 UTC) taught the same 16 tasks
to one grown shared network and compared it with separate networks grown from
small with a warm-up: the learning compute ratio was 4.40 (bad), against the
0.85 above. The 0.85 compared against separate networks of fixed size.
""" + A + """ The audit of finding P4 (14 December 2026, about 00:28 UTC) found that
in this learner each task has its own answer neurons chosen by the program,
that the cost counts only the inputs and neurons a task is said to use (a
count on paper, never timed), and that this breaks the rule of no outside
hands. The same ledger is used on the separate-network side, so the ratio is
fair in count and unmeasured in seconds.""")

rep("""So the careful claim is: for a given kind of neuron, sharing
saves about a third of the training compute on these tasks. It has not yet
beaten the best separate networks that can be built.""",
    """The claim made on 13 December was: for a given kind of neuron,
sharing saves about a third of the training compute on these tasks. It has
not beaten the best separate networks that can be built.""")

ins("""beaten the best separate networks that can be built.""",
    W + """ Finding N4 repeated the count against fixed-size separate networks of
one hidden layer, with the same tasks, and found the open-weights recipe cost
1.23 to 1.36 times as much (bad), not 0.65 to 0.83. Finding N4 explains the gap from the
earlier 0.83 by the earlier separate networks, which had two hidden layers and
cost 1.4 to 1.9 times the one-layer ones. So "about a third cheaper for a given
kind of neuron" holds only against the two-layer separate networks.""")


after_m4 = """**What a rule for when to share changed (P1, P2; new on 16 December 2026).**
Finding P1 (13 December 2026, about 23:45 UTC, round eleven) put tasks in
groups of neurons. Before a task is taught, the learner runs a join test:
the group answers 32 of the new task's questions once, with no training, and
the task joins the group only if its loss (a measure of how wrong the answers
are; 0.69 means knowing nothing) is below 0.14. A task that joins skips the
warm-up. On the four bracket tasks the learning compute ratio against
separate networks grown from small was 0.85, 0.88 and 0.87 on three sets of
ten random starts (the third the coordinator's), and below 1 on 30 of 30
runs (good, but narrow). The answering compute ratio was 1.02 (level) and the
memory ratio 0.83 (good). On the 16-task ladder the learning compute ratio was
0.95 (below 1 on 8 of 10 runs), or 1.01 against separately tuned separate
networks. On unrelated tasks no task joined a group on 30 of 30 runs, which
is right, and the ratio was 1.01, 1.03 and 1.06 at 4, 8 and 16 tasks. Bracket
tasks 2 and 4 never passed the join test and make up 61% of the bill. Two
cautions of the agent: the shared learner was tuned harder than the separate
networks, which may favour it by a few percent, and a question reaches its
group because the program looks up the task's name in a table.

Finding P2 (13 December 2026, about 23:50 UTC) ran the three core ideas as
one learner with five written rules: choose the open task whose loss falls
fastest, test every task believed right every 25 steps, practise only a task
a test finds wrong, add 4 neurons when the summed loss stalls, and give up on
a task after three additions that did not help. On the 16-task ladder it used
0.71 and 0.77 times the work of two learners whose practice is laid out by
hand (good; the coordinator's five other starts gave 0.68), but 1.07 times the
work of the round-six chooser, so choosing by "loss falling fastest" added
nothing; the saving comes from leaving learned tasks alone. Against separate
networks grown from small its learning compute ratio on the ladder was about
level (0.96 to 1.17), its answering compute ratio 3.34 (bad) and its memory
ratio 2.11 (bad).

Finding P4 rebuilt four main results as one plain PyTorch program in which the
task arrives as an instruction on ordinary input neurons and all tasks share
the answer neurons. All four bracket tasks were kept on 10 of 10 runs, but
teaching cost 8.8 times separate networks by formula and 2.1 times in seconds
(both bad), and answering cost 5.5 times (bad). The program had no rule for
when to share, so this says the saving does not appear by itself."""
ins("""only against the two-layer separate networks.""", after_m4)

rep("""as many per question of a small task (M4).""",
    """as many per question of a small task (M4). An answering compute ratio above 1
  is bad. The owner ruled on 15 December 2026 that answering more cheaply than
  separate networks is no longer required; section 8 describes what is
  measured instead.""")

# ---------------------------------------------------------------- Result 2
ins("""| Four different skills | Nothing by design | | 8.8 | 25 | |""",
    A + """ The row "Random tables on the same two numbers" teaches answers drawn by
chance. Under the owner's rule of 15 December 2026 (wiki/Formal definitions.md,
section 0a), a learner we keep or build on is never taught a false answer, and
a made-up answer is allowed only as a labelled control in a network that is
thrown away. The numbers stand as measured; what is in doubt is whether such
tasks are fair lessons for a learner. The "different operations" rows teach
true arithmetic and are not affected.""")

ins("""where the original recipe cost 0.73 (M7).""",
    A + """ The statement that the cost "grows faster than the number of tasks" is true
of the learner that was run here, with open weights and practice laid out by
hand. Finding P2 (13 December 2026, about 23:50 UTC) ran a learner with its own
rules for practice and growth on 4, 8 and 16 different operations on the same
two numbers and got a learning compute ratio of 0.76, 0.64 and 0.58 (below 1 is
good; the coordinator's repeat gave 0.59 at 16 tasks), and finding P1 gave 1.01,
1.03 and 1.06. What is in doubt is the general claim: the comparison in P2 gave
the shared learner two advantages the separate networks did not have, which the
finding states, so more investigation is needed before either figure is taken
as the answer.""")

rep("""**What it means.** The one-network milestone is real for tasks that build on
each other, and it has not been shown for tasks that do not. That is the main
open problem (section 7).""",
    """**What it means.** The saving in training steps is real for tasks that build
on each other, and it is not yet a saving in compute against the cheapest
separate networks (see Result 1). For tasks that do not build on each other
it has not been shown. That is the main open problem (section 7).""")
ins("""it has not been shown. That is the main open problem (section 7).""",
    W + """ The 13 December draft said "the one-network milestone is real for tasks
that build on each other". Findings N4 and O1 showed it is real against fixed-size
separate networks only; against the cheapest ones the first figure is 2.0 to
2.64 times, and finding P1 brought it to 0.85 to 0.88 times on the four bracket
tasks only.""")

ins("""A network with closed gates behaves like separate networks stored together.""",
    A + """ The switching-off figure of 96% comes from a table of on-or-off gates
indexed by task number and closed by a program outside the network, and the
saving is counted, not run. The audit of finding P4 (14 December 2026) found
that this breaks the rule of no outside hands, that with a cost on open gates
0 of 10 runs learned every task when the design was rebuilt, and that with no
cost 39% of neurons stayed on, and skipping them took 1.14 times the seconds of
computing everything. Finding P3 (13 December 2026, about 23:53 UTC) did it with
gates computed by neurons from a written instruction: 30 small true-or-false
tasks in three skills, 24 taught, every one of the 24 right, about 8 neurons
open for a task (6% of 128), two tasks of one skill sharing 16% of their open
neurons against 1.7% for tasks of different skills. Answering compute ratio was
1.13 to 1.29 (bad), since a task still needs about as many neurons as it needs
alone (8 against 7), and the six held-back tasks were answered at 0.70, no better
than copying the nearest task (0.75).""")

# ---------------------------------------------------------------- Result 3
rep("""a cost on open gates, it closed the colour inputs itself,""",
    """a cost on open gates (the known method of L0 regularisation with
hard-concrete gates, Louizos et al. 2018, here used on input planes), it closed
the colour inputs itself,""")

# ---------------------------------------------------------------- Result 4
rep("""### Result 4. Growing a network from one neuron, with weight decay, finds rules that a large network does not (M2, L1)""",
    """### Result 4. Growing a network from one neuron, with weight decay, answered more held-back sums and comparisons than a large network, but it is not shown to find the rule (M2, L1, O2, P4, P6)""")

rep("""**What it means.** The network with the least work is also the one that
generalises, where a small rule exists and the network has the parts to
express it. That argues for building networks up from nothing. It does not
help where the parts are missing.""",
    """**What it means.** On sums and comparisons the network with the least work
answered more held-back questions than the large one, where a small rule
exists and the network has the parts to express it. That argues for building
networks up from nothing. It does not help where the parts are missing.""")
ins("""It does not
help where the parts are missing.""" if False else """It does not help where the parts are missing.""",
    A + """ The draft title said the grown network "finds rules". The held-back score
of 0.35 to 0.46 on sums equals the score of the shortcut "a + b is the same as
b + a" (0.38 to 0.46), so it does not show that the network learned arithmetic.
The effect of weight decay and a small network is the known grokking result at
small scale. In the one plain program of finding P4, with each number given as
one value, a network grown to 3 neurons answered 93% of unseen sums, but a
fixed network of 64 neurons also answered 90%; with each digit on its own input
both answered 0%. So "a large network only memorises" was not seen in that
program. The agent's best figure in finding P6 (0.71 with 2 neurons) was the best
of five settings tried on the same six random starts, and the coordinator's
repeat gave 0.67.

New since 13 December 2026. Finding O2 (13 December, about 22:55 UTC) showed that
"add a neuron when learning stalls, then remove what is not needed" reached the
proven smallest network on 360 of 360 runs, on tiny true-or-false tasks that need
at most one hidden neuron. Grow-then-prune is published (NeST, cascade-correlation
with pruning); what we have is the check against a proven smallest network. Finding
P6 (14 December, about 01:20 UTC) ran the policy on tasks that need several hidden
neurons. With product neurons it ended at the smallest known network on 10 of 10
runs on the calculator task (4 neurons), bracket task 1 (3) and bracket task 2
(8, two layers). With adding neurons only it learned the calculator on 6 of 10
runs and bracket task 2 on 0 of 10. On unseen questions it learned the rule in
part for sums (0.71, as above) and for comparisons (0.88 to 0.90; always giving
the commonest answer scores 0.36), but on the calculator and both bracket tasks
every network only memorised (0.00 to 0.30 against 0.19 to 0.33 for the commonest
answer).""")

# ---------------------------------------------------------------- Result 6
rep("""after two-term sums, were not
answered at all.""",
    """after two-term sums, were not
answered at all. Finding N1 (13 December 2026, about 20:31 UTC) added attention over
the recent symbols, which did not fix this, though given a few examples of longer
sums the network picked them up about three times better than one without
attention.""")

# ---------------------------------------------------------------- Section 5 table
rep("""| A growth rule that adds a neuron when learning stalls learns tasks that gradient descent alone cannot |""",
    """| A growth rule that adds a neuron when learning stalls learns tiny true-or-false tasks that gradient descent alone cannot |""")

ins("""once a reader has been trained on about 300 pictures | 0.705 either way | I1 |""",
    """Notes on rows of this table, written on 16 December 2026.

- Row "ReLU neurons with a gate and a cost on activity" (K4). """ + A + """ "Each task fires
  about 8% of a shared network" is a count on paper. Finding P4 found that silent
  neurons were still multiplied in the code, and that skipping them was not faster.
- Row "The champion fires sparsely" (J3). """ + A + """ The 12.6% is a count of silent
  neurons on paper; the saving has not been timed.
- Row "A growth rule that adds a neuron when learning stalls" (C2). """ + A + """ The
  result is on tiny true-or-false tasks only ("Same" on 10 of 10 runs against 0 of 10).
  Finding P6 shows the policy fails with adding neurons on bracket task 2 (0 of 10
  runs), and grow-then-prune is a published idea.
- Row "A learner that picks its own next task" (K3). The row says the saving comes
  mostly from not training tasks already learned. That is the part we may claim; picking
  the next task by learning progress is published (Matiisen et al. 2017, Teacher-Student
  Curriculum Learning), and finding P2 found that choosing by "loss falling fastest"
  added nothing over the round-six chooser.
- Row "Going back only to a task that has slipped" (E1). This is rehearsal triggered by
  measured forgetting. What we add is that the tests are charged.""")

# ---------------------------------------------------------------- Section 6 table
rep("""| A board reader trained on one view | It would survive a shift of half a cell | It broke at a shift of 3 pixels. Fixed by a first step that finds the board | I2, J9 |""",
    """| A board reader trained on one view | It would survive a shift of half a cell | It broke at a shift of 3 pixels. Fixed by a first step that finds the board | I2, J9 |
| Three in a row carries over to four in a row | A network taught two and three in a row would reach 0.90 exact score on four in a row before playing it | 0.77 to 0.84 in five designs, where random play scores 0.769 (bad); no design needed fewer games than starting from nothing. Four in a row did help three in a row (0.856 against 0.68) | O3, P7 |
| Kinds of neuron beyond four, a charge for each kind, and bundles of two neurons | Fewer kinds and reusable bundles | Four kinds (adding, product, softmax group, maximum) cover eight of nine tasks; the charge changed nothing and no bundle helped | P5 |
| A small grown network learns the rule on the calculator and the bracket tasks | Held-back share well above the commonest answer | 0.00 to 0.30 against 0.19 to 0.33 for the commonest answer: it memorised | P6 |
| The main sharing results rebuilt as one plain program | They carry over | Tasks were kept, but teaching cost 2.1 times (seconds) and answering 5.5 times separate networks, and 32 unrelated tasks were kept on 7 of 10 runs | P4 |""")

ins("""| The main sharing results rebuilt as one plain program | They carry over |""" if False else """and 32 unrelated tasks were kept on 7 of 10 runs | P4 |""",
    """Notes on rows of this table, written on 16 December 2026.

- Row "Open weights for many unrelated tasks". """ + A + """ The 49 to 69 times is for the
  learner with open weights and practice laid out by hand. A learner with its own rules for
  practice and growth cost 0.58 at 16 tasks (P2), against separate networks that were given
  fewer of its advantages; see the correction in Result 2.
- Row "Regions of the network that follow skills would arise by themselves". """ + A + """
  The 27% against 20% and the 3.9% against 0.6% (L5) come from gates set by a table outside the
  network. Finding P3, with gates computed by neurons, found that parts do form: tasks of one
  skill shared 16% of their open neurons and tasks of different skills 1.7%. Whether this
  amounts to an emergent mixture of experts is not shown: each task still kept about as many
  neurons as it needs alone (8 against 7), so Csordas et al. (2021), who report that ordinary
  networks fail to reuse submodules, is not contradicted.""")

# ---------------------------------------------------------------- Section 7 to end
i = src.index("## 7. Open problems, in order of importance")
src = src[:i] + open(sys.argv[3], encoding="utf-8").read().replace("@W@", W).replace("@A@", A)

open(sys.argv[2], "w", encoding="utf-8").write(src)
print("ok")
