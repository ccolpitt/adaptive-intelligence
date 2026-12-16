## 7. Open problems, in order of importance

1. **Choosing, per task, between reusing old neurons and taking fresh,
   protected ones.** Reusing is far cheaper in training steps for nested
   tasks and costly for unrelated ones, and fresh neurons cost about as much
   as separate networks for unrelated tasks. The 13 December draft said that
   a short trial could not tell the two kinds apart, and that whether a hard
   gate that costs something to keep open can make the choice was untested
   (L6, M6, M7). @W@ Finding N2 (round nine) had already tested gates that
   cost something to leave on, and no single cost worked for both nested and
   unrelated tasks. Findings O1 and P1 found a test that does tell them apart:
   one pass over 32 questions with no training. On unrelated tasks no task
   joined a group on 30 of 30 runs, and on nested bracket tasks task 3 did.
   What remains open: in P1 the program looks up a task's name in a table to
   find its group, which the owner's rule of no outside hands does not allow,
   and bracket tasks 2 and 4 never join.
2. **Beating the best separate networks, not only matching them.** The 13
   December draft said the one-network ratio was about 0.65 against separate
   networks of the same kind of neuron and about 1 against separate networks
   of product neurons. @W@ Against separate networks grown from small with a
   warm-up, the cheapest we know, the single network cost 2.0 to 2.64 times as
   much (N4, O1) and, with a rule for when to share, 0.85 to 0.88 times on the
   four bracket tasks (P1; below 1 is good). The figure for the 16-task ladder
   is 0.95 to 1.01 (P1). The open step is a shared network that is clearly
   cheaper to teach and not only level, on more than four tasks, with every
   figure timed on running code (P4) and the shared learner and the separate
   networks tuned equally hard.
3. **A network that finds the structure of a task for itself.** The best
   mastery results used an instruction, a code or a separation chosen by a
   person. The network failed in three rounds to learn an instruction for
   itself (J6, D4, D7). The hard gate found one separation (M5), and
   nobody yet knows whether it would find colour where colour does not
   come on its own planes.
4. **Answering what was never seen without being handed the right part.**
   The softmax group generalised, but its reuse at every position was
   given, not found (L2). Longer sentences than those trained are not
   answered, even with attention over the recent symbols (M1, N1).
5. **Sparse firing that also saves work.** The 13 December draft said hard
   gates can close 96% of a network, and it still costs 1.2 times separate
   networks, because each task keeps its own neurons. @A@ The 96% came from a
   table of gates set outside the network (finding L5, audited in P4). With
   gates computed by neurons (P3) a task opens 6% of the neurons and answering
   costs 1.13 to 1.29 times separate networks, and 1.9 times in seconds on one
   core in the agent's measurement (1.3 in the coordinator's), because a task
   still needs about as many neurons as it needs alone. Savings need one
   neuron's work to serve several tasks.
6. **Scale and noise.** Every network here is tiny except the Connect
   Four policy. The board reader fails with noise and lighting (K6, J9).
   Connect Four designs cannot be told apart at 3,000 games with four runs
   (K7, L7).
7. **Thin evidence, and the world model.** Many results rest on three to ten
   runs and one agent's code (H3). The 13 December draft said the world model,
   which the project owner asked for, and a test of whether a softmax group
   over recent symbols helps longer sentences, "are being run now and have no
   finding yet". @A@ This is out of date and was not shown wrong: findings N1
   and N5 (both 13 December 2026, about 20:31 and 21:08 UTC) now exist. I could
   not tell which of the two forms fits and used the second for this reason:
   N5's headline, that a learner planning inside a learned model of a tiny
   physical world needs about 20 times fewer attempts than trial and error, is
   a comparison with a table-based learner in a 16-position world, where
   published model-based reinforcement learning already shows such gains, so
   more investigation is needed. The world-model score the owner asked for is
   defined in `wiki/Formal definitions.md`, section 2a, and has not yet been
   measured for any result in this report.

## 8. New since 13 December 2026 (written on 16 December 2026)

### 8.1 The owner's rulings of 15 December 2026

These are instructions from the project owner; the source is `swarm/ROUND12.md`.

1. **Tasks must be true.** "Skills and tasks must reflect reality. Please do not
   teach learners wrong math, wrong physics or anything that is factually wrong."
   A control with made-up answers is allowed only in a network thrown away after
   the comparison, and must be labelled as a control (`wiki/Formal definitions.md`,
   section 0a).
2. **Few exposures.** An **exposure** is one showing of one question, with its
   right answer, during learning. "A baby probably learns tasks like these by
   being shown a task tens of times." Every experiment now reports the exposures
   to learn beside compute. Learned alone, the 15 easiest of 100 tasks need 10 to
   30 showings of each question, the middle task 295, and the calculator and
   bracket tasks 500 to 1,450 (`growing_networks/work/taskbank/measure_results.json`).
   Tens is the aim; most tasks are far from it.
3. **Learning must be durable and must help later learning.** Six qualities are
   defined in section 2a of `wiki/Formal definitions.md`: held-back accuracy,
   durability, relearning saving, forward help, head start and breadth. This
   report so far measured only held-back accuracy (the share of unseen questions
   answered right) and, for forward help, the number of training steps.
4. **The two-arm test.** In arm A the complex task is taught from nothing; in
   arm B a simpler related task is taught first. The test asks whether arm B needs
   fewer exposures and whether the learning lasts better. Three in a row helping
   four in a row is not given up on (finding P7 below).
5. **The owner's hypothesis**: learning that builds a model of the world is the
   learning that helps with later tasks. The world-model score is defined in
   section 2a; no result here has measured it yet.
6. **The cost to answer.** Answering more cheaply than separate networks is no
   longer required: "bespoke networks will be smaller and cheaper to operate, but
   they by definition will only work on a single skill". What is measured is the
   **expected cost to answer**, the compute per question averaged over how often
   each task is asked, and how it grows with the number of skills. The owner's guess
   is that it grows like the logarithm of the number of skills. Nothing in this
   report measures it yet; the answering compute ratios above are not the same
   thing and are no longer called failures when they are above 1.
7. **The network chooses its own output**, and the program may say when a task
   begins and ends, for now. Kinds of neuron beyond the ordinary adding neuron
   are parked, not dropped. Connect Four is "mastered" when the network, with no
   thinking ahead, beats a player that thinks perfectly 6 or 8 moves ahead.
8. **One set of terms across documents.** This report was changed on 16 December
   2026 to use the terms of `wiki/Glossary.md`: "neuron" for "node", "learning
   compute ratio" for "the one-network ratio".

### 8.2 New findings

- **Reuse check and no warm-up for a joined task (P1).** 13 December 2026, about
  23:45 UTC. Learning compute ratio 0.85 to 0.88 on four nested bracket tasks, below 1
  on 30 of 30 runs; see Result 1.
- **The three core ideas in one learner (P2).** 13 December 2026, about 23:50 UTC; see
  Result 1. A learner that chooses its next task, tests what it believes it knows,
  practises only what slipped, adds neurons when stuck and gives up on a task that
  does not improve ran the 16-task ladder with every task right on 10 of 10 runs.
- **Switches computed by neurons (P3).** 13 December 2026, about 23:53 UTC; see Result 2.
- **Audit against the rule of no outside hands (P4).** 14 December 2026, about 00:28 UTC.
  Of 85 findings, 37 meet part 1 of the rule (the network answers by itself), 20 break
  it, 25 meet it only if a bare task number counts as an instruction, and 3 could not be
  judged. This was read from the findings and the opening of their code, not every line.
- **Four kinds of neuron (P5).** 14 December 2026, about 01:00 UTC. The ordinary adding
  neuron, the product neuron, a softmax group and a maximum neuron give a network within
  a quarter of the smallest known on eight of nine tasks. A growth rule choosing among
  kinds did little better than adding neurons alone.
- **Grow-then-remove on larger tasks (P6).** 14 December 2026, about 01:20 UTC; see Result 4.
- **Three in a row to four in a row (P7).** 14 December 2026, about 01:20 UTC. A network
  taught two and three in a row scored 0.77 to 0.84 on four in a row before playing it,
  where random play scores 0.769 (bad); five designs, six runs each, and a coordinator
  repeat agreed. A longer line helped the shorter: a network taught two and four in a row
  scored 0.856 on three in a row against 0.68 from nothing, and reached 0.90 in 320 games
  against 1,920 to 3,200.
- **Transfer between games (O3).** 13 December 2026, about 23:10 UTC. A network that
  learned three in a row on one small board scored 0.92 to 0.97 on a bigger board before
  playing it (the score is the share of positions where its move keeps the best result
  perfect play allows; 1.0 is perfect), and reached 0.95 in 320 to 640 games against about
  5,920 from nothing. A control with random winners gained nothing. The gain does not last:
  after 20,000 games the carried networks stood at 0.987 against 0.980. Counting the first
  game, there is no saving if only the second game is wanted. Between games with a different
  winning rule nothing carried over (see P7). Six runs for each arm.
- **A larger task bank.** `wiki/The task bank.md`: 130 tasks in 24 skills (61 tasks in 12
  skills before round eleven). For 69 of the 101 tasks whose questions are written out in
  code, the code checks on every question that the task builds on another. Until now almost
  every sharing result rested on three bracket tasks.

### 8.3 What the rulings change in this report

The results above were measured with the earlier requirements. They report
accuracy and compute but not exposures to learn, durability, relearning saving, forward
help of the kind defined on 15 December, or the expected cost to answer. None of them has
been taught a deliberately false answer except the controls named in Result 2 (random
tables) and the coin-flip task of finding P2, which the rule of 15 December now allows
only as a labelled control. I did not check whether the 32 unrelated true-or-false tasks of
finding J4 have random answers.

## 9. What is already published, and what we may claim

This section applies the 14 points of `swarm/agents/sources/note.md`, written on 13
December 2026 by the agent `sources` after reading the literature (138 papers opened, some
only at abstract level). The note's list of what a person with publisher access should
open comes first: Durbin and Rumelhart (1989) and Jayakumar et al. (2020).

**Already known, under other names.**

1. Neurons that multiply are known as product units, sigma-pi units, quadratic neurons,
   gated linear units and attention. We say "multiplicative (quadratic) neurons, a known
   extension". The original of 1989 (Durbin and Rumelhart) was not opened.
2. A learner that picks its next task by learning progress was published in 2017
   (Matiisen et al., Teacher-Student Curriculum Learning), which also revisits tasks that
   get worse and was tried on addition. Our K3 says most of the saving comes from skipping
   tasks already learned; that is what we say.
3. Practising only a task that has slipped is rehearsal triggered by measured forgetting.
   The honest new point is that we charge for the tests.
4. Growing a network and then pruning it is published (NeST, cascade-correlation with
   pruning). We say "on tiny true-or-false tasks" every time, and do not call it a new policy.
5. The quick reuse test (O1, M6) is the same kind of test as LEEP (Nguyen et al., 2020),
   which scores transfer from one untrained pass of a new task through an old model. Ours
   is used as a switch between joining a group and starting fresh.
6. The hard gate that learns which inputs to ignore (M5) is L0 regularisation with
   hard-concrete gates (Louizos et al., 2018), used on input planes.
7. The comparison in N5 is with a table-based learner in a 16-position world;
   published model-based reinforcement learning already shows this kind of gain, at a large
   cost in computation. The part to check against the literature is that outputs given as
   numbers answered about 70% of unseen situations against 8% for one output per value.
8. M2: see Result 4. The weight-decay and small-network effect is the known grokking result
   at small scale.
9. The words "one network is cheaper than separate networks" always carry the qualifier
   "only for nested tasks, and only against separate networks that were not grown from
   small", and the corrections 0.71, 0.85, then 2.0 to 2.64 stand in the same paragraph. The
   field compares accuracy and memory; our accounting of compute ratios may be new.
10. L5 does not show an emergent mixture of experts: each task kept its full neuron count.
    Large language models show emergent sparsity and modules; ours does not yet. Ordinary
    networks are reported to fail to reuse submodules (Csordas et al., 2021).
11. O3 is fine as stated, with six runs per arm. Transfer between board sizes and game
    variants is already known (Soemers et al., 2021). Our specific point is that it vanished
    when the winning rule changed (P7).
12. K2 is a small-scale confirmation. Larger models are reported to use circular, digit-wise
    or Fourier structure for numbers and not a straight line of value, so "numbers become a
    number line" is not claimed.
13. Names to use in anything shared: continual learning (for "one network taught in turn"),
    rehearsal (for "lessons"), forgetting (for "slipped"), parameter isolation (for "fresh
    and protected"), zero-shot task generalisation, compositional generalisation, activation
    sparsity and conditional computation.
14. Several 2026 papers (for example Song and Ye, Manir and Rupa) were read at abstract
    level only.

**Possibly new, at small scale only** (`docs/20261214-recap.md`, section 6): counting the
compute of one shared network against separate networks grown from small, with tests and
practice included; a quick test used as the switch between "share" and "start fresh";
grow-then-remove checked against a proven smallest network on tiny true-or-false tasks; and
game transfer vanishing when the winning rule changes.
