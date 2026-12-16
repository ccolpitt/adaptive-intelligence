#!/usr/bin/env python3
"""Applies the round-twelve corrections to docs/findings-report-draft.md.
Reads the original from argv[1], writes the result to argv[2]."""
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()

W = "*Corrected 16 December 2026: the agent was wrong.*"
A = ("*Corrected 16 December 2026: the agent made an assumption that does not "
     "hold, and more investigation is needed.*")

# node -> neuron (terms of wiki/Glossary.md)
src = src.replace("Nodes", "Neurons").replace("nodes", "neurons")
src = src.replace("Node", "Neuron").replace("node", "neuron")


def rep(old, new, count=1):
    global src
    pat = r"\s+".join(re.escape(w) for w in old.split())
    found = re.findall(pat, src)
    if len(found) != count:
        raise SystemExit("anchor found %d times (want %d): %r" % (len(found), count, old[:70]))
    src = re.sub(pat, lambda m: new, src)


def after(anchor, addition):
    """Insert `addition` (a new paragraph) after the paragraph that ends with `anchor`."""
    pat = r"\s+".join(re.escape(w) for w in anchor.split())
    m = list(re.finditer(pat, src))
    if len(m) != 1:
        raise SystemExit("after-anchor found %d times: %r" % (len(m), anchor[:70]))
    global_end = m[0].end()
    # extend to end of the line
    nl = src.find("\n", global_end)
    if nl < 0:
        nl = len(src)
    return_src = src[:nl] + "\n\n" + addition.strip("\n") + src[nl:]
    return return_src


def ins(anchor, addition):
    global src
    src = after(anchor, addition)


# ---------------------------------------------------------------- title and top
rep("# 20261213 What we have found so far: a draft report",
    "# 20261213 What we have found so far: a draft report\n\n"
    "Corrected on 16 December 2026; the corrections are marked in the text.\n\n"
    "Each correction is one sentence in italics that begins \"Corrected 16 December 2026\" and says "
    "which of two kinds it is. \"The agent was wrong\" means a later check on other random starts, "
    "or a fairer comparison, gave a different result. \"The agent made an assumption that does not "
    "hold, and more investigation is needed\" means the number stands but rests on something now in "
    "doubt. Section 8 lists what is new since 13 December and the owner's rulings of 15 December. "
    "Section 9 says what is already published.")

rep("Result 1 needs rewriting with that in it.*",
    "Result 1 has now been rewritten with that in it (16 December 2026).*")

rep("The experiments were run on 12 and 13 December 2026.",
    "The experiments were run on 12 to 14 December 2026; the corrections of 16 December draw on "
    "findings N4, O1 to O3 and P1 to P7.")

# ---------------------------------------------------------------- section 1 short version
rep("""- One small network can be taught many tasks one after another, keep every
  one of them, and cost less compute than a separate network for each task.
  This holds only when each task contains the one before it, and the margin
  is about a third at best (section 4, results 1 and 2).""",
    """- One small network can be taught many tasks one after another and keep
  every one of them, and it stores fewer numbers than a separate network
  for each task. Whether it costs less compute to teach depends on what it
  is compared with (section 4, results 1 and 2). Against separate networks
  of a fixed size, tuned by hand, it cost 0.62 to 0.85 times as much
  (below 1 is good). Against separate networks that start small, grow when
  stuck and begin with a short warm-up, which are the cheapest we know, it
  cost 2.0 to 2.64 times as much (bad). Only a rule that shares neurons
  where a quick test says to brought it to 0.85 to 0.88 times, narrowly,
  on the four nested bracket tasks. """ + W + """ The 13 December draft said
  the single network cost less compute than separate networks, by about a
  third; findings N4 and O1 (a fairer comparison) found 2.0 to 2.64 times, and finding P1
  restored a narrow saving. """ + A + """ Every compute figure here is a
  count added up by a formula, none was timed on running code, and in most
  of these experiments the program picks the answer neurons by the task's
  name; this breaks the owner's rule of no outside hands (finding P4).""")

rep("""- Several earlier hopes failed. The table in section 6 lists them.""",
    """- Several earlier hopes failed. The table in section 6 lists them.
- On 15 December 2026 the owner ruled that every task a learner is taught
  must be true, that the number of showings of each question needed to
  learn (the exposures) must be reported, that learning is judged by its
  quality and not only by "every question right", and that answering more
  cheaply than separate networks is no longer required (section 8).""")

# ---------------------------------------------------------------- section 2 terms
rep("""- **Neuron.** One artificial neuron. A **hidden neuron** is a neuron between the
  inputs and the answer; "the network has 64 neurons" means 64 hidden neurons.
  The number of hidden neurons is our measure of a network's size.""",
    """- **Neuron.** One artificial unit of a network. A **hidden neuron** is a
  neuron between the inputs and the answer; "the network has 64 neurons"
  means 64 hidden neurons. The number of hidden neurons is our measure of a
  network's size. (Earlier versions of this report said "node".)""")

rep("""A part of a network that does not fire (outputs
  zero) costs nothing.""",
    """A part of a network that does not fire (outputs
  zero) costs nothing in this count.""")

ins("""the ratios in this
  report compare compute only.""",
    A + """ "A part that does not fire costs nothing" is a count on paper, not a measured
time. Finding P4 (14 December 2026) found that no compute figure in the
project had ever been timed on running code, and that in one test, skipping
the neurons that were switched off took 1.14 times the seconds of computing
everything. What is in doubt is every ratio in this report that depends on
this count; where a stopwatch figure exists the text says so.""")

rep("""- **The one-network ratio.** The compute of teaching N tasks one after
  another to a single network, divided by the compute of teaching each task
  to its own network. Both sides count everything: training, practice on
  old tasks, tests, and failed attempts. A ratio below 1 means the single
  network was cheaper. Every task must be right on every question for a
  run to count.""",
    """- **Learning compute ratio** (this report's first version called it "the
  one-network ratio"). The compute of teaching N tasks one after another to
  a single network, divided by the compute of teaching each task to its own
  network. Both sides count everything: training, practice on old tasks,
  tests, and failed attempts. A ratio below 1 means the single network was
  cheaper to teach, which is good. Every task must be right on every
  question for a run to count. Two more ratios are used where named. The
  **answering compute ratio** is the compute to answer one question on the
  shared network divided by the same on the separate network for that task;
  below 1 is good. The **memory ratio** is the numbers the shared network
  stores divided by the numbers all the separate networks store together;
  below 1 is good. These are three different numbers and are never called
  by one name.""")

rep("""- **Mixed lessons.** While a new task is being learned, each step also
  trains the few old tasks that are currently doing worst.""",
    """- **Mixed lessons.** While a new task is being learned, each step also
  trains the few old tasks that are currently doing worst. (The literature
  calls this rehearsal.)""")

rep("""A **product
  neuron** outputs the product of two weighted sums of its inputs.""",
    """A **product
  neuron** outputs the product of two weighted sums of its inputs. Neurons
  that multiply are published under other names (product units, sigma-pi
  units, quadratic neurons, gated linear units); they are a known extension,
  not our invention. What is ours is the measured size reduction on our
  tasks and the growth rule that picks them.""")

# ---------------------------------------------------------------- section 3
ins("""across sets of runs (K2). Both findings say so.""",
    """- One network for the four bracket tasks first cost 0.71 of the separate
  networks (K1), then 0.85 against fairly tuned fixed-size ones, then 2.0 to
  2.64 times against separate networks grown from small with a warm-up (N4,
  O1, found 13 December 2026, about 21:04 and 22:55 UTC), then 0.85 to 0.88
  times once a quick test decided where to share (P1, 13 December, about
  23:45 UTC). Each change came from making the comparison fairer or the
  learner better.
- An audit of all 85 findings against the owner's rule of no outside hands
  (P4, 14 December 2026, about 00:28 UTC) found 20 that break it when the
  network answers, mostly because the program picks answer neurons by the
  task's name. It also found that no compute figure had been timed. Three of
  four main results did not carry over when rebuilt as one plain PyTorch
  program; the one program had no rule for when to share, so this says the
  results do not carry over by themselves, not that the ideas are wrong.
- The held-back score of the grown network on sums (0.35 to 0.46, M2) equals
  the score of the shortcut "a + b is the same as b + a" (0.38 to 0.46), so
  it does not show that the network learned arithmetic (the `sources`
  note of 13 December 2026, point 8).""")

# ---------------------------------------------------------------- Result 1
rep("""### Result 1. One network can learn tasks one after another for less compute than separate networks, when each task contains the one before (K1, L4, M4)""",
    """### Result 1. One network can learn tasks one after another and keep them all; whether it costs less compute to teach than separate networks depends on which separate networks it is compared with (K1, L4, M4, N4, O1, P1, P2, P4)

""" + W + """ The 13 December heading said one network could learn the tasks for
less compute than separate networks when each task contains the one before.
That holds only against separate networks of fixed size and not against the
cheapest ones; see the paragraphs marked below and the new paragraphs after
the section "A correction, and a better comparison".""")

ins("""8,739 for the four separate networks.""",
    W + """ The ratios of 0.71 to 0.85 compared the one network with separate
networks of a fixed size. Finding N4 (13 December 2026, about 21:04 UTC)
compared the same learner with separate networks grown from small and given
a warm-up of a few training steps, which cost about 0.63 times the fixed-size
ones. Against those, the one network cost 2.0 times as much (bad), 2.55 times
on the coordinator's five other random starts, and finding O1 (about 22:55
UTC) gave 2.64, and 2.45 on the coordinator's ten other starts. Against
fixed-size separate networks with one hidden layer the same recipe cost 1.23
to 1.36 times. The saving in training steps survives: bracket task 3 needed
70 to 80 steps on the shared network against 475 to 525 alone (N4).""")
