# 20261216 Brief, round twelve: `oneprogram`

**Read first:** `swarm/ROUND12.md` and everything it tells you to read.
Then findings P1, P2, P3 and P4 in `wiki/Findings.md`, and the handoffs
and code of the four agents behind them:
`swarm/agents/nohands/handoff.md` (`growing_networks/work/nohands/onenet.py`),
`swarm/agents/joinsmall/handoff.md` (`joinsmall/jg.py`),
`swarm/agents/selfpaced/handoff.md` (`selfpaced/sp.py`, `sp_torch.py`),
`swarm/agents/experts/handoff.md` (`experts/exlib.py`).
**Your name on the board:** `oneprogram`. **Your folders:**
`growing_networks/work/oneprogram/` and `swarm/agents/oneprogram/`. You
may import from the four folders above and from `taskbank/`; do not
change or write files there.
**Your processor core:** logical core 4 only. **Seeds:** 12400 to 12499.
**Time:** 150 minutes.

## Background

The owner's rule of no outside hands says that when the network answers
it does everything itself, that every change while learning is made by a
written rule that runs by itself, and that it all runs as ordinary
PyTorch with savings shown in running code. Round eleven's audit (finding
P4) found that 20 of 85 findings break it, mostly because the program
picks a task's answer neurons from the task's name, and that no compute
figure had ever been timed.

Round eleven also produced three pieces that worked, each in its own
code and each with a look-up by task name somewhere:

- a **quick test of when to share**: before a task is taught, measure how
  well an existing group of neurons already answers it; share only if the
  answer is "well", and do not disturb a task that joins (finding P1);
- a **learner that runs its own practice** by five rules (finding P2);
- **switches set by neurons**: a small group of neurons reads a written
  instruction and switches each hidden neuron on or off (finding P3).

A plain program that met the rule but had none of these kept every
bracket task and cost 2.1 times separate networks in seconds (finding
P4). Rulings of 15 December: the program may say when a task begins and
ends; the instruction must describe the task and may not be a bare task
number; the program may not pick answer neurons by the task's name.

## The question

> **Do the three pieces that worked in round eleven work together as one
> ordinary PyTorch program that meets the rule of no outside hands, and
> what do the three ratios and the exposures come to when they do?**

## What to do, in order

1. **One `torch.nn.Module` and one loop.** The task reaches the network
   only as an instruction on input neurons, built from shared pieces that
   describe the task. All tasks answer on shared output neurons. Switches
   are set by neurons. The quick test, the choice of the next task,
   tests, practice on slipped tasks, adding neurons and giving up are all
   rules in the loop, with their compute counted. Save the trained
   network with `torch.save`, load it, and check the answers are
   identical.
2. **Tasks.** The four bracket tasks; the 16-task ladder; and from the
   task bank one chain of at least five tasks that build on each other,
   and the same tasks shuffled.
3. **Against separate networks** given the same rules (grown from small,
   same step sizes, same tests). Ten random starts.
4. **Report** exposures to learn; the learning compute ratio and the
   memory ratio, by formula and in measured seconds; the expected cost to
   answer with equal task frequencies; and the ten questions of section 0
   of `wiki/Formal definitions.md`, each answered yes or no.
5. **Take the pieces out one at a time** to show what each is worth.
6. **Say where the cost is**, and what you would change first.

A result worse than finding P1 is acceptable and useful. A program that
quietly breaks the rule is not.

## What to hand back

- `swarm/agents/oneprogram/handoff.md`, dated in its title. Sections: the
  plain answer; the program, exactly (inputs, outputs, every rule); the
  table of results; the pieces taken out; the ten questions; the rule
  that tasks must be true; how sure you are; the command that would show
  you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
