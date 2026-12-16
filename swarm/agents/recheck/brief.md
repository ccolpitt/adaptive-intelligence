# 20261216 Brief, round thirteen: `recheck`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then `swarm/agents/nohands/audit.md`, `swarm/agents/oneprogram/handoff.md`, and the findings it names below in `wiki/Findings.md`.
**Your name on the board:** `recheck`. **Your folders:** `growing_networks/work/recheck/` and `swarm/agents/recheck/`.
You may import code from `growing_networks/work/oneprogram/` and `taskbank/`; do not change or write files there.
**Your processor core:** logical core 9 only (it shares a real core with another agent; keep runs short). **Seeds:** 13700 to 13799. **Time:** 150 minutes.

## Background

The project owner: "Please continue to be paranoid and revisit what we
think was true." The audit of finding P4 found that 20 of 85 findings
break the rule of no outside hands, and that no compute figure had been
timed. Round twelve built one PyTorch program that meets the rule on
nine of its ten questions (finding Q3, `growing_networks/work/oneprogram/op.py`).

## The question

> **Which of our older headline findings still hold when rebuilt in the
> one program that meets the rule of no outside hands, and which do not?**

## What to do, in order

1. **Pick six findings** whose verdicts others rely on, from the list of
   headline breaks in `swarm/agents/nohands/audit.md` and from the
   convictions table of `wiki/Findings.md`: at least K1 or L4 (one
   network cheaper on nested tasks), K3 or E1 (choosing the next task;
   going back only to slipped tasks), C2 (adding a neuron when stuck
   learns what training alone cannot), and M2 (small grown networks
   answer held-back sums).
2. **For each, write down first** what it claimed, what would count as
   holding, and what would count as failing.
3. **Rebuild each in the one program**, with an instruction that
   describes the task and shared answer neurons. Ten random starts. Time
   in seconds as well as by formula.
4. **A verdict for each**: holds, holds in part (say what part), or does
   not hold. For each that does not, say whether the original agent was
   wrong, or made an assumption that does not hold and more investigation
   is needed. These two labels are the owner's; use exactly them.

## What to hand back

- `swarm/agents/recheck/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
