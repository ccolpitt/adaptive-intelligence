# 20261216 Brief, round thirteen: `deepshallow`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then findings M2, P6, Q2, Q5 and Q7 in `wiki/Findings.md`, `swarm/agents/qualities/handoff.md` and `growing_networks/work/qualities/ql.py`.
**Your name on the board:** `deepshallow`. **Your folders:** `growing_networks/work/deepshallow/` and `swarm/agents/deepshallow/`.
You may import code from `growing_networks/work/qualities/`, `growrules/`, `durable/` and `taskbank/`; do not change or write files there.
**Your processor core:** logical core 1 only. **Seeds:** 13100 to 13199. **Time:** 150 minutes.

## Background

The project owner's conviction 4: "We prefer the deep type of learning
over memorization, because we believe this is the path to being able to
rapidly master new skills." The owner asked us to "run a ton of
experiments" to classify which kind of learning occurs and "find rules to
encourage the deep useful type of learning vs. memorization."

What is known. The qualities of learning came apart (finding Q7): growing
from one neuron with weight decay learned the rule best (held-back
accuracy 0.63 to 0.92) but was the least durable (0.01 to 0.33); teaching
related tasks together lasted longest. A curvature method fits shown
questions in tens of exposures but learns the rule no better (finding
Q5). Showing learned tasks again at growing intervals makes them last
(finding Q2), but with all practice stopped three quarters are forgotten.

## The question

> **Which rules of teaching give learning that both learns the rule and
> lasts, and can we tell early, during learning, which kind of learning
> is happening?**

## What to do, in order

1. **Classify each run** with the measuring kit of `qualities` into four
   kinds, with the thresholds written down first: memorised (training
   questions right, held-back accuracy near the commonest-answer share);
   rule learned but fragile (high held-back accuracy, low durability);
   lasting but memorised; deep (high held-back accuracy and durability
   clearly above the commonest-answer share). Use only tasks with at
   least 20 held-back questions.
2. **Many small experiments.** At least 20 rules of teaching, each tried
   on at least six tasks of the task bank and ten random starts:
   combinations of weight decay, growing from small, removing neurons
   after learning, teaching related tasks together, spaced showings
   again, the curvature method, noise added to inputs or weights, fewer
   different questions shown, and two or three ideas of your own. Run
   many cheap runs rather than few large ones.
3. **Find which rules give the deep kind** most often, per exposure spent.
   Look especially for rules that keep the held-back accuracy of growing
   with weight decay while fixing its durability.
4. **Durability with no practice at all.** Find whatever raises it.
5. **An early sign.** Find a signal read during learning (for example the
   size of the first-layer weights, which went with later help in finding
   Q7) that predicts the kind of learning a run will end with. Test it on
   new seeds.

## What to hand back

- `swarm/agents/deepshallow/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
