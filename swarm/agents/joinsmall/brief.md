# 20261214 Brief, round eleven: `joinsmall`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND11.md`,
then findings K1, N4, O1, M6 and L6 in `wiki/Findings.md`,
`swarm/agents/growshared/handoff.md` and its `notes.md`,
`swarm/agents/decide/handoff.md`.
**Your name on the board:** `joinsmall`. **Your folders:**
`growing_networks/work/joinsmall/` and `swarm/agents/joinsmall/`. You may
import code from `growing_networks/work/growshared/`, `decide/`,
`copyadapt/` and `unrelated/`; do not change or write files there.
**Your processor core:** logical core 4 only. **Time:** 150 minutes.

## Background

The project owner holds as a conviction that skills sharing one set of
neurons will be learned faster, and with fewer neurons, than skills that
each have a network of their own, and has asked us to keep pressing until
teaching one shared network costs less than teaching separate ones.

The measure is the learning compute ratio: the multiplications and
additions spent teaching the shared learner, divided by the same for
separate networks, one per task. Below 1 is good.

Round ten got it to level. Its best learner keeps tasks in groups of
neurons. Before a new task is trained, the network answers 32 of the
task's questions once inside each existing group, with no training. If
the loss there is already low, the task joins that group and shares its
neurons; otherwise it starts a small network of its own. On the four
bracket tasks (small sums with brackets, each containing the one before)
this cost 0.89 to 0.98 times the best separate networks, and the third
bracket task was learned in 105 training steps instead of 180 (finding
O1).

The agent that found this also named why it is only level. A task that
joins a group runs the whole group's network, about 40 hidden neurons,
from its first step. A separate network for the same task starts at 16
neurons and grows. So the joining task saves steps and pays more per
step. On the 16-task ladder the groups cost 1.10 times, partly because
the 12 small tasks have answer neurons of their own and the quick test
cannot be applied to them.

## The question

> **If a task that joins a group starts on only the part of the group it
> needs, and the small tasks can be tested for joining too, does teaching
> by sharing become clearly cheaper than teaching separate networks?**

"Clearly" means a learning compute ratio below 0.85 as a median over ten
runs from random starts not used for tuning, and below 1 on at least 8 of
the 10.

## What to do, in order

1. **Reproduce** the groups learner and the separate networks of finding
   O1 on the four bracket tasks, counted the same way, on new random
   starts.
2. **Join on a part.** When a task joins a group, let it read only some
   of the group's neurons. Ways to choose them, each of which must be a
   rule the system runs by itself and must be cheap: the neurons whose
   outputs line up best with the new task's answers on the 32 test
   questions; the neurons the most similar old task relies on; start
   with a few and add more of the group's neurons when learning stalls,
   before adding any new ones.
3. **Practice on old tasks.** In round ten this was 35% of the one-network
   bill. In a group, old tasks are damaged when shared neurons change.
   Try: a smaller learning rate on shared neurons than on the task's own;
   lock the shared neurons and give the joining task a few new ones;
   practice only when a test shows a slip.
4. **The small tasks.** Find a test for joining that works when a task
   has answer neurons of its own (for example, train only its answer
   neurons for a few steps on top of each group and compare the loss).
   Then run the whole 16-task ladder.
5. **Tasks that are not related.** Run the best learner on the
   "different operations on the same two numbers" family at 4, 8 and 16
   tasks. The quick test should send each to a network of its own, and
   the ratio should stay near 1. Does it?
6. **The three ratios** of `swarm/ROUND11.md` on the bracket tasks and on
   the ladder, and a table of every version you tried: steps saved,
   learning compute ratio, tasks learned.

## What to hand back

- `swarm/agents/joinsmall/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; the learner,
  exactly; the table of versions; where the remaining cost is; the rule
  of no outside hands; how sure you are; the command that would show you
  wrong.
- Each experiment registered before it runs and reported with a verdict.
  Write predictions before tuning shows the direction; if you could not,
  say so.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
