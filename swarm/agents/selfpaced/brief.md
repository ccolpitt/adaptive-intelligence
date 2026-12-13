# 20261214 Brief, round eleven: `selfpaced`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND11.md`,
then findings K3, E1, O1, M7 and L6 in `wiki/Findings.md`,
`swarm/agents/chooser/handoff.md`, `swarm/agents/chooser/proposal-rule.md`,
`swarm/agents/growshared/handoff.md` and `swarm/agents/scaling/handoff.md`.
**Your name on the board:** `selfpaced`. **Your folders:**
`growing_networks/work/selfpaced/` and `swarm/agents/selfpaced/`. You may
import code from `growing_networks/work/chooser/`, `growshared/`,
`scaling/` and `unrelated/`; do not change or write files there.
**Your processor core:** logical core 0 only. **Time:** 150 minutes.

## Background

The project owner named two findings as core ideas and asked us to keep
working on them.

- **A learner that picks its own next task.** In round six a learner was
  given all 16 tasks of the task ladder at once and chose at each step
  which task to train. Choosing the task whose loss was falling fastest
  used 0.71 times the work of the fixed easy-to-hard order. Most of the
  saving came from one simple thing: not training tasks it had already
  learned (finding K3).
- **Going back only to a task that has slipped.** A task has slipped when
  a test finds that it was fully right before and no longer is. Practising
  only slipped tasks matched practising everything, at about a fifth of
  the work (finding E1).

The owner's wider wish, from earlier: the system should want to learn. It
should ask for a problem "only a little harder than it can solve", and
"experience frustration when its network can't solve a problem and it
needs extra capacity".

Today these pieces live in separate experiments, and in each one an
outside program still decides something: the order of the stages, when a
stage ends, when to test. The owner's rule of no outside hands says every
such decision must be made by a rule that is part of the system.

## The question

> **Can one learner run all of its own practice (choose the next task,
> leave alone what it has learned, return only to what has slipped, and
> add neurons when it is stuck) and learn a set of tasks with less work
> than a learner whose practice is laid out for it?**

## What to do, in order

1. **One learner, four rules, nothing decided outside.** The learner is
   handed a set of tasks and nothing else. Its rules: (a) choose the next
   task to train; (b) decide when to test old tasks, and which; (c) give
   an old task practice only when a test shows it has slipped; (d) add a
   neuron when the task it is working on has stalled. Write each rule
   down exactly: what it looks at, what it remembers between steps, what
   it changes. Count every test in the bill.
2. **Against laid-out practice.** On the 16-task ladder, compare with:
   the fixed easy-to-hard order with practice on old tasks at every step;
   the round-seven recipe (fixed order, practice only on slipped tasks);
   and round six's chooser. Ten runs from random starts not used for
   tuning. Report total compute, how often tasks slipped, and the order
   in which tasks were learned.
3. **How to notice a slip cheaply.** Testing every old task often is
   costly; testing rarely lets damage pile up. Try: test the tasks that
   share most neurons with the task being trained; test a few questions
   of each; test more often just after a new task begins. Report the bill
   and whether any task ended wrong.
4. **Tasks that are too hard, and tasks that teach nothing.** Add to the
   set a task the network cannot learn at its size, a copy of a task it
   already knows, and a task with random answers. A learner that wants to
   learn should spend little on all three. Does it? Does rule (d) fire on
   the too-hard task and then learn it?
5. **Unrelated tasks.** Run the best learner on the "different operations
   on the same two numbers" family of finding L6, where laid-out practice
   with open weights cost 57 times separate networks at 16 tasks. Report
   the learning compute ratio at 4, 8 and 16 tasks.
6. **The three ratios** of `swarm/ROUND11.md` for the best learner on the
   ladder, against separate networks grown from small with a warm-up.

## What to hand back

- `swarm/agents/selfpaced/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; the four rules,
  exactly; the table of learners against compute and slips; the rule of
  no outside hands; how sure you are; the command that would show you
  wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
