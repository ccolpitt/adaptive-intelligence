# Brief, round nine: `copyadapt`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND9.md`,
then findings K1, M4, M6 and M7 in `wiki/Findings.md`,
`swarm/agents/deepladder/handoff.md`, `swarm/agents/decide/handoff.md` and
`swarm/agents/scaling/handoff.md`.
**Your name on the board:** `copyadapt`. **Your folders:**
`growing_networks/work/copyadapt/` and `swarm/agents/copyadapt/`. You may
import code from `growing_networks/work/deepladder/`, `ladder16/`,
`decide/` and `unrelated/`; do not change or write files there.
**Your processor core:** logical core 1 only. **Time:** 150 minutes.

## Background

On the nested bracket tasks, weights left open let an earlier task shorten
the training of a later one: B3 costs 0.40 times its cost alone when taught
after B1 and B2. That is where the one-network saving comes from. But open
weights disturb old tasks, which then need lessons, and on unrelated tasks
that cost grows without limit. Freezing old neurons removes the
disturbance and, in earlier rounds, also removed the saving: a later task
could read frozen neurons but could not reshape them, and it took as many
steps as alone.

There is a middle way nobody here has tried. Give the new task its **own
copy** of the old neurons it might use, and let the copy change. The
originals stay frozen, so old tasks cannot slip and need no lessons. The
new task starts from what was learned, as with open weights. The price is
memory: neurons are duplicated.

## The question

> **Does a new task that starts from its own changeable copy of old
> neurons learn as fast as with open weights, with old tasks untouched and
> no lessons, and what does the copying cost in memory?**

## What to do, in order

Give the separate networks every trick your learner gets
(`swarm/ROUND9.md`).

1. **Bracket tasks B1 to B4.** Four arms on the same seeds: weights left
   open with lessons (round eight's best); frozen old neurons that are
   read but not changed, plus fresh neurons; a changeable copy of all old
   neurons, plus fresh neurons; separate networks. Report steps and
   compute per task, the total ratio, whether every task is right, and
   stored weights.
2. **Is it reuse or a warm start?** The copy arm with the old tasks
   having had shuffled answers.
3. **The whole task ladder** with the copy arm. The figure to beat is
   about 0.65 times separate networks of the same kind of neuron.
4. **Copy less.** Copying everything multiplies memory by the number of
   tasks. Try: copy only the neurons the most related old task relies on
   (found by switching neurons off); copy, train, then merge back the
   copies that barely changed (share the original again when a copy's
   weights stayed within a small distance); copy only the last layer.
   Report compute and memory for each.
5. **Unrelated tasks.** The copy arm on different operations on the same
   numbers at 4, 8 and 16 tasks. It should stay near separate networks,
   since nothing is disturbed. Does starting from a copy of unrelated
   neurons help, hurt or do nothing against fresh neurons?
6. **Memory against compute.** Work in this project is 60 parts compute to
   40 parts memory. Report both, and the combined figure, for the best
   arm on the ladder and on unrelated tasks.

## What to hand back

- `swarm/agents/copyadapt/handoff.md` in full sentences, with the tables.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
