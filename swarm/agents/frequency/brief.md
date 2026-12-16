# 20261216 Brief, round twelve: `frequency`

**Read first:** `swarm/ROUND12.md` and everything it tells you to read,
above all "Expected cost to answer" at the end of section 2 of
`wiki/Formal definitions.md`. Then findings P3, L5, K4 and P2 in
`wiki/Findings.md`, `swarm/agents/experts/handoff.md` and
`growing_networks/work/experts/exlib.py`.
**Your name on the board:** `frequency`. **Your folders:**
`growing_networks/work/frequency/` and `swarm/agents/frequency/`. You may
import from `growing_networks/work/experts/` and `taskbank/`; do not
change or write files there.
**Your processor core:** logical core 5 only. **Seeds:** 12500 to 12599.
**Time:** 150 minutes.

## Background

Until now we asked whether one shared network answers a question more
cheaply than separate networks, one for each task. It never did: 1.02 to
5.5 times the cost (findings P1 to P4). On 15 December the project owner
changed the question:

"There is value in being able to master multiple skills in one agent.
Maybe inference will always be more expensive, but the ratio of
expensiveness grows logarithmically vs. linearly with increasing
diversity of task behavior. Maybe change the mental model to something
where we want to minimize the cost to answer, maybe the expected value of
the cost to answer, over the frequency that tasks occur. As experience
emerges, the policy should learn to maximize efficiency on the more
frequent tasks. I think in neuro the left brain tends to automate what
the right brain does laboriously the first time."

The **expected cost to answer** is the compute to answer one question of
each task, averaged with each task weighted by how often it is asked (its
**task frequency**). In round eleven a network set its own switches from
a written instruction and left about 8 of 128 hidden neurons on for a
task, with all 24 tasks right (finding P3). That design is your starting
point.

## The question

> **How does the expected cost to answer grow as one network learns more
> skills, and can a learner make the tasks it is asked most often the
> cheapest to answer?**

## What to do, in order

1. **The growth law.** Teach one network 2, 4, 8, 16, 32 and, if time
   allows, 64 tasks drawn from several skills of the task bank and of
   `experts`. Every task must end with every question right. Measure the
   compute to answer one question of each task (count the arithmetic
   really done, with switched-off neurons really skipped) and the
   expected cost to answer with equal task frequencies. Does it grow like
   the number of tasks, like its logarithm, or stay level? Fit both
   curves and say which fits. Report stored numbers too. Six random
   starts.
2. **What separate networks cost when counted fairly.** One small network
   for each task, plus whatever must choose which network answers a
   question. Count that chooser.
3. **Uneven frequencies.** Give the tasks frequencies that fall off
   steeply (the most frequent task asked far more often than the least).
   Add to learning a rule that makes frequent tasks cheap: for example a
   cost on each switched-on neuron that is larger for a task asked more
   often. Does the expected cost to answer fall, with every task still
   right? Which tasks pay for it?
4. **Automating with experience.** Let the learner answer a long stream
   of questions drawn by frequency. Add a rule, inside the learner, that
   notices which tasks it is asked most and gives each of them a shorter
   path through the network (fewer neurons on), keeping the long path for
   rare tasks. Report the expected cost to answer at the start and at the
   end of the stream, and whether any task was lost.
5. **In seconds as well as by count**, on batches large enough that the
   time to call the code does not swamp the arithmetic.

## What to hand back

- `swarm/agents/frequency/handoff.md`, dated in its title. Sections: the
  plain answer; the growth-law table and fit; fair separate networks;
  uneven frequencies; automating with experience; the rule of no outside
  hands; the rule that tasks must be true; how sure you are; the command
  that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
