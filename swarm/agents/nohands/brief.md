# 20261214 Brief, round eleven: `nohands`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND11.md`,
then section 0 of `wiki/Formal definitions.md` (read it twice), the
opening of `wiki/Findings.md` down to the index, and the entry dated
"13 December 2026, 22:08 UTC" in `wiki/While you were away.md`.
**Your name on the board:** `nohands`. **Your folders:**
`growing_networks/work/nohands/` and `swarm/agents/nohands/`. You may read
any file and import any agent's code; do not change or write files
outside your two folders.
**Your processor core:** logical core 7 only. **Time:** 150 minutes.

## Background

On 13 December 2026 the project owner set a rule: "We have no acts of
god. The whole system needs to work in PyTorch, or a framework like that.
Once we have an artifact with rules and inference rules, there should be
no additional interventions. We can have a neuron that inhibits another
neuron, but we can't reach into the network and turn parts of it off when
we give the network tasks."

The rule is written out in three parts in section 0 of
`wiki/Formal definitions.md`:

1. When the network answers, it does everything itself. Only the
   question and any instruction come from outside, through ordinary
   inputs.
2. When the network learns, every change is made by a rule that is part
   of the system and runs by itself, with its compute counted.
3. It runs as ordinary code in PyTorch or the like, and a saving must be
   measured in running code, not only counted on paper.

The coordinator made a first, quick check and found breaks. The largest:
the result that each task switched off 96% of a shared network used a
table of on-or-off settings per task, looked up by the task's number, and
closed by a program outside the network. Savings from switched-off
neurons were counted on paper while the code still did the arithmetic.
And in every experiment that teaches tasks one after another, an outside
program tells the learner when a new task begins and which task each
question belongs to.

Nobody has gone through the findings one by one.

## The question

> **Which of our findings meet the rule of no outside hands, which break
> it and how badly, and do the main results still hold when rebuilt as
> one ordinary PyTorch program that meets it?**

## What to do, in order

1. **The audit.** Go through every finding in `wiki/Findings.md` that
   involves a network being taught or answering (most of Parts 1 to 5
   and 7 to 9). For each, read enough of the agent's code to say, for
   each of the three parts of the rule: met, broken, or cannot tell, and
   in one plain sentence why. Then one line on what would have to change.
   Give the result as a table, most serious breaks first. Be strict and
   be fair: an instruction arriving on input neurons is allowed; a
   look-up by task number outside the network is not; a growth rule that
   runs by itself is allowed; a person or a tuning loop choosing a
   setting per task is not.
2. **The grey areas.** Some things need a ruling from the owner. List
   them, each with the two readings. Examples: is it an outside hand that
   the program presents tasks one at a time and says when a new one
   begins? Is a separate set of answer neurons per task, chosen by the
   program, an outside hand? Is testing on every question to decide a
   task is learned?
3. **One program.** Build one PyTorch module and one training loop that
   meet the rule in full: the task arrives as an instruction on input
   neurons; a neuron is silenced only by another neuron, through a
   connection that multiplies; neurons are added and removed by rules
   inside the loop; practice on old tasks is decided by a rule; the
   learner decides for itself that a task is learned and moves on. Save
   and reload it with the ordinary PyTorch tools and show that the
   reloaded artifact answers with nothing else attached.
4. **Do the main results survive?** In that one program, repeat as many
   of these as time allows, ten runs each, and report beside the
   original figures: one network keeping every task taught one after
   another (finding J4); the four bracket tasks taught in turn, with the
   three ratios of `swarm/ROUND11.md` (findings K1, N4, O1); a network
   grown from small answering unseen sums (finding M2); switched-off
   neurons, with the saving measured in time as well as counted (finding
   L5).
5. **A checklist** that a later agent can run against its own experiment
   in five minutes: ten or so yes-or-no questions that decide whether
   the rule is met.

## What to hand back

- `swarm/agents/nohands/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; the audit table;
  the grey areas for the owner; what survived in the one program, with
  figures beside the originals; the checklist; how sure you are; the
  command that would show you wrong.
- `swarm/agents/nohands/audit.md`: the full audit, one row per finding.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in three or four sentences, before any detail.
