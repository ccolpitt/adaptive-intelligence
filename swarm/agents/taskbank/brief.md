# 20261214 Brief, round eleven: `taskbank`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND11.md`,
then `wiki/Tasks and skills.md`, `wiki/Representations.md`,
`wiki/Channels and shared outputs.md`, section 2 of
`wiki/Formal definitions.md` (including "When one task builds on
another"), and findings L6, O1, O3, K6, M3 and N5 in `wiki/Findings.md`.
Look at how tasks are built in `growing_networks/core/tasks.py`
(protected: do not edit it), `growing_networks/work/tasks/`,
`growing_networks/work/brackets/data.py` and
`growing_networks/work/unrelated/`.
**Your name on the board:** `taskbank`. **Your folders:**
`growing_networks/work/taskbank/` and `swarm/agents/taskbank/`, and one
new wiki page, `wiki/The task bank.md`.
**Your processor core:** logical core 8 only, and only for short checks.
**Time:** 150 minutes.

## Background

The project teaches small networks exact tasks. A **skill** is a family
of related tasks, a **task** is one member, and a **question** is one set
of inputs with its right answer. Every task lists all of its questions,
so "learned" is exact: every question answered correctly.

The project owner wrote: "I also want to add, maybe double the number of
skills and tasks in our skill_task bank. They should be related, and they
should build on each other. I'm not sure we HAVE to structure them as a
directed graph, but it points in that direction."

"Builds on" now has an exact meaning (section 2 of
`wiki/Formal definitions.md`): task B builds on task A when answering a
question of B requires working out the answer to a question of A on the
way. The four bracket tasks are the example: to work out (2 - 1) x 2 the
network must first work out 2 - 1.

Why this matters: every result on sharing so far says the same thing.
One network pays where a new task builds on old ones, and does not where
tasks merely share inputs (findings L6, O1). Between games, transfer
happened when the rule for winning was shared and not when it changed
(finding O3). At present only four tasks in the whole bank are known to
build on each other, so nearly all our evidence about sharing rests on
them. The owner's earlier wishes also apply: tasks in every sense
(symbols, seeing, hearing), ladders that start trivially simple and
become complex, and ladders that join.

## The task

> **Produce a bank of skills and tasks about twice the size of the present
> one, in which most tasks build on other tasks, with a record of which
> builds on which, and with every task ready to run.**

## What to do, in order

1. **Take stock.** List every skill and task the project has used, from
   the pages and code above, with: its inputs, its answer, how many
   questions it has, and the smallest network known to learn it. Record
   which present tasks build on which. This is the first table of the
   new page.
2. **Design the additions.** Aim for about as many new tasks as there are
   now. Favour chains and trees in which each task builds on earlier
   ones, in several directions so that the map is not one line. Ideas,
   to use or replace: longer arithmetic (add three numbers by adding two
   and then one more; multiply by repeated adding; subtract as the
   reverse of add); comparison built on subtraction; largest of three
   built on largest of two; sorting three numbers built on comparing;
   counting built on "is this one on"; logic with more inputs built on
   two-input logic (a three-input majority from "and" and "or"); bracket
   expressions with more terms and with all bracketings; simple rules of
   a small world (where is the ball next, built on adding a speed to a
   position, as in finding N5); the same quantities arriving through
   another sense (count lines, count beeps) feeding the number tasks.
   For each new task write: what it asks, in one plain sentence with one
   worked question; its inputs and its answer and how they are coded
   (numbers in a code that carries order, as findings L3 and N5 found
   necessary); how many questions; and exactly which tasks it builds on
   and how, in the form of the definition.
3. **Write the generator.** One Python module in your folder that
   returns, for any task name, its complete list of questions and
   answers in a form the existing learners can use, and the list of
   tasks it builds on. Check every task by a short script: the questions
   are complete, the answers are right (compute them a second,
   independent way), and no two tasks are the same task under two names.
4. **Measure each task once.** On core 8, for each new task, the
   smallest network of ordinary neurons that learns it on at least 4 of 5
   runs (try a few sizes; give up at a stated limit and say so), and the
   training steps it took. This is a rough guide to difficulty, not an
   experiment.
5. **Draw the map.** A diagram of the whole bank, old and new, with an
   arrow from each task to the tasks that build on it, as a Mermaid
   diagram in the wiki page (and as a picture file if you can make one).
   Group the tasks by skill. Mark the tasks that are joins between
   senses.
6. **Suggest orders.** Three ways through the bank for a learner: easiest
   first; one that follows the arrows; and one that mixes skills. Say
   which experiments each would suit.

## What to hand back

- `wiki/The task bank.md`, with the date in its title as `YYYYMMDD`,
  written for a reader who has never seen the project: what a skill, a
  task and a question are; the table of all tasks; the map; how to run
  the generator.
- The generator and its check script, in `growing_networks/work/taskbank/`.
- `swarm/agents/taskbank/handoff.md`: what you added, what you left out
  and why, and anything the owner should decide.
- Ideas in the idea log. A post on the board when you finish.

Your final message must say in plain sentences how many skills and tasks
the bank had, how many it has now, how many of them build on another
task, and where the page and the code are.
