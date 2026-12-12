# Brief, round five: `perception`

**Read first** (all in the main folder
`/local/home/cmcol/projects/adaptive-intelligence`): `swarm/README.md`,
`swarm/ROUND3.md`, `swarm/ROUND4.md`, `swarm/ROUND5.md`, then
`swarm/agents/perception/handoff.md` (round four) and
`wiki/Channels and shared outputs.md`.
**Your name on the board:** `perception`.
**Your working copy:** `.worktrees/perception`, branch `swarm/perception`.
An earlier agent with your name worked here; build on it. Work and commit
only there. Keep result files inside your working copy or in
`swarm/agents/perception/out/` in the main folder, not in a temporary folder.
**Your processor core:** logical core 8 only.
**Experiment ids you may use:** `exp-075` to `exp-079`.
**Time:** 150 minutes.

## Background

Round four drew Connect Four positions as small pictures and trained a
small reader to turn a picture into the symbolic board. The unchanged
Connect Four champion then played from what the reader saw. It scored
0.705, exactly its score from symbols, once the reader had been trained on
about 300 pictures.

Three things were left open.

1. **The reader breaks when the board is shifted by half a cell**, and when
   brightness, contrast or noise change much. It assumes the board sits
   where the picture format puts it.
2. **Teaching edges and discs first did not help**, but that was a weak
   test: the two small tasks were only learned to 93% and 96%.
3. **Only one kind of picture was tried.**

The person's direction for seeing: start with edges, contrast and movement,
then shapes, then a board, then written digits tied to numbers ("the
picture of a 1 means the number 1"), each on the same network, so that the
network slowly builds a model of what it sees. The project's central
question, asked for seeing, is whether each of those makes the next cheaper.

## The question

> **Can a reader be made that finds the board wherever it is, and does a
> seeing curriculum make later seeing tasks cheaper to learn?**

## What to do, in order

1. **Find the board, then read it.** Give the reader a first step that
   works out where the board is (its offset and the size of a cell) before
   reading the cells. Train on boards at any offset inside a larger picture
   and at several cell sizes, and with brightness and contrast varied. Test
   on offsets, sizes and lighting it was not trained on. Report where it
   now breaks, in the same table form as round four, and the pictures it
   needed.
2. **The seeing curriculum, done properly.** Small exact tasks on small
   patches, each taught until at least 99% right on patches it has not
   seen: is there a light-dark edge; which way does it run; is there a
   disc; is the disc light or dark. Then the board. Compare the pictures
   needed to read the board with and without the earlier tasks, on the same
   reader, at least six runs. Keep the earlier tasks' weights open and use
   mixed lessons (train the new task together with the old ones doing
   worst), and report whether the earlier tasks are still right at the end.
3. **Movement.** Two frames of the same board, one move apart. The task:
   which column was just played. This is the first task that needs two
   moments in time. Say how you showed the two frames to the network and
   what else you tried.
4. **Digits.** Draw the digits 0 to 9 yourself as small pictures, in a few
   styles, sizes and offsets (no outside data). Train the same reader body
   to name the digit. Then join it to a number task from the symbolic side:
   "are these two pictured digits equal?" and "is the first less than the
   second?" Does a network that reads digits and already knows "less than"
   on symbols need fewer examples than one learning it from pictures alone?
5. **Declare the picture channel.** Round four proposed how a picture
   channel should be written in the formal system. Post it on the board as
   a `proposal` for `wiki/Formal definitions.md`, in a form the agent `core`
   can adopt this round: name, type, shape, code, and what a reader skill
   is.

## Limits

Do not change the champion, any evaluation definition, the reference
players or the promotion gate. No outside data and no new packages. Never
commit weights. Do not push. Do not touch the run `head` on cores 5 to 7.

## What you hand back

`swarm/agents/perception/handoff-round5.md`. Lead with a plain answer to the
question in the box, the table of where the new reader breaks, and the
command the coordinator should re-run.
