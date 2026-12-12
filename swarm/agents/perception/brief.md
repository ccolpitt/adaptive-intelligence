# Brief, round four: `perception`

**Read first** (all in the main folder
`/local/home/cmcol/projects/adaptive-intelligence`): `swarm/README.md`,
`swarm/ROUND3.md`, `swarm/ROUND4.md`, then
`wiki/Channels and shared outputs.md` and `wiki/Connect Four.md`.
**Your name on the board:** `perception`.
**Your working copy:** `.worktrees/perception`, branch `swarm/perception`
(it starts from the merged Connect Four branch). Work and commit only
there. Post to the board in the main folder.
**Your processor core:** logical core 8 only.
**Experiment ids you may use:** `exp-070` to `exp-079`.
**Time:** 150 minutes.

## Background

So far every task has been handed to the network as clean symbols. The
Connect Four policy receives the board as two grids of ones and zeros: "my
pieces" and "their pieces". A person playing Connect Four receives light on
the retina and has to work out where the pieces are before thinking about
the game.

The person wants the same model to be able to take in **different
representations of the same situation**, and wants this to start as simply
as possible:

> Give the system that knows how to play Connect Four a different
> representation of the board, then train it to choose a move.

This is the first step of a separate curriculum, one per kind of input.
For pictures the person suggests starting with edges, contrast and
movement, then shapes, then a board, then digits.

## What to do, in order

1. **Draw the board.** Write a small renderer that turns a Connect Four
   position into a grey-scale or two-colour picture: each cell a few pixels
   across, discs drawn in it. Give it settings for the size of a cell, a
   shift of the whole board by a few pixels, brightness and contrast, and
   pixel noise. No outside data and no new packages.
2. **A front end that reads the picture.** Train a small network that takes
   the picture and outputs the symbolic board (for each of the 42 cells:
   empty, mine, theirs). Score it exactly: share of cells right, and share
   of whole boards right, on positions it was not trained on. Report how
   many pictures it needed, and its size.
3. **Put it in front of the policy that already plays.** The champion
   (`connect4-L5-pol-00190`) must not be changed. Feed it the board as read
   by your front end and score the pair on the standard yardstick with no
   search. The invariant: with a perfect front end the score is exactly the
   champion's own (0.705 on the standard openings). Report the score
   against the front end's accuracy, and against noise and shift.
4. **Generalising across views.** Train the front end on some cell sizes,
   shifts and noise levels, and test on others. Where does it break?
5. **The alternative: learn to play straight from the picture.** Attach a
   picture-reading body to the champion's two outputs and train only the
   new part to match the champion's own moves and judgements on the same
   positions. Compare with step 3: which needs fewer pictures, and which
   plays better?
6. **The first rungs of the seeing curriculum**, if time remains, each as an
   exact task on tiny pictures: is there a light-dark edge in this patch;
   is there a disc in this cell. Then ask whether a front end first taught
   these learns to read the board from fewer pictures. That is the
   project's central question, asked for seeing.

## Limits

Do not change the champion, any evaluation definition, the reference
players or the promotion gate. Never commit weights. Do not push. Do not
touch the run `head`, which is training on cores 5 to 7.

## What you hand back

`swarm/agents/perception/handoff.md`, written so the person can read it.
Lead with: how well the policy plays from a picture, how many pictures the
front end needed, and where it breaks. Then a proposal, in a few lines, for
how a picture channel should be declared in the formal system
(`wiki/Formal definitions.md`, section 2).
