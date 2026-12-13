# Brief, round nine: `writeup`

**Read first:** `wiki/Home.md`, `wiki/Glossary.md`, all of
`wiki/Findings.md` (it is long; read every section, A to M),
`wiki/From skills to language.md`, `wiki/Formal definitions.md`,
`wiki/Connect Four.md`, `docs/vision.md` as it stands, and the top of
`swarm/STATUS.md`.
**Your name on the board:** `writeup`. **Your folder:**
`swarm/agents/writeup/`, and the two files named below in `docs/`. You run
no experiments and need no processor core. **Time:** 120 minutes.

## Background

The project owner wants "a running list of positive and negative findings"
in order to "write up a document on this and share it", and wants the
vision document brought up to date with the direction of the last two
days. The owner's standing rules for documents are strict, and the
coordinator has been corrected on them more than once:

- Big ideas and strategy first, then tactics.
- Plain language. Full sentences. No shorthand, no codenames, no invented
  labels, no numbered component names, no acronyms that are not defined.
- No filler and nothing that sounds machine-written: no "it's not X, it's
  Y", no groups of three for rhythm, no staged reveals, no praise of the
  work, no "robust", "leverage", "landscape", "delve", "pivotal".
- Define every term on first use. Say what every number counts.
- Use the owner's words: a **skill** is a family of related tasks; a
  **task** is one member; a **question** is one set of inputs with its
  answer. A task is **learned** when every question is right. **Mastery**
  belongs to a skill and is measured on tasks held back from training.
  Say "activation function". A **node** is a hidden neuron. **Work** is
  compute (multiplications and additions actually done) and memory
  (numbers stored), weighted 60 to 40; a part that does not fire costs
  nothing.
- Negative results are reported as plainly as positive ones.

## What to write

Two drafts. Both are drafts for the owner to edit; neither replaces an
existing file.

1. **`docs/findings-report-draft.md`**: a report of what has been found, for
   a reader outside the project who knows what a neural network is and
   nothing about this work. Aim for a document that can be read in
   twenty minutes.
   - Start with the aim in the owner's words: intelligence that does not
     need a large language model, learns each new skill faster, and is
     efficient.
   - Then the five or six results that matter most, each with its number,
     what the number counts, how it was checked, and what limits it. The
     one-network milestone and its correction (findings K1, L4, M4 and
     L6) must be stated with the care those findings use.
   - Then the method: tiny networks, exact tasks, experiments registered
     before they run with a prediction, a coordinator that repeats one
     headline of every result on runs the experimenter did not use, and
     what that repeating caught.
   - Then what did not work, as a table: the idea, what was expected, what
     happened, the finding's letter and number.
   - Then the open problems, in order of importance.
   - Give the finding number for every claim so a reader can look it up.
     Do not state any number you cannot find in `wiki/Findings.md`.
2. **`docs/vision-draft-rev4.md`**: the next revision of the vision. Keep
   what `docs/vision.md` says that is still true, in its own order where
   possible. Bring in the direction the owner set on 12 and 13 December,
   which `wiki/From skills to language.md`, `wiki/Channels and shared
   outputs.md` and `swarm/ROUND6.md` to `swarm/ROUND9.md` record: shared
   inputs and outputs by channel; a ladder of tasks for each sense, joined
   through shared codes; work as compute and memory; sparse firing and
   regions; the one-network milestone; curiosity as a rule that chooses
   the next task; a world model as prediction; language as one skill
   among many, reached through next-symbol prediction; attention to
   arise from parts. Where the evidence so far goes against a hope in the
   vision (node vectors; easier tasks first; open weights for unrelated
   tasks), say so in one sentence and give the finding. Mark clearly, at
   the top, which parts are the owner's stated aims and which are the
   coordinator's reading of the evidence.

## How to work

- Write `docs/findings-report-draft.md` first and finish it before
  starting the second.
- After writing each, read it through once as the owner would, against
  the rules above, and fix what breaks them. Then check every number
  against `wiki/Findings.md`.
- Do not edit the wiki, `docs/vision.md`, or any other file.

## What to hand back

- The two drafts.
- `swarm/agents/writeup/handoff.md`: a short note listing, for each
  draft, anything you were unsure of, any place where two findings seemed
  to disagree, and any term you could not define from the Glossary.
- A post on the board when you finish.

Your final message must say, in a few plain sentences, what the two
drafts contain and what you were unsure of.
