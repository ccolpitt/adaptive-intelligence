# 20261216 Brief, round twelve: `terms` (a writing job; no experiments)

**Read first:** `swarm/ROUND12.md`, then `wiki/Glossary.md`,
`wiki/Formal definitions.md`, the opening of `wiki/Findings.md` down to
its index, `docs/related-work-draft.md` (for the names the field uses),
and `swarm/agents/clarity/note.md`.
**Your name on the board:** `terms`. **Your folder for notes:**
`swarm/agents/terms/`. **No processor core; run no experiments.**
**Time:** 90 minutes.

## Background

The project owner said on 15 December 2026: "Please avoid semantic
ambiguity. To the extent possible, I want a formalized system of rules,
primitive actions, and in documentation, spell everything out so that a
human can understand. I don't have anything against using precise
language, and we should standardize terms and language across documents.
In fact, it has to match across documents. If we are bifurcating into
diverging sets of terms, please fix."

The documents were written by many agents over five days. The same thing
is sometimes called by two names, and one name is sometimes used for two
things. Likely cases: "held back", "held out" and "unseen"; "seed",
"random start" and "run"; "work" and "compute"; "lessons" and "practice";
"slipped" and "forgotten"; "gate" and "switch"; "node" and "neuron";
"share right" and "accuracy"; "separate networks" and "fresh networks";
"ladder"; "learned" and "mastered".

## What to do, in order

1. **One table of terms**, at the top of `wiki/Glossary.md`, headed "One
   name for each thing". Columns: the term; what it means, in one full
   sentence; its symbol in `wiki/Formal definitions.md`, if it has one;
   the name the field uses, if there is one; names that must not be used
   for it. How to choose the term: keep the one `wiki/Findings.md` uses
   most, unless it is ambiguous. Give the field's name once, in brackets,
   where a document first uses the term. Add the terms defined on 15
   December: exposure, exposures to learn, held-back accuracy,
   durability, relearning saving, forward help, head start, breadth,
   world-model score, task frequency, expected cost to answer.
2. **Find every divergence.** Go through `wiki/*.md` (not `wiki/archive/`
   and not `wiki/Experiments.md`, which a program writes), `README.md`,
   `swarm/README.md`, `docs/20261214-recap.md`, `demos/README.md`,
   `docs/related-work-draft.md` and `docs/vision-draft-rev4.md`. Write
   `swarm/agents/terms/divergences.md`: one row for each case, with the
   document, the words used, the term from your table, and whether you
   fixed it.
3. **Fix them, starting with `wiki/Findings.md`, and finish that file
   within your first 30 minutes**, because the coordinator will add new
   findings to it later in the round. Change only the term. Read each
   place in its sentence before you change it; a blind replace across a
   file is not allowed. Then fix the other documents.
4. **Check `wiki/Formal definitions.md` against the Glossary**: every
   term in one must mean the same in the other. Fix the Glossary to match
   the formal page, not the reverse; list any formal definition you think
   is wrong in your note.
5. **Check nothing broke.** In `wiki/Findings.md` every link of the form
   `](#x1)` must still have its anchor `<a id="x1"></a>`, and the number
   of headings that start `### Finding ` must still be 92.

## What you must not change

- Any number, result, date or finding number.
- Words quoted from the project owner.
- Names of files, folders, experiments, agents and code.
- `docs/findings-report-draft.md` (the agent `report` has it),
  `wiki/While you were away.md`, `swarm/STATUS.md`, any `brief.md` or
  `handoff.md`, and any file under `swarm/agents/` except your own.
- Do not commit or push.

## What to hand back

- `swarm/agents/terms/note.md`, dated in its title: what you changed in
  each document; the terms you were unsure of, with both candidates; any
  term the owner should decide.
- `swarm/agents/terms/divergences.md`.
- A post on the board when you finish.

Your final message must open with how many divergences you found, how
many you fixed, and which documents you did not reach.
