# 20261216 Note from `terms`, round twelve

*What was done to make the terms match across documents, what was left, and what the project owner or the coordinator should decide. The list of divergences, one row each, is in `swarm/agents/terms/divergences.md`. The scripts that made the edits are `fix_findings.py` and `fix_others.py` in this folder; they hold the exact old and new text of every edit.*

## Result in one paragraph

556 places with a divergence were counted and 547 were fixed. About 400 more places use plain words ("cost", "score", "practice") in more than one sense and need a judgement in each place; they are listed in `divergences.md` and were not changed. No number, date, finding number, owner quotation, file name, experiment name, agent name or code name was changed. In `wiki/Findings.md` the 92 headings that start `### Finding ` are still there and every link `](#x1)` still has its anchor. I made all changes to `wiki/Findings.md` at the start (about two minutes of the first half hour) and did not touch it afterwards.

## What I changed, document by document

- **`wiki/Glossary.md`**: added the table "One name for each thing" at the top (43 rows: the terms of the brief and the eleven terms defined on 15 December, each with its symbol, the field's name and the names not to use). Changed the entry "Example" (now an older word for an exposure), the entry "Held back" (adds held-back accuracy and "unseen" as an older word), the entry "Node vector" (now "Neuron vector, older reports: node vector"), and one use of "unseen" in the entry "Weight decay".
- **`wiki/Findings.md`** (93 lines): "unseen" and "share right" for held-back questions became "held-back" or "held-back accuracy" (two table headers and the definition in finding O2 were rewritten); "the ratio" became "learning compute ratio" (11 places); "switches" as a noun became "gates"; "mixed lessons" became "lessons"; "fresh networks" became "separate networks"; "squashed" became a sentence about the activation function; "seeds" for runs became "random starts"; a bare "ladder" became "task ladder", or "solver ladder" for Connect Four scores. Lists of seed numbers in the *Records* blocks and experiment names were left alone.
- **`wiki/Formal definitions.md`**: "node" became "neuron" in 44 places and "node vector" became "neuron vector" (the page name `Node vectors and steering` is kept); "closing a switch" became "closing a gate"; "fresh seeds" became "other random starts".
- **`wiki/The formal language.md`**: "node" became "neuron" (22 places); "strength" became "weight"; "pull" became "gradient"; "error" became "loss"; "score" became "accuracy"; "mastered" and "masters" became "learned" and "learns" in prose (the code names `error`, `score`, `mastered` and `dependence` in the table of observations and in the program text are kept, and the table now names what they are); "memory" became "rule state" or "state carried between steps". The page still describes the interpreter as it was written in round two; I did not rewrite its examples.
- **`wiki/The task bank.md`**: "node" became "neuron" (255 places). **This page is written by `growing_networks/work/taskbank/build_page.py`, which still writes "node" (lines 94 to 111). The next run of that program will undo my edit.** The coordinator should change the strings in that program; I did not, because it is code outside my folder.
- **`wiki/From skills to language.md`**: the "ladders for the senses" are now "task lists for the senses", so the word "ladder" has two meanings only (task ladder, solver ladder). **`wiki/Representations.md`**, **`wiki/Node vectors and steering.md`**, **`wiki/The ladder climb.md`**: one or two places each ("share right", "ladder", "fresh network").
- **`docs/vision-draft-rev4.md`**: "node" became "neuron" (66 places); "strengths" became "weights" where it means a network's connections (the sentence about the brain keeps "strengths"); "unseen" became "held-back"; "ladder" became "task ladder" or "solver ladder", and the two "ladders" of Streams A and B became ordered lists; "mixed lessons", "one-network ratio" and "the ratio" became "lessons" and "learning compute ratio"; "memory" for state carried between steps was reworded; the claim of Stream A now says "learns" and "exposures", not "masters" and "examples" (the claim is the same).
- **`docs/20261214-recap.md`, `docs/related-work-draft.md`, `demos/README.md`, `swarm/README.md`**: a few places each ("unseen", "switch", "seeds", "node", "masters").
- **`wiki/Home.md`, `README.md`, `wiki/Channels and shared outputs.md`, `wiki/How a network is taught here.md`, `wiki/Tasks and skills.md`, `wiki/Theory notes.md`, `wiki/Connect Four.md`**: read and scanned; no change needed beyond what the table of terms already settles (they already follow the round eleven rewrite by `clarity`). The `Connect Four` page uses "score" 31 times in one defined sense.

## Documents I did not reach in full

Every document in the brief's list was scanned for the terms in the brief and for the ones I found. I did not read `wiki/Connect Four.md`, `wiki/Theory notes.md` and `docs/related-work-draft.md` line by line, so a divergence of a kind I did not search for may remain there. I did not look at `docs/*.md` other than the three named in the brief.

## Terms I was unsure of (both candidates)

1. **Neuron vector or node vector.** `wiki/Findings.md` and the Glossary used "neuron vector" in the prose and "node vector" in the page name, code and `docs/formal-language.md`. I chose "neuron vector" because the rule is "neuron" everywhere except file, page and code names. The owner may prefer to rename the page.
2. **Slipped or forgotten.** I kept both and gave them two meanings: "slipped" is one task's yes-or-no state (learned, then not), "forgetting" is the general process and the field's name. Durability is defined from forgetting.
3. **Exposure or example.** An exposure is one showing of one question. "Example" is kept only for a worked illustration in the text.
4. **Cost.** The word is used about 150 times in `wiki/Findings.md` for compute, for memory, for work, and for plain cost. I did not replace it; the table says to write compute, memory or work when a measured quantity is meant.
5. **Score.** It names a Connect Four result against the solver ladder, a ranking quality in `From skills to language`, and a search score. Each use is clear in its sentence. A rename needs the owner.
6. **Lessons or practice.** "Lessons" is practice on old tasks while a new task is taught; "schedule" is the rule that chooses the next task; "practice" stays as a plain word.

## Formal definitions I think are wrong or unclear (not changed)

The page `wiki/Formal definitions.md` uses one letter for two things in five places. This makes a formula ambiguous when the two sections are read together.

| Letter | First meaning | Second meaning |
|---|---|---|
| $M$ | memory, the stored numbers (section 4) | world-model score (section 2a) |
| $D$ | ablation effect $D(v, T)$ (section 3) | durability $D(T \mid \mathcal{L})$ (section 2a) |
| $E$ | the set of connections in $G = (V, E)$ (section 1) | exposures to learn $E(T)$ (section 2a) |
| $p$ | plasticity $p_{uv}$ (section 1) | task frequency $p_T$ (section 2) |
| $G$ | the network as a graph (section 1), and the starting network $G_0$ (section 6) | held-back accuracy $G(T)$ (section 2a) |

Proposal: world-model score $W$, durability $\Delta$ or $U$, exposures $N_{\text{exp}}$, task frequency $f_T$, held-back accuracy $\mathrm{acc}^{\text{held}}_T$. The Glossary table repeats the letters as they stand in the formal page.

One more: "work" has a formula in section 4 and also the older meaning before 12 December; the page says so, and the table of terms repeats it.

## Things the owner could decide

- Whether "cost" and "score" should be forbidden as bare words in new documents.
- Whether to rename the page `Node vectors and steering` (its word "steering" is now only a historical name for gates).
- The five letter clashes above.

## Check, 16 December 2026

- `wiki/Findings.md`: 92 headings starting `### Finding `; every `](#x)` link has its `<a id="x"></a>`; the numbers in the 93 changed lines are the same before and after (compared with a script).
- The numbers in the other changed documents are the same before and after, except one full stop after "rung 1" that became a bracket.
- Nothing was committed or pushed; nothing is running.
