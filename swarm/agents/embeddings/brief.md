# 20261216 Brief, round thirteen: `embeddings`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then findings K2, C9, J2, L1, M1, J6, Q4 and Q7 in `wiki/Findings.md`, `wiki/Node vectors and steering.md`, `wiki/From skills to language.md` and `wiki/The task bank.md`.
**Your name on the board:** `embeddings`. **Your folders:** `growing_networks/work/embeddings/` and `swarm/agents/embeddings/`.
You may import code from `growing_networks/work/oneprogram/`, `outputs/` and `taskbank/`; do not change or write files there.
**Your processor core:** logical core 3 only. **Seeds:** 13300 to 13399. **Time:** 150 minutes.

## Background

The project owner's conviction 3: "Emergent embedding spaces are a form
of world model, and we need to encourage these spaces to emerge
organically." An **embedding** is a list of numbers that stands for a
thing, such that things with similar meanings get similar lists. The
owner: embeddings "were one key that unlocked LLMs"; build the vector
"up slowly", perhaps "a spot for answering single number answers,
another for series of numbers... the encoding of answers can shift over
time. Or we might have embeddings for each output channel." Ideas may
come from the literature on language models and from neuroscience (the
connections between columns of the cortex; *A Thousand Brains*).

What is known. When numbers were shown as symbols, the digit vectors came
out in order of value (finding K2). A vector stored at every neuron did
not help growth in three attempts (findings C9, J2, K4); that was a
different thing. A written instruction built from shared pieces let a
network answer tasks it was not trained on (finding J6). The world-model
score of one hand-picked number did not predict help to later tasks
(finding Q7).

## The question

> **Can an embedding space for the symbols, the words of instructions
> and the answers emerge in one network as it learns many tasks of the
> task bank, and does its structure predict which tasks inform which?**

## What to do, in order

1. **Design.** One network with learned vectors for every input symbol
   (digits, words of the instruction, picture cells or beeps) and for
   every output channel's values. Let the length of the vectors start
   small and grow when learning stalls (a rule, written down). Use the
   one program of `oneprogram` as the base where you can.
2. **Teach many tasks of the task bank** in a simple-first order (never
   complex first), 10 random starts.
3. **Measure the space as it grows.** Do similar things get similar
   vectors (numbers in order; "and" near "or"; the word "sum" near the
   operation of adding)? Use measures you define and test on known cases.
4. **Does the space predict "informs"?** For pairs of tasks, compare how
   close their instruction vectors are with measured forward help, beside
   an unrelated-task control.
5. **Does a better space help?** Compare rules that change how the space
   forms (sharing vectors between input and output, a cost that pulls
   related things together, letting the length grow) on exposures to
   learn new tasks and on held-back accuracy.
6. **Half a page** on what the language-model and neuroscience literature
   suggest to try next, with references you opened.

## What to hand back

- `swarm/agents/embeddings/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
