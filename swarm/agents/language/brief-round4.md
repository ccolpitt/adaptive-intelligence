# Brief, round four: `language`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
then `wiki/Formal definitions.md` (it is the specification you implement),
`docs/formal-language.md`, and `swarm/agents/language/handoff-round3.md`.
**Your name on the board:** `language`. **Your folders:**
`growing_networks/work/language/` and `swarm/agents/language/`. You own
`docs/formal-language.md`. **Your processor core:** logical core 12 only;
keep jobs short. **Time:** 150 minutes.

## Background

The person read the formal language and asked for it to be made properly
formal and self-consistent, using the standard names and mathematics of
machine learning wherever an idea already has one. The coordinator wrote
the definitions in `wiki/Formal definitions.md`. Your job is to make the
language, its interpreter and its document match that page, and to tell
the coordinator on the board wherever the page is wrong or cannot be
implemented.

The person's specific requests:
- "What a rule may look at" should be mathematics: loss as a function of the
  questions of a task, accuracy, gradient. Reuse existing terms.
- Gradient descent decomposing into a rule is exactly right. **Make sure
  Adam and the other common optimisers can be written too.** If something
  they need is not tracked, add it.
- "Memory" was the wrong word for numbers a rule keeps between steps. It is
  now **rule state**.
- There must be a clean way to say **where** in the network something is,
  and to name **regions**, using graph terms.
- **Work** means compute actually performed plus memory used, not the size
  of the network.
- The activation function should be something a rule can set per node.
- Any node may connect to any node. Loops are allowed through a connection
  with a delay.
- Primitives, rules and strategies must be one consistent system.

## What to do, in order

1. **Rename and restate.** Bring `docs/formal-language.md` to version 0.5:
   the names and symbols of `wiki/Formal definitions.md` throughout; "rule
   state" for "memory"; "activation function"; loss, accuracy, gradient,
   ablation effect, attribution. Keep old spellings working in the
   interpreter so existing strategy files still run, and say so.
2. **Optimisers as data, checked against PyTorch.** Write gradient descent,
   momentum, RMSProp, Adam, AdamW and sign descent as strategies. For each,
   run the same small network, same starting weights and same data through
   your interpreter and through `torch.optim` (PyTorch is installed), and
   show the weights agree to within rounding after 100 steps. This is the
   proof that the language can say them. Register it.
3. **Work as compute and memory.** Count multiplications and additions
   actually performed, forward and backward, for training and testing, with
   a node whose activation is exactly zero (or switched off) costing
   nothing downstream. Count stored numbers including rule state. Report
   both and the combined figure. Keep the old count available under its old
   name.
4. **Addresses and regions.** Implement the simple forms from section 8 of
   the definitions: depth, the input cone and output cone of a node, the
   neighbourhood within k connections, sets given by a condition, channels,
   and unions and intersections. Show three rules that use them, for
   example "freeze the input cone of the output of task T" and "add a node
   that reads the five nodes with the largest attribution for task T".
5. **Per-node activation function and connections with a delay.** Add
   operation 11 (set a node's activation function) and the delay on a
   connection. The core network (`growing_networks/core/network.py`) allows
   neither yet; implement them in your own folder as an extension and post
   a `proposal` describing exactly what should change in the core. Define
   the first task that needs memory ("is this input the same as the last
   one?") and show a network with one delayed connection that does it.
6. **Check consistency.** One page at the end of the document: every
   operation, every observation, every construct of a rule, and for each,
   which strategy file exercises it and which test checks it. Anything not
   exercised is listed as such.

## What you hand back

`swarm/agents/language/handoff-round4.md`, written so the person can read
it, and the revised document. Lead with: which optimisers match PyTorch and
to how many digits; what the language can now say; and where the
definitions page had to be corrected.
