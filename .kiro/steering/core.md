# Core Steering — Adaptive Intelligence Project

## Vision (one paragraph)

Build a system that closes an automated improvement loop over learning policies:
train, evaluate against fixed benchmarks, select, archive, repeat — then upgrade the
loop's components one at a time (curriculum, plasticity, architecture) to test the
central hypothesis: **a single network that masters multiple related tasks becomes
increasingly sample-efficient at learning the next one** — and its primary mechanism
hypothesis: **generalization is facilitated by learning skills and a world model in
parallel** — the policy learns the environment's dynamics (next state, then whole
trajectories, then consequences of consequences) from the same experience that
teaches it to act, so every move is a training sample even when no reward arrives.
Full framework: `docs/vision.md` §3. Current position and next task: `STATE.md`.

## Non-Negotiable Principles

1. **Every task has a fixed, external benchmark.** Relative metrics (Elo, champion
   win-rate) are never sufficient evidence of progress. If a task has no absolute
   yardstick yet, building one precedes everything else on that task.
2. **Close the loop before improving components.** No component upgrade without a
   dumb-baseline run to compare against. Boring-but-complete beats clever-but-partial.
3. **One variable at a time.** Every experiment is registered (hypothesis, config,
   changes) in the experiment log BEFORE it runs. Negative results are recorded with
   the same care as positive ones.
4. **Archive, never delete.** Policies, configs, and results are append-only. "Death"
   of a policy means it stops receiving compute, never that it is erased.
5. **Update STATE.md before ending any session.** A session that changed anything and
   didn't update STATE.md is incomplete. This is how the next session resumes.
6. **Respect the set-aside list** (`docs/vision.md` section 11). Do not build the
   simulated ecology unless its trigger has fired and the human has agreed. (Rules
   for changing a network's shape were on this list until 2026-12-12; they are now
   the subject of the growing-networks stream, `docs/vision.md` section 7.)
7. **Changes to a large network's design follow tenet 5** (`docs/vision.md`
   section 9): diagnosed from a measured failure; keeps working at scale; says what
   new information it lets flow where; makes a checkable prediction; one change at
   a time. Blind search is allowed only where a trial is nearly free, which today
   means the tiny networks of the growing-networks stream.
8. **As simple as possible without giving up performance.** Add a part only when
   a measurement shows it wins. Exploit what improves with scale; do not scale
   what does not.
9. **Plain names.** No code names for parts, phases or documents. Every working
   part has a name, a version and a description in `docs/components.md`.

## Two streams, one swarm (2026-12-12)

The project runs two streams of research at once: "learn faster each time"
(Connect Four and beyond) and "growing networks" (tiny networks, exact tasks,
rules for growing without forgetting). A swarm of agents does the work. How it
works: `swarm/README.md`. What is happening now: `python swarm/status.py`.

## Relationship to connect4-rl

The sibling repo `~/Development/github/connect4-rl` is **read-only reference
material**: read its loop, league, and experiment-registry code when porting ideas,
but NEVER modify, commit to, or create files in it. All new work lands in this
repository only.

## How to Resume a Session

1. Read `STATE.md` — current phase, last results, next task.
2. Run the test suite — passing tests define what works; failures define what's broken.
3. Check `docs/roadmap.md` for the current phase's definition of done.
4. Continue from STATE.md's "next task." When done, update STATE.md.

## Document Map

| Doc | Purpose | Update frequency |
|---|---|---|
| `.kiro/steering/core.md` (this file) | Vision + principles | Rarely — stable for months |
| `STATE.md` | Current position, next task | Every session |
| `docs/roadmap.md` | Phases, definitions of done | At phase boundaries |
| `docs/vision.md` | Full framework, critiques, references | Rarely |
| `docs/design/decisions/` | ADRs — decisions with rationale and revisit triggers | When decisions are made |
| `docs/working-with-the-human.md` | **How to reason and how to report** — read before writing any findings up | Rarely |
| `docs/using-the-harness.md` | Every command, for a person who wants to run something | When commands change |
| `docs/learning-rules.md` | Standing rules adopted from evidence | When a rule is adopted or revised |
| `docs/defect-retros.md` | Every defect that reached a run, with cost and root cause | After each defect |

## Reporting

Before writing up any finding, read `docs/working-with-the-human.md`. Two
requirements from it are load-bearing and recur as failures otherwise:
**anchor every claim in the invariant that makes it true or false**, and
**lead with what it means for the decision at hand**, not with the mechanism.
Explain every piece of jargon on first use, and say plainly what you verified
and what you assumed.
