# Roadmap

## Purpose

This project builds a single policy that masters a growing family of related tasks and
learns each new task in fewer samples than the last. That is the central bet: transfer
compounds, so every task the policy already knows makes the next one cheaper to learn.
We measure the bet directly — sample-efficiency curves against fixed benchmarks
(vision.md §3). If the advantage compounds, we are on the path. If it does not, we find
out early and cheaply, and the framework's premise fails on the evidence.

## Method

We create a policy improvement loop.  The loop consists of technical components, and
the loop process itself. The technical components are a harness, a policy, a set of
testable hypotheses, results, and a state.md file that tracks progress along the current
roadmap.  We generate each hypothesis based on knowledge of literature and
the results from previous test.  Each hypothesis states a change in the policy, training, 
or harness that we think will yield a better policy.  

We start with a baseline policy then iterate
by testing the simplest hypotheses we can, learning, and iterating on our hypotheses.  We
operate a champion-challenger model.  During training, we pit a challenger policy against
the current champion.  If it is worse than the champion, we do not consider it for 
promotion to the new champion.  If we succeed on beating the champion in training, then
we test the policy under development via a baseline test.  The baseline is an absolute measuring stick that evaluates a policy's capability.  If we can show we improve the
baseline AND beat the current champion, then we promote, and continue with the policy 
improvement loop.  One meta part of the loop: we should evaluate whether the loop itself 
is working.  If we detect no improvement, or policies that are promoted, but are inferior
to previous iterations of the policy, we need to fix the loop.  Improving the loop is fair game for hypotheses.

We will maintain a roadmap of hypotheses.  The short term goal is to maximize learning on the current task.  The long term goal is to demonstrate we can reduce samples necessary 
to learn each incremental skill, based on previous task mastery.  Learning tasks that are related should compound.

We close the improvement loop with the simplest components that work, then upgrade one
component at a time and measure each upgrade against that simple baseline. This order is
not caution for its own sake. In the connect4-rl task, every clever component change
(Double DQN, lower learning rate, wider layers) lost to the plain baseline; only the
loop-level variable — more training — moved the benchmark. So we close the loop first and
earn each complication with a measured win.  We also keep an open mind; if a method that worked in literature does not work, we will try other hypotheses, but remain open to returning to a former hypothesis, if the policy, harness, or task are different.  We do not limit ourselves to hypotheses to improve the policy's effectiveness at a task; hypotheses that improve the ability to learn, or simplify architecture, are also welcome.

## Phase 0 — Loop Harness

Port and generalize the connect4-rl improvement loop into domain-agnostic interfaces.
The loop is (1) load hypothesis, (2) change harness, policy, or other parameters based on hypothesis (3) define expected outcome based on hypothesis, (4) verify that our training and evaluation data tracking can measure or disprove the hypothesis.  (5) train the policy, or otherwise carry out the test to confirm or invalidate the hypothesis (6) If we are evaluating a superior policy, then evaluate the policy vs. a champion.  (7) If we are evaluating a policy, **select** the policy and promote it to the new champion if it evaluates better than the previous champion.  (8) Archive the policy and results.  (9) Based on the result of the experiment, update the set of existing hypotheses.  This is where creativity and intuition come in.  Based on the test just done, reason about what new hypotheses we should make, and update the prioritization of hypotheses.

**Selection rule (the "select" step), double-gated:** a challenger is promoted only
if it (a) beats the incumbent champion (relative gate) AND (b) does not regress on
the fixed benchmark (absolute gate). The relative gate alone is the connect4-rl v32
failure mode — 32 promotions with unknown improvement in absolute strength. Win or lose, every
challenger is archived; losers stop receiving compute, never get erased.

### Core interfaces
- [ ] `Task` interface: versioned bundle of environment ID + reward-function ID +
      benchmark ID. A task is a contract: Given an environment that defines an observation space, an action space and an environment step function, reward function, and a fixed external benchmark, the goal is to maximize the reward. Changing any part defines a new task version.  Same environment + different reward = different task.
- [ ] Task registry: To build a policy where we can add incremental tasks, we need a taxonomy of tasks.  Tasks are append-only, so we can keep learning, and can be versioned(`connect4@v1`, …).  Tasks are defined by a reward function, and an environment interface.  Tasks can also have an optional evaluation function.
- [ ] Eval results are meaningless unless pinned to a (policy, task@v, benchmark@v)
      triple; the registry is what makes every archived score interpretable forever.
- [ ] `Policy` artifact: serialized model + embedded metadata — extend the
      TorchScript `_extra_files` pattern. Metadata references registries by ID,
      never copies definitions (see Archive metadata below).
- [ ] `Archive`: append-only policy store (the fossil record). League + archive
      IS the end-of-life mechanism — no ecology.
- [ ] `Evaluator`: runs policy vs opponent(s)/benchmark, records every result
      stamped with (policy ID, task@v, benchmark@v).  This can be optional in the future, if we are unable to make an "oracle" policy that we know is good.
- [ ] `Scheduler`: heuristic task/training selection (deliberately simple)

### Archive metadata (per policy)
Mostly pointers — the lesson lives on the experiment, the policy links to it:
- Lineage: parent policy ID, generation
- `experiment_id` of the experiment that produced it
- Training config + task version(s) trained on
- Eval records: list of (task@v, benchmark@v, score, date)
- Promotion history: challenger/champion/relegated transitions with dates
- Epitaph: one line — why it lived or died ("lost double gate to v12; see EXP-031")

### Experiment registry — experiments are first-class citizens
Append-only (formalize connect4-rl's `experiments.json`). Each record:
- [ ] `hypothesis`: "if X, we will see Y" — Y a measurable prediction, registered
      BEFORE the run (framework principle 3)
- [ ] `conditions`: task@v, benchmark@v, code version, config, seeds, compute
      budget — the X/Y/Z under which the verdict holds
- [ ] `changes`: the one variable changed vs the named baseline
- [ ] `results` + `verdict`: supported / refuted / inconclusive — scoped to the
      conditions, never edited after the fact
- [ ] `tldr`: one line, what we learned. Negative results recorded with the same
      care as positive ones.
- [ ] `policy_refs`: the policy version(s) the experiment started from
      (warm-start parent / baseline) and the policy version(s) it produced.
      Experiments ↔ policies are linked in BOTH directions: the archive's
      `experiment_id` points at the producing experiment; the experiment's
      `policy_refs` point at its input and output policies. Given any policy you
      can find the hypothesis that created it; given any hypothesis you can find
      the policies that tested it.
- [ ] `prior_art`: IDs of related past experiments. **Registration protocol
      requires a registry search first** — cite prior art or state none exists.
      This is the anti-regression mechanism: no re-running settled experiments
      unknowingly.
- [ ] `revisit_when` (optional): trigger for retrying under new conditions
      ("retry once curriculum exists"). Revisiting = a NEW experiment citing the
      old via `prior_art`; the old record gains `superseded_by`. Verdicts are
      immutable but condition-scoped — supersession, not mutation.
- [ ] Tags + structured fields for indexing. Start simple: append-only JSONL,
      greppable. Add a real index (embeddings/wiki) only if scale demands it.
- [ ] Diagnostic telemetry: per-run training loss curves, gradient norms,
      dormant/dead-neuron stats, per-task eval history — persisted with each
      experiment. This feeds Phase 4 (plasticity) and the diagnosis-driven
      architecture tenets (vision.md, Component 1). Diagnostics must be able to
      DISAMBIGUATE causes, not just detect symptoms.
- [ ] **Policy performance cards** (`python -m harness card --policy <id>`): win/loss
      is one number; a hypothesis needs to know WHY. A card probes an archived
      policy post-hoc and reads its experiment telemetry, bundling the connect4-rl
      dashboard diagnostics — value calibration (Q within the ±1 reward world),
      terminal calibration (Q of game-winning moves → +1), tactical accuracy
      (take-the-win / block-the-loss rates, Q of not-blocking → −1), value
      propagation (Q-decay by moves-from-end), exploration coverage (unique
      states), network health (dead / exploding / non-finite weights), loss and
      dormant-neuron trends. Every reading carries an expectation and an
      ok/warn/fail status; generic core for any task, family probes activate via
      capability detection (`winning_moves` ⇒ Connect-N tactics), bespoke probes
      register per task_id. Cards are derived artifacts under `store/cards/` —
      JSON first (for machines), rendered text second (for humans).
- [ ] **The diagnostic ladder (who reads the cards):** today the human reads cards
      to form the next hypothesis.  This is where the human and the machine should collaborate most closely.  They should read the experiment and propose new hypotheses; the end
      state is the POLICY generating, analyzing, and acting on its own cards —
      choosing what to fix and what to try next. Self-diagnosis is part of the
      intelligence, not tooling around it (same absorption pattern as the
      scheduler, Phase 3b note; converges with Phase 5's diagnosis→proposal loop
      and Phase 6's self-directed goals).
- [ ] Mastery narrative ("explain how we did it"): a `report` command that, given
      a policy ID, walks its lineage and the linked experiments to emit the story —
      each ancestor's hypothesis, verdict, and tldr in order. What worked, what
      didn't, and which changes produced which jumps. This is a pure read over the
      archive + registry; if it can't be generated, the metadata links are broken.
- [ ] Curriculum-exhaustion signal (simple version): loop status output includes
      per-task mastery flags (benchmark score ≥ threshold) so a human can see at a
      glance when the agent has topped out. Full protocol in Phase 3.
- [ ] Interaction interface ("play the policy"): every Task may expose a
      human-facing way to EXPERIENCE a policy — `python -m harness play
      --policy ID` (default: current champion). The concept is task-generic:
      for board games, play against it in the terminal (render board, accept
      human moves, policy replies greedily); for a music task it would be
      listening to the composition; for a document task, opening the produced
      artifact. Design: `Task` gains an optional `interact(q_function)` hook;
      the harness ships a generic terminal play loop for two-player
      perspective-flipped board tasks. Qualitative inspection is a diagnostic
      channel that benchmarks miss (blind spots, weird openings) — and never a
      substitute for them.
- [ ] Connect 4 ported as seed task #1; champion-challenger loop runs end-to-end
      inside the harness

### Phase 0 harness test suite

The harness must be provably not a source of training errors — these tests are the
proof, re-run before every experiment (cheap suite) and after any harness change.

- [ ] **Determinism / reproducibility:** same seed → bit-identical episode
      trajectories, identical eval scores, identical replay-buffer contents after
      N episodes. Any nondeterminism in the harness silently corrupts every
      A/B comparison.
- [ ] **Environment correctness (Connect 4):** win detection in all four
      directions including edges/corners; illegal-move rejection (full column);
      draw on full board; turn alternation; perspective-flip invariant (channel 0
      is always the mover's pieces). Golden-game tests: replay fixed move
      sequences, assert exact board states and outcomes.
- [ ] **Reward semantics:** mover-win → +1 to mover; loss reward correctly
      reaches the loser's transitions (the connect4-rl post-hoc `update_penalty`
      patch is a known trap — the port must make loss attribution explicit and
      tested); draw → DRAW_VALUE; zero-sum invariant per game.
- [ ] **Archive invariants:** append-only (writing an existing ID fails; no
      delete API exists); save→load round-trip preserves weights (identical
      outputs on fixed inputs) and metadata; lineage integrity (every parent ID
      resolves); `champion_current` is a pointer, never a mutation of an
      archived artifact.
- [ ] **Registry invariants:** append-only; verdicts immutable once written;
      schema validation on every record; `prior_art`/`policy_refs`/
      `experiment_id` cross-references all resolve; task/benchmark version pinning
      present on every eval record.
- [ ] **Selection gate:** table-driven tests with a fake evaluator — promotion
      iff (beats champion) AND (no benchmark regression); all four quadrants
      covered; stagnation-revert path covered.
- [ ] **Evaluator:** scripted fixture policies with known strength ordering
      (e.g., win-next-move-if-possible vs random) produce the expected ordering
      and scores within statistical tolerance at fixed seed; every result stamped
      (policy ID, task@v, benchmark@v).
- [ ] **Learnability canary (the "harness isn't blocking learning" test):** a
      small network trained inside the harness on a trivially learnable fixture
      (e.g., vs an opponent that always plays column 0) must reach a win-rate
      threshold within a fixed episode budget at fixed seed. If the canary dies,
      the bug is in the harness plumbing, not the science. Marked slow; run
      before every experiment batch, not every commit.
- [ ] One command runs the whole suite (`pytest`); fast subset vs slow canary
      separated by markers.

**Done when:** one command runs the full loop on Connect 4 and produces an archived,
metadata-rich policy lineage plus an experiment record — with the challenger's
promotion/rejection decided by the double gate, every score stamped with
(task@v, benchmark@v), the experiment's hypothesis registered before the run, and
the full test suite green.

## Phase 1 — Measurement Foundation

**What a benchmark is, precisely:** a versioned, immutable measurement procedure —
`score: Policy → ℝ` — defined by (1) fixed evaluation conditions (opponents/oracles/
test scenarios, start states, seeds, trial counts), (2) a fixed scoring rule, and
(3) a fixed protocol (compute limits, sides played, deterministic vs sampled
actions). A benchmark is NOT a policy: its fixed opposition may be an oracle
(minimax solver), a frozen policy, a script, or a static test suite. The defining
property: nothing inside it moves when the population moves (Elo and champion
win-rate therefore don't qualify). "Never changes" means: any change → new
benchmark version; old scores stay attributed to the old version. Immutability of
records, not immutability of the world.

- [ ] Minimax/perfect-play solver for Connect 4 (absolute yardstick; game is solved)
- [ ] `connect4-benchmark@v1` — two components. Primary: **move accuracy** — over a
      fixed, seeded set of positions, the fraction of policy moves that preserve
      the position's game-theoretic value per the solver (perfect play = 1.0; dense
      signal; works from any position). Secondary: **depth-ladder outcomes** — win
      rate vs the solver capped at depths 1/2/4/8, N games per rung.
      (Naive "play the perfect solver" is broken: Connect 4 is a solved
      first-player win, so a perfect opponent moving first beats every policy —
      constant zero, no signal.)
- [ ] Transfer-metric protocol: episodes-to-threshold, ± pretraining, fixed seeds,
      matched compute
- [ ] Retroactively score the archived connect4-rl champions (v0→v32) on the
      absolute scale — first real data point on what the old loop achieved

**Done when:** the harness assigns any archived policy an absolute strength score on
`connect4-benchmark@v1`, the transfer protocol is documented and unit-tested, and the
connect4-rl champions v0→v32 carry retroactive absolute scores in the archive.

## Phase 2 — Transfer Hypothesis Test

**How one policy spans tasks with different interfaces** (6×7 Connect 4, 3×3
tic-tac-toe, 8×8 chess, someday Atari pixels): the policy is split into three
pieces — per-task **input adapter** → shared **trunk** → per-task **output head**.
Each Task publishes an `obs_spec` and `action_spec`; adapters are thin, auto-built
from the specs; the trunk is where the transfer hypothesis lives. Adding a task =
adding two thin adapters, never rebuilding the trunk. Design consequences, staged:

- **Stage A (this phase, board games):** per-task encoder (small conv/linear) into
  a fixed-width latent; per-task action head over that task's move set. For the
  Connect-N family a padded canonical board (pad every board into a max-size grid
  + size-mask channel) is a registered experiment vs separate encoders — the
  padded variant shares MORE weights and may transfer better. Both are cheap.
- **Stage B (Tier 1+, later):** wildly different observation types (pixels, text)
  get their own encoder families; the trunk contract (latent in, latent out) is
  what stays stable. The Gato-style fully tokenized universal interface is the
  limit of this pattern — noted, not built.
- **Stages A/B are scaffolding, not the endgame.** Per-task adapters give each
  task its own retina — necessary for cheap Phase 2 science, but un-human and a
  cap on transfer: nothing perceptual can cross between tasks whose inputs never
  share a format. The singular-agent goal (working hypothesis g) is **Stage C: one
  shared sensory interface** — tasks rendered into a common format, one perceptual
  encoder in front of the trunk. That is Phase 7; it replaces adapters from the
  outside in, and nothing in Stage A/B forecloses it (a pixel rendering is just
  another `obs_spec`).
- The `Task` interface must therefore expose `obs_spec`/`action_spec` from
  Phase 0, even while only Connect 4 exists — that is the only Phase 0 cost of
  this whole design.

Growing the trunk itself when the portfolio outgrows it is working hypothesis (f)
(capacity growth, Phase 4+) — distinct from adapters.

- [ ] Task family: Connect-3, board-size variants, tic-tac-toe, etc., all behind the
      `Task` interface
- [ ] Single trunk, per-task adapters (Stage A); padded-canonical-board vs
      separate-encoders as a registered experiment
- [ ] Measure: does mastery of task A accelerate task B? Compounding across 3+ tasks?
      Forward transfer (episodes-to-threshold) AND backward transfer (retention on
      A after training B — the catastrophic-forgetting metric, measured from the
      first two-task run onward, not deferred to Phase 4)
- [ ] Learned-dynamics track (world model required — ADR-003): withhold the rules;
      the agent learns a transition model from observed transitions and plans against
      it (MuZero-style). Diagnostic: compare planning with the learned model vs the
      true rules to measure world-model error directly.
- [ ] Registered prediction, cheap to state now and scored in Phase 7: transfer has
      (at least) two carriers — *perceptual* (shared input statistics) and
      *strategic* (shared task structure in the trunk). Within the symbolic board
      family we predict transfer > 0 (shared structure, near-shared encoding).
      From symbolic matrices to pixel tasks (Atari) we predict perceptual transfer
      ≈ 0 — a trunk trained on 6×7 matrices buys no perceptual head start — while
      strategic transfer may survive an input swap. Phase 7 separates the two
      cleanly by presenting the SAME game through symbolic and pixel adapters into
      the same trunk.
- [ ] **Policy artifact = multi-task organism** (from the first two-task run): the
      archived policy's metadata lists the tasks it supports — the per-task
      adapter/head component map and which task version(s) each component was
      trained on. Loading any fossil answers "what can this thing play?" without
      guesswork; the transfer matrix is computable from the archive alone.
- [ ] **Per-task replay buffers as archival assets** (working hypothesis e): keep a
      separate experience buffer per task instead of discarding old-task experience
      when training moves on. While training task B, interleave replayed task-A
      transitions (rehearsal) — empirically the strongest known anti-forgetting
      lever and the baseline every cleverer method must beat. Old experience is
      data the agent already paid samples for; throwing it away is throwing away
      the currency this project is measured in.
- [ ] Task detection: be able to find localized area in the policy network that map to a task.  Only open neurons associeted with a task, or if there are none, provision new ones.

### Registered-experiment candidates (human-proposed, 2026-08-31)

- [ ] **Task identity as an input — the network learns what tasks ARE.** Two arms:
      condition the trunk on an explicit task embedding (cheap baseline: task-ID
      one-hot) vs. force the policy to infer which task it is playing from the
      observation stream alone. Hypothesis: inference-from-input builds more
      general representations (the net must notice "this is the small board" the
      way a human does); explicit ID is faster per task but risks siloing knowledge
      by ID. Bonus diagnostic either way: the learned task-embedding space becomes
      a map of the portfolio — tasks that land near each other should be the ones
      that transfer to each other. Falsifiable and cheap.
- [ ] **Prediction accuracy as a first-class score (hypothesis a, sharpened).** In
      the learned-dynamics track, evaluate BOTH how well the policy plays and how
      accurately it predicts the next state (held-out transition error), recorded
      per eval like any benchmark score. Hypothesis: world-model accuracy *leads*
      play strength and predicts transfer better than play strength does — because
      knowing how the world works is the part that generalizes across tasks.
### Registered-experiment candidates (human-proposed, 2026-09-19)

- [ ] **Parallel world-model head (the mechanism hypothesis, vision §3).** Add a
      second output head that predicts the next board state given the action;
      train it jointly with the Q head on the same batches. Arms: reward-only
      (baseline) vs reward+prediction. Score BOTH play strength and held-out
      next-state prediction error. Extension ladder: 1-step prediction →
      k-step rollout prediction → trajectory-with-consequences. Prediction:
      the joint objective reaches a given ladder score in fewer episodes, and
      survives seed variance (multi-seed mandatory post exp-016/017).
- [ ] **Seed-variance management.** Two sub-levers: (i) early-abort — if the
      benchmark hasn't cleared a floor by iteration k, kill the run and re-seed
      (cheap given plateau-stop already exists); (ii) multi-seed as standing
      protocol — no single-seed verdict where the claimed effect is smaller
      than the observed seed spread (exp-012 vs exp-016: 0.116 vs 0.054, same
      recipe).
- [ ] **Positive-signal replay filter.** Train only (or preferentially) on
      transitions that led to wins (+1) and successful blocks. CAUTION,
      recorded so the experiment confronts it: Q-learning needs contrast — a
      value function that never sees bad outcomes has no gradient pushing any
      Q down, and zero-reward transitions are NOT signal-free (their Bellman
      targets carry bootstrapped future value backward). Prior art to cite:
      self-imitation learning (Oh et al. 2018). Framed correctly this is a
      replay-*bias* experiment (a sibling of tactical_fraction), not a
      replay-*filter*.
- [ ] **Archive-league opponents (de-scaffold the diversity lever).** Principle
      (human, 2026-09-19): hand-crafted opponents cannot exist in a
      self-sustaining system — in future domains nobody knows a-priori what a
      good answer looks like. The current diverse-opponents rotation includes a
      scripted take-the-win/block fixture and a random player: scaffolding.
      The domain-general replacement for opponent diversity is the ARCHIVE —
      sample past champions and archived challengers as sparring partners
      (AlphaStar's league). Experiment: recipe with rotation = current champion
      + sampled archive policies (+ pure noise, which encodes no domain
      knowledge), vs the scripted rotation. Also isolates what exp-006/015
      never measured: the scripted fixture's individual contribution.
      HONEST SCOPE NOTE: tactical shaping and the fixture BOTH consume the
      same oracle (`winning_moves`). The same principle eventually retires
      shaping too — its domain-general successor is the world-model head
      (mechanism hypothesis, vision §3): a model that predicts "this move ends
      the game" can generate its own tactical signal in any domain. Scaffolds
      are allowed NOW precisely because the ladder benchmark lets us measure
      what replaces them.
- [ ] **Third conv layer (receptive field 5x5 → 7x7).** Rationale: a 7-wide
      window sees a full 4-window plus one cell on each side — enough to
      locally detect open-ended threats (_XXXX_) that the current 5x5 field
      cannot. Nuance from exp-010: a 3-conv net showed NO advantage at
      supervised solver-label fitting, so the claim must be that depth helps
      the RL loop's optimization/generalization, not representational capacity.
      `TrainerConfig.conv_layers=3` already exists; one-line experiment.

- [ ] **Imagination as experience multiplier (hypothesis h, Dreamer-style).** Train
      the policy on world-model rollouts ("dreams") between real episodes; measure
      the exchange rate — how many imagined episodes substitute for one real
      episode at matched final benchmark score? Second arm: prioritized
      consolidation — replay surprising, high-TD-error experiences preferentially
      (Schaul et al., 2016) vs uniform replay; measure retention and
      samples-to-threshold. One variable at a time: imagination and prioritization
      are separate registered experiments.

**Done when:** sample-efficiency curves answer whether mastering task A reduces the
episodes-to-threshold on task B under matched compute, with forward- and
backward-transfer numbers reported for every task pair. Either outcome is a recorded
result.

## Phase 3 — Pedagogical Evolution & Intrinsic Motivation

Two places "what is interesting right now?" can live, upgraded in order:

**3a — Scheduler-level (external motivation).** A learning-progress scheduler replaces
the Phase 0 heuristic scheduler: each task's interestingness = the slope
of its benchmark curve. Solved tasks (slope ≈ 0, ceiling) and impossible tasks
(slope ≈ 0, floor) both lose compute; the frontier gains it. This is measurable,
lives outside the network, and doesn't contaminate task rewards — which is why it
goes first.

- [ ] Auto-curriculum over the task family: sample tasks by learning progress
      (PLR-style / Oudeyer-style)
- [ ] Compare vs uniform and hand-ordered curricula under matched compute;
      metrics: aggregate sample efficiency AND retention across all tasks

**3b — Agent-level (intrinsic motivation).** Move "interesting" inside the reward:
add an intrinsic bonus to the task reward and let the agent's own behavior — not
the scheduler — allocate attention. Registered experiments, one variable at a time:

- [ ] Curiosity as prediction error (ICM/RND-style): bonus for states the agent
      can't predict; measure exploration coverage + benchmark effect vs 3a baseline
- [ ] Mastery/competence progress as reward (Oudeyer): bonus proportional to the
      agent's own recent improvement — mastery for its own sake; boredom
      (bonus → 0) emerges when a task is topped out
- [ ] **Free play:** present the task menu as part of the environment — a
      meta-environment whose first action is "which task do I practice now?" —
      and let the intrinsically-motivated agent switch tasks itself, the way a
      human drifts from piano to dancing to an essay. Hypothesis: agent-chosen
      practice schedules match or beat the 3a scheduler on sample efficiency and
      retention under matched compute. Requires interleaved rehearsal (working
      hypothesis e) to be in place, else forgetting confounds the result.

**Prioritization is part of the policy, not a fixture around it (the scheduler
is not a one-way door).** Deciding *what to work on, who to spend time with, and
why* is itself an act of intelligence — a human can spend a day opening and
closing a door (waste) or choose to master a new skill and connect it to what
they already know. Phase 0's `Scheduler` is a deliberately dumb external
stand-in for that choice; 3a makes it smarter but still external; 3b (free play)
is the first phase where the *choice moves inside the policy*. The end state:
the object we train and archive is not "a Connect-4 player" but "a chooser that
also plays Connect 4" — the action space includes which task to attend to, and
the same network that learns to play learns to allocate its own attention. This
is a progressive absorption, not a switch: scheduler → learning-progress
scheduler → intrinsic reward → agent-chosen practice → (Phase 6) agent-chosen
*goals*. Each rung is a registered experiment against the rung below, so we can
tell whether internalizing the choice actually helps or just adds variance.

**Curriculum-exhaustion protocol (human-in-the-loop trigger).** Mastery of a task =
benchmark score ≥ its mastery threshold, sustained over K consecutive evals.
The curriculum is exhausted when every task is mastered AND aggregate learning
progress ≈ 0 for M evals (nothing left to climb).

- [ ] Mastery thresholds defined per task version, stored in the task registry
- [ ] On exhaustion: loop emits a CURRICULUM_EXHAUSTED event — writes a status
      record, prints/notifies, and idles on rehearsal-only mode (maintain, don't
      overfit) rather than burning compute
- [ ] The human's job on notification: add the next task(s) at the frontier —
      hard enough that progress > 0, close enough that transfer applies (zone of
      proximal development). The environment ladder below is the menu to pull from.
- [ ] Also fires the inverse alarm: if NO task shows progress and none is
      mastered, the curriculum is too hard or something is broken — notify too.

## Phase 4 — Continual Plasticity

- [ ] Sequential-task benchmark: measure catastrophic forgetting explicitly
- [ ] Plasticity-loss tracking (dormant-neuron stats); neuron reinit (extend the
      connect4-rl prototype)
- [ ] Gradient-guided structural growth (RigL-style), vs static baseline

## Phase 5 — Diagnosis-Driven Architecture Evolution

The loop: instrumented failure → informed proposal (agent/human reads diagnostics +
literature) → registered falsifiable experiment → result recorded. See the tenets in
`docs/vision.md` Component 1 (diagnosed not divined; scales with compute; names its
enrichment; falsifiable prediction; one change at a time).

- [ ] Diagnosis catalog: map observed pathologies (per Phase 0 telemetry) to candidate
      architectural responses
- [ ] Proposal protocol: every architecture experiment cites the diagnostic evidence
      that motivated it
- [ ] If automated search is used: constrained grammar (depth, width, blocks, skips),
      small population + league selection, PBT-style warm starting
- [ ] Only architectures that beat the fixed benchmark AND the incumbent survive

Note: hand-designed architecture experiments (e.g. the cortical-column/voting
experiment, vision.md Component 1) are ordinary registered experiments and may run in
ANY phase — Phase 5 is about systematizing the diagnosis→proposal loop, not about
gatekeeping design work.

## Phase 6 — Self-Directed Goals & Self-Generated Benchmarks

The furthest-out phase, and the one in most tension with Principle 1 ("every task
carries a fixed external benchmark"). It exists because real learning often has no
supplied yardstick: a person learning to perform music, hold a conversation, or
write an essay has no oracle scoring every move. Mastery there is *constructed* —
by soliciting feedback, reasoning about what "good" would mean, and committing to a
larger outcome (Musk choosing a multi-planetary species as the objective that
orders everything below it). Eventually the policy must do the same: take a new
task, propose its own benchmark, and defend why passing that benchmark constitutes
mastery.

**The trap this phase must not fall into is exactly Component 0's failure mode:** a
policy that invents its own benchmark and then scores well on it has measured
nothing (self-referential measurement — the connect4-rl v32 disease, one level up).
The whole discipline of Phases 0–1 exists to prevent this, and Phase 6 must not
quietly undo it. The resolution, staged:

- **6a — Benchmark *proposal*, human/oracle *ratification*.** On a task that still
  HAS an oracle (a Connect-N variant, a held-out classification set), the policy
  proposes a benchmark — a measurement procedure and a mastery threshold — and
  reasons about why it captures mastery. We then check the proposed benchmark
  against the known oracle. Question: can a policy generate a benchmark that
  correlates with ground truth on tasks where we can grade the benchmark itself?
  This is falsifiable and cheap, and it earns the right to the harder version.
- **6b — Grounded feedback where no oracle exists.** For open-ended tasks
  (dialogue, writing, music) the "external, never-changing" signal becomes
  *grounded human/environment feedback*, not a self-generated score: solicited
  human preference judgments, downstream real-world outcomes, or a frozen
  learned reward model with a dated version stamp (a reward model is a benchmark
  only while frozen — the moment it co-adapts with the policy, Elo-style
  non-transitivity returns). The invariant survives in spirit: *the yardstick's
  signal must originate outside the policy being measured*, even when it is no
  longer a clean oracle.
- **6c — Goals, not just tasks.** The policy chooses which self-set goal to pursue
  and why, ordering sub-tasks under a larger committed objective. This is Phase
  3b's free-play choice extended from "which of the given tasks" to "what is worth
  doing at all." Deferred hard, with an explicit guardrail: no self-set goal is
  admitted without a grounded feedback channel (6b) attached — otherwise the
  system optimizes its own approval and we have built the terrarium, not the
  scientist.

- [ ] 6a: benchmark-proposal protocol; measure proposed-vs-oracle correlation on
      graded tasks
- [ ] 6b: grounded-feedback benchmark type (human preference / downstream outcome /
      frozen dated reward model), with the same version-pinning discipline as every
      other benchmark
- [ ] 6c: self-set goals gated on an attached grounded-feedback channel

**Depends on:** Phase 1 (what a benchmark rigorously is) and Phase 3 (intrinsic
motivation, free play). **Revisit trigger to promote from "later" to "now":** the
task family exhausts what human-authored benchmarks can cheaply cover, i.e. we
start wanting to train on tasks (open-ended generation, interaction) where writing
the oracle is itself the bottleneck. Records an ADR when promoted.

## Phase 8 — Growing a Policy Instead of Restarting It (filed 2026-10-23)

**Status: recorded, not started.** Human-proposed; nothing here is to be acted
on until the current line of policies can master Connect 4.

Every experiment so far trains a policy from random weights. That is the right
discipline while the question is "does this change help?", because a fresh
start removes any confound from what the previous policy happened to know. But
it is the opposite of the project's own hypothesis: a system that gets better
at learning cannot begin from nothing each time. Eventually a hypothesis
should be tested by *continuing* from a trained policy, and the act of
continuing well is itself something to learn rules for.

Three directions, each already a candidate hypothesis:

**8a — Perturb the network before continuing.** A trained network is not a
clean slate but also not fully used: some connections have gone to zero and
contribute nothing, some capacity is spent on patterns no longer relevant.
Candidate operations, each a single testable change:
- remove connections that have gone to zero (pruning), and measure whether the
  smaller network keeps its score;
- re-initialise the connections that have gone silent, returning capacity to
  usefulness without discarding what the rest of the network knows;
- add new units or a new layer to a policy that has plateaued, and test
  whether it resumes improving — growth triggered by a diagnosis rather than
  chosen in advance, as Component 1's tenets require.
Prior art to cite when this runs: continual backpropagation and the
loss-of-plasticity literature (Dohare et al., *Nature* 2024), pruning
(Han et al. 2015; the lottery-ticket line), and progressive networks
(Rusu et al. 2016) for growth.

**8b — Order the curriculum deliberately, and keep reviewing.** Switching
hard from one task to another is how a network forgets the first: the weights
that encoded task A are overwritten by whatever serves task B. The remedy is
not exotic — keep practising A while learning B, which is what interleaved
rehearsal means and is the strongest known defence against forgetting
(working hypothesis (e)). Open questions this phase should answer with
measurements rather than assertions: how much review is enough; whether
review should be real past experience or imagined from a world model
(hypothesis (h)); and whether the right review schedule can be *learned*
rather than set by hand — which is the same absorption the scheduler is
already slated for in Phase 3b.

**8c — Make plasticity selective rather than global.** Today every weight is
equally free to change at every moment, which is why learning something new
endangers something old. Required capabilities, each a candidate hypothesis:

- **Measure which parts of the network respond to which task.** The
  prerequisite for everything else in this section: record, per task, which
  units activate strongly and which weights receive large updates. Without
  this, "the part that handles task A" is a figure of speech. It also yields
  a *measurable* definition of task similarity — two tasks are related to the
  degree they engage the same units — which replaces the informal notion used
  in Phase 2.
- **Reduce plasticity where a task has been mastered.** Make the weights that
  matter most to a mastered task resist change, in proportion to how much
  they matter, so competence is protected rather than merely hoped for
  (the importance-weighted-stiffness idea behind elastic weight
  consolidation, Kirkpatrick et al. 2017).
- **Freeze outright what has been mastered AND generalises.** A region that
  carries competence across several tasks is infrastructure, not a draft:
  once its contribution is established on more than one task, stop letting
  later training disturb it. The freeze must be revocable and recorded, and
  its cost measured — a frozen region cannot adapt, so this trades future
  flexibility for present safety and the trade needs a number on it.
- **Restart what has gone dormant.** Units that no longer respond to anything
  are wasted capacity. Detect them (the project already measures dead-weight
  fractions per layer every cycle) and reinitialise them, returning capacity
  to use without disturbing what the rest of the network knows
  (continual backpropagation; Dohare et al., *Nature* 2024).
- **Increase plasticity where a new task needs room.** The converse: when a
  task engages a region that is already stiff with other competence, push it
  into fresh or dormant capacity instead of overwriting.

**8d — Tasks must ladder, and the curriculum must review.** Learning task B
after task A overwrites the weights that encoded A unless A keeps being
practised. This phase has to design the ladder, not discover it by accident.

**When to advance the curriculum — a measurable trigger (human-proposed,
2026-10-26).** The decision to introduce new material should not be a guess.
The mean absolute change in the network's weights per training step is now
recorded every cycle (`series.weight_delta`), and it answers "is this network
still absorbing anything?" — which the gradient norm cannot, because an
optimiser can scale a large gradient down to nothing. The proposal:

- while the weight change is healthy, keep training on the current material;
- when it falls below a threshold — tentatively around 1e-6, to be calibrated
  from observed runs rather than asserted — the network has stopped learning
  from this material, and **that is the moment to introduce the next task**,
  rather than spending more games on something exhausted;
- the new material must be mixed with continued review of the earlier task,
  at a recorded review fraction, so the earlier competence is not overwritten;
- retention is then measured on each earlier task's own frozen evaluation
  definition, so forgetting shows up as a number rather than a suspicion.

This turns "the tasks must ladder up" into a closed loop with a trigger, a
mixture, and a retention measurement — and it means the curriculum advances
on evidence that learning has stalled, not on a schedule. The sanity checks
already flag a weight change below 1e-6 as the point to consider advancing,
and a change of zero as a contradiction, since a training step that moves
nothing means no learning is occurring at all.

The rest of the design:

- each new task is chosen to build on competence the previous ones
  established, so the ladder has rungs rather than gaps;
- training on a new task **continues to review earlier ones**, with the
  review fraction an explicit, recorded parameter — and the first experiment
  is simply how much review is enough;
- retention is measured, not assumed: every earlier task is re-scored on its
  own frozen evaluation definition after later training, which is what makes
  forgetting visible as a number;
- review may eventually be of imagined rather than replayed experience
  (working hypothesis (h)), and the review schedule may eventually be chosen
  by the policy rather than set by hand (the same absorption as the scheduler
  in Phase 3b).

**Why this is deferred rather than queued:** every direction here is about
*continuing* well, and we do not yet have a policy worth continuing from —
the best score so far is 0.116 out of 1.0 with no lookahead. Starting fresh
is still cheap and still the cleanest way to attribute a change. The trigger
to promote this phase: a lineage reaches mastery, or reaches a plateau that
a from-scratch restart demonstrably cannot get past.

## Phase 7 — Sensory Grounding: One Set of Eyes (ADR-004)

*(Phase numbering is thematic, not strictly temporal — Phase 7 can begin when its
trigger fires even if 5/6 have not.)*

Working hypothesis (g) made into a program. A baby and an adult receive essentially
the same sensory stream; the adult just has more wiring assigning meaning to it.
Per-task adapters (Phase 2) give each task its own retina — fine for cheap science,
but a 6×7 matrix input will never generalize toward Atari, throwing, or talking. The
measurable sign of the singular agent: **one input interface supporting more and
more tasks.**

- **7a — Common sensory rendering.** Render the already-mastered task family to
  pixels. The renderer is a versioned component of the task (`connect4-pixels@v1`):
  varied piece colors, sizes, lighting, camera perspective — same game underneath,
  so the SAME solver benchmark still grades play and measurement stays absolute.
  Nothing about Component 0 changes; only the observation channel does.
- **7b — Perceptual pretraining (the developmental curriculum).** Before any game:
  learn objects, persistence, and intuitive physics from raw interaction with the
  rendered world — pieces fall down the column, land, rest on the piece below
  (audio events optional, later). This is the world model (ADR-003) moved down to
  the sensory floor. Curriculum order: passive next-frame prediction → interactive
  prediction (drop a piece, predict the outcome) → games. The "feel" that pieces
  will fall is exactly a learned dynamics prior over the shared sensory stream.
- **7c — The tree of expertise, measured.** Re-learn the mastered family from
  pixels and score three falsifiable things: (i) does perceptual pretraining (7b)
  accelerate pixel-Connect-4 vs learning it from raw pixels cold? (ii) do
  invariances hold — mastery persists across piece color / lighting / viewpoint
  changes with no retraining? (iii) does the same perceptual encoder accelerate the
  NEXT visually-presented task (rendered Go, Atari)? The transfer matrix gains a
  second axis: perceptual vs strategic transfer, separable because the same game
  can be presented through symbolic and pixel adapters into the same trunk.

**Costs and sequencing, honestly:** pixels multiply per-episode compute by one to
two orders of magnitude. This phase does not replace the symbolic track — Phases
2–4 on cheap matrix inputs remain the fast science loop where transfer, forgetting,
and plasticity results are cheapest to buy. **Promotion trigger:** Phase 2 verdict
is in AND either (a) transfer saturates at shallow feature reuse — suggesting the
missing enrichment is input-level sharing — or (b) the ladder adds the first task
that natively arrives in pixels (Tier 1+).

## Growing networks: the second stream of research (added 2026-12-12)

*The numbered phases above are the plan for the first stream, "learn faster
each time". This section is the plan for the second, "growing networks". The
reasons are in `docs/vision.md` section 7. The steps are named for what they
are, not numbered. They overlap, and all of them start small. A rewrite of the
whole roadmap in the same plain style is owed.*

**The question.** How can a network take on new tasks by changing its own
shape and connections, without forgetting what it knows? The result we want is
a teaching strategy: a small set of rules, written in a formal language over
ten basic operations, that carries a network up a ladder of tasks.

**The steps.**

- [x] **The network and its basic operations.** A network that can be changed
      only by adding or removing a node, adding or removing a connection,
      strengthening or weakening a connection, raising or lowering a bias, and
      raising or lowering plasticity. `growing_networks/core/network.py`.
- [x] **Exact scoring.** Every task lists every question; mastery is every
      question right. The scorer and the tasks are protected files.
- [x] **First growth result.** Adding a node when learning stalls masters
      "same" where gradient descent alone cannot (`g000-grow-when-stuck`).
- [ ] **How tasks are posed.** *We experiment not only with tasks but with how
      a task is shown to the network.* What computing and logic are, and how
      true-or-false values, whole numbers and fractions should be presented, is
      an open question and not a detail. Each way of posing a task is compared
      on examples needed, network size needed, and whether what was learned
      extends to cases never taught. Where possible the network is left to
      find its own way of holding a value.
- [ ] **The yardstick.** The smallest network known to solve each small task,
      so that a growth rule can be judged on waste.
- [ ] **The task ladder.** Copy, not, and, or, same, different; expressions of
      two to four terms with brackets; adding one, addition, subtraction,
      multiplication; tasks that need memory; small games against another
      agent whose rules the teacher makes harder step by step. Some tasks are
      held back to test rules on.
- [ ] **The formal language.** Strategies and hypotheses written so that a
      program runs them and computes the verdict (`docs/formal-language.md`).
- [ ] **Is the network full?** Tell "no room" from "slow learning", so that a
      node is added only when room is the problem.
- [ ] **Where does a skill live?** Find the nodes and connections a task
      depends on, so that a change for a new task leaves them alone.
- [ ] **A second skill without losing the first.** The table of what each new
      skill did to every old one. The baseline to beat is revisiting old
      tasks.
- [ ] **Skills that help each other.** Examples needed for a task after
      related tasks, against starting from nothing.
- [ ] **Removing what is idle,** and measuring whether a very small network
      breaks on inputs it was never taught.
- [ ] **The schedule of tasks.** When to practise which task, how often to
      revisit, how fast to introduce new ones. Later, a learned description of
      each task in place of a bare label.
- [ ] **Brute-force search over rules.** Millions of candidate strategies,
      scored on sequences of tasks, with the survivors tested on tasks they
      never saw.
- [ ] **New operations when tasks demand them:** memory (connections that
      loop back), and signals that act on a whole region.
- [ ] **The test that matters.** A rule found here lowers the examples needed
      for a new task in the first stream, at real size.

## Not Phases (running throughout)

- League + archive selection pressure (from Phase 0)
- Experiment registry discipline
- STATE.md updates every session

## Environment Ladder (beyond Phase 2's task family)

Promotion rule: an agent graduates a tier only by demonstrating transfer — learn tier
N+1 measurably faster because of tier N, without losing tier N. Details and references
in `docs/vision.md` §3.

- Tier 0: Connect-N family, tic-tac-toe (solvers = exact evaluation)
- Tier 1: MiniGrid / BabyAI (partial observability, grounded language)
- Tier 2: Crafter / Craftax (open-ended, long-horizon; world models earn their keep)
- Tier 3: DM Control, Procgen (physics, procedural generalization)
- Tier 4: Melting Pot, Hanabi, Overcooked (other agents, conventions, theory of mind)
- Tier 5: Minecraft via MineDojo (open world; beyond single-machine compute)

## Parked (see docs/vision.md §5 for revisit triggers)

- Resource-competition ecology
- Learned structural-update policy
- Physical embodiment

*World models were parked here in Revision 2; promoted via ADR-003 to Phase 2.*
