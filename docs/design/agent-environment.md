# The Agent Environment

*How the machine that runs the agents is set up, what is deliberately
forbidden on it, and what is still unresolved. Written 2026-11-11 so that a
session arriving on the Cloud Desktop does not rediscover a week of dead
ends.*

The goal this serves: **run several long-lived agents that keep working while
the human is away**, so the improvement loop advances overnight rather than
only while someone watches it.

---

## The machine

| | |
|---|---|
| Host | `dev-dsk-cmcol-2a-15a5c501.us-west-2.amazon.com` |
| OS | Amazon Linux 2023.12 (glibc 2.34) |
| Size | 16 vCPU, 30 GB RAM, 500 GB disk, `c6i.4xlarge` |
| Fleet | `scot-fcst-rl-fleet` (auto-mapped 2026-11-16; nothing to do) |
| Repo location | clone `github.com/ccolpitt/adaptive-intelligence` (public, no credentials needed) |

**A previous desktop, `dev-dsk-cmcol-2a-34f7c78f`, is abandoned.** It ran
Amazon Linux 2, whose glibc 2.26 is below the 2.28 that current tooling
requires, and which reached end of life on 2026-06-30. If a command fails
with a cryptic loader error, check the hostname before debugging anything
else.

### Installed

| Tool | Version | Notes |
|---|---|---|
| Claude Code | 2.1.318 (ASBX build, stable channel) | `toolbox install claude-code`. Needs `~/.toolbox/bin` on `PATH` |
| herdr | current | Keeps agent sessions alive across disconnects |
| builder-mcp | 54 tools | Internal code search, wiki, Quip, Taskei, tickets, pipelines |
| pipeline-assistant | 13 tools | Ships with the ASBX build |
| `arcc-mcp` | **failing** | Not needed for this project. Left broken deliberately |

Python, PyTorch and the harness itself still need installing in a virtual
environment on this machine — that has **not** been done yet.

---

## Models, and why there are no AWS credentials here

Claude Code reaches Opus 5.5 through Amazon's managed Bedrock pool,
authenticated by Midway. **There are deliberately no AWS credentials on this
machine**, and `~/.aws/` does not exist.

That is a decision, not an omission. The alternative — "bring your own
account" — would point Claude Code at a specific AWS account for dedicated
model quota. The only account available is `397517475304` / `SCOTRL-llmcline`,
which is:

- **owned by someone else** (primary owner `alpkr`), and marked **Production**
- already carrying **$150–540/day** of the team's own Bedrock traffic

An agent holding credentials for that account could, in principle, use them
for anything those credentials permit, because the agent has a shell. The
guardrail chosen instead is the only kind that cannot be talked around:
**the machine holds no credentials, so no agent on it can reach that
account.**

Cost consequence: model usage is **not** billed to the team account. The
agents are effectively free at the margin, which also means their cost is not
separately visible.

### If dedicated quota is ever wanted

It is blocked on a permission, not on anything technical. `ada` cannot assume
any custom role in that account:

```
is not authorized to assume role .../BedrockModelInvokeRole
Check Bindles 'CanAssume' role permissions
```

This was verified twice: once against a purpose-built invoke-only role, and
once against the account's pre-existing, correctly registered `cline-role`.
Both fail identically, which proves the blocker is **not** role
configuration — the Midway principal `cmcol@` simply has `CanAssume` on
nothing but `IibsAdminAccess-DO-NOT-DELETE`. Creating more roles cannot fix
it. The grant must come from the account owner or the Bindle admins.

An unused `BedrockModelInvokeRole` was created in that account on 2026-11-07
while diagnosing this, and never successfully assumed. It should be mentioned
to `alpkr` and removed.

**Do not pursue this without a reason.** It buys dedicated quota. It does not
buy better models — Opus 5.5 is already available.

---

## What agents on this machine may not do

`~/.claude/settings.json` sets `defaultMode: auto` so turns run without
prompting, with a deny list. Verified working: a request to run
`aws sts get-caller-identity` was refused.

Blocked, and why:

| Rules | Reason |
|---|---|
| `Bash(aws *)`, `Bash(ada *)`, `Bash(mwinit *)` | No AWS or credential tooling. Nothing here needs it |
| `Read(~/.aws/**)`, `Read(~/.ssh/**)`, `Read(~/.midway/**)` | The machine holds Midway credentials and SSH keys. Agents stay out |
| `Bash(sudo *)` | No system modification |
| `Bash(git reset --hard*)`, `Bash(git push*--force*)`, `Bash(rm -rf ~*)` | **Project-specific.** The store is append-only and principle 4 is *archive, never delete*. A negative result is as valuable as a positive one, so an agent tidying up a branch could destroy evidence |

**These rules match command text, so they are a second layer and not a
boundary.** The real boundary is that the credentials they protect against
misusing are not present. If AWS credentials ever land on this machine, the
deny list is not sufficient on its own.

---

## Unresolved

- **Idle shutdown is unknown.** If this machine powers itself off when idle,
  overnight agent runs die and herdr cannot prevent it. The cost estimate
  shown at creation ($40.92/month for a 16-vCPU instance) is far below what
  continuous running would cost, which suggests the estimate assumes the
  machine is stopped much of the time. **Settle this before trusting any
  unattended run.**
- **Python environment not yet built** on this machine.
- **No GPU.** `CDD GPU Access` requires a manager's approval. Connect 4
  trains fine on CPU; a larger task may not.

---

## Daily routine

```bash
mwinit -o     # ~20 hour Midway session. Without it, tooling fails
herdr         # reattach; sessions kept working while you were away
```

`claude --continue` resumes the last session in a folder; `claude --resume`
offers a list.

---

## Cost shape of the loop, and what follows from it

Reasoning is metered per token. Training is CPU time on a machine already
paid for. **Deciding what to try costs far more than trying it** — roughly
two orders of magnitude.

Two consequences for how agents should be used here:

1. **Never have an agent watch a run.** Polling a training job every ten
   minutes pays model prices to read a log file. Design a batch of
   experiments, let deterministic code run and score them, and wake the agent
   once to read verdicts and decide the next batch. `promotion_gate.py`,
   `experiment_registry.py` and `improvement_loop.py` are deliberately plain
   code for this reason — keep them that way.
2. **Tokens per useful experiment is a real metric.** It decides whether an
   automated loop beats a human doing the same work, and it belongs in the
   registry next to ladder scores — measured, not assumed, to the same
   standard the project demands of everything else.

A note on framing, because it changes what to expect: the model does not pass
any capability to the policy. Nothing is inherited. The policy's 0.705 came
entirely from self-play against budgeted-search targets. The model is an
expensive experimenter running cheap experiments — so the lever that moves
the benchmark is the training setup, never a smarter agent.

---

## What a fresh clone does and does not get

**Gets:** every cycle record, the full append-only archive index, lineage
logs, every score and promotion, the registry, rubrics, and the reigning
champion `connect4-L5-pol-00190.pt` (exempted in `.gitignore`).

**Does not get:** the other 654 archived policies (972 MB of `.pt` files),
`store/checkpoints/`, and derived renders. Those are local artifacts by
policy — the auditable record is committed, the binaries are not. Off-machine
durability for the full archive is still an open decision (git-lfs or object
storage); GitHub's free LFS tier is 1 GB, which the archive would nearly
exhaust on its own.

Consequence: a fresh machine can **read** the entire history and **play and
evaluate the champion**, but cannot replay an arbitrary past policy without
retraining it.
