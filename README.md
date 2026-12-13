# adaptive-intelligence

Research toward a learner that does not need a large language model, learns
each new skill faster than the last, and does so with little compute and
memory.

**The central hypothesis:** one network that has learned several related
tasks should learn the next one with less work than a network starting from
nothing.

## Two streams of work

| Stream | What it studies | Where to read |
|---|---|---|
| Growing networks | Very small networks on exact tasks: rules for adding neurons, sharing them between tasks and keeping old tasks right | [`wiki/Home.md`](wiki/Home.md), [`wiki/Findings.md`](wiki/Findings.md) |
| Learn faster each time | Connect Four and smaller board games, used to test whether earlier learning carries over | [`wiki/Connect Four.md`](wiki/Connect%20Four.md) |

Experiments are run in rounds by a group of software agents, each with a
written brief, and checked by a coordinator that repeats one headline of
every result on runs the agent did not use. The current state of every
round is in [`swarm/STATUS.md`](swarm/STATUS.md).

## Where it stands (13 December 2026)

- **One network can now be cheaper than separate ones.** Teaching the 16
  tasks of the task ladder to one network, one after another, took about
  two thirds of the compute of 16 separately tuned networks built from the
  same kind of neuron, with every task still right and about a third of
  the stored weights. Four rounds earlier the same comparison stood at 5.7
  times. Against separate networks given a better kind of neuron it is
  about even, and against separate networks grown from small it still
  costs about twice as much. What holds in every comparison is that later
  tasks need far fewer training steps on the shared network.
- **This holds only where each task builds on the one before.** For tasks
  that share less, one network still costs 2 to 50 times more, and the cost
  rises as tasks are added. That is the main open problem.
- **Connect Four.** A network trained only by playing itself scores 0.705
  on a yardstick of games against perfect-play programs (0.600 on openings
  it was not selected on), and 0.815 when allowed to examine 200 positions
  per move. A network nine times smaller plays as well.

Positive and negative results are both kept, in
[`wiki/Findings.md`](wiki/Findings.md). Terms are defined in
[`wiki/Glossary.md`](wiki/Glossary.md).

## Other documents

| Doc | What it is |
|---|---|
| [`docs/vision.md`](docs/vision.md) | The aims and the plan |
| [`wiki/Formal definitions.md`](wiki/Formal%20definitions.md) | The mathematics: network, loss, work, rules |
| [`docs/formal-language.md`](docs/formal-language.md) | The language in which teaching rules are written |
| [`docs/components.md`](docs/components.md) | Every working part, with its version |
| [`docs/using-the-harness.md`](docs/using-the-harness.md) | How to run the game code |

Trained weights are not kept in this repository. The game commands below
need a trained policy on disk.

## Setup (any machine)

Requires Python 3.12.

```bash
git clone https://github.com/ccolpitt/adaptive-intelligence.git
cd adaptive-intelligence
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest            # fast suite + slow learnability canary (~30 s)
```

All dependencies are pinned exactly — the environment is part of every
experiment's conditions. If a pin must change, that's a condition change:
note it in the experiment registry.

## Usage

Full command reference: [`docs/using-the-harness.md`](docs/using-the-harness.md).
The four you will want first:

```bash
# Play the current champion. Add --lookahead 200 to let it think.
python3 -m harness play

# List the policies you could play instead.
python3 -m harness policies

# What a benchmark score is actually worth. Read this before any other number.
python3 -m harness reference

# Is anything training, and how far has it got?
python3 -m harness status
```

## Repository layout

| Path | What it is |
|---|---|
| `harness/` | The Phase 0 loop harness (interfaces, loop, archive, registries, evaluator, CLI) |
| `tests/` | The proof the harness isn't a source of training errors — run before every experiment batch |
| `store/` | Persistent results, committed to git: `archive/` (append-only policy fossil record), `registry/` (task + experiment JSONL registries), `telemetry/` (training curves). Grows append-only by design; revisit storage (git-LFS / external) when it approaches ~500 MB. |
