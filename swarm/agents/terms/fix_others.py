"""Term fixes for every in-scope document except wiki/Findings.md (done earlier by
fix_findings.py). Exact-string edits, each applied only where the old string is found.
A second part turns the word "node(s)" into "neuron(s)" in prose, leaving fenced code,
backticks, [[page names]] and file/code names alone. Writes divergences rows to
swarm/agents/terms/_rows.tsv (document <TAB> words used <TAB> term <TAB> count <TAB> status)."""
import re, sys, io
ROWS = []
MISSING = []

def edit(path, pairs):
    s = open(path, encoding="utf-8").read()
    for old, new, words, term in pairs:
        n = s.count(old)
        if n == 0:
            MISSING.append((path, old))
            continue
        s = s.replace(old, new)
        ROWS.append((path, words, term, n, "fixed"))
    open(path, "w", encoding="utf-8").write(s)

# ---------- node -> neuron in prose ----------
PROT = re.compile(r"(\[\[[^\]]*\]\]|`[^`\n]*`|\$[^$\n]*\$)")
WORD = re.compile(r"\b(Nodes?|nodes?)\b")
def node_fix(path, skip_vector=False):
    out = []
    infence = False
    count = 0
    for line in open(path, encoding="utf-8").read().split("\n"):
        if line.lstrip().startswith("```"):
            infence = not infence
            out.append(line); continue
        if infence or line.startswith("    "):
            out.append(line); continue
        parts = PROT.split(line)
        new = []
        for i, p in enumerate(parts):
            if i % 2 == 1:
                new.append(p); continue
            def r(m):
                nonlocal count
                w = m.group(1)
                # sentences that say older files use "node" are kept
                count += 1
                return ("Neuron" if w[0] == "N" else "neuron") + ("s" if w.endswith("s") else "")
            new.append(WORD.sub(r, p))
        out.append("".join(new))
    open(path, "w", encoding="utf-8").write("\n".join(out))
    ROWS.append((path, "node, nodes (and node vector)", "neuron, neurons (neuron vector)", count, "fixed"))

# ---------- explicit edits ----------
W = "wiki/"
edit("swarm/README.md", [
    ("prediction, arms, seeds, budget, exact command", "prediction, arms, random starts, budget, exact command", "seeds (for the random starts used)", "random start"),
    ("on at least three seeds.**", "on at least three random starts.**", "seeds (for runs)", "run; random start"),
    ("on how many seeds. \"Adding a node when stalled masters 'same' in\na median of 393 steps on 10 of 10 seeds, but uses up to 3 hidden nodes where 1",
     "on how many runs. \"Adding a neuron when stalled learns 'same' in\na median of 393 steps on 10 of 10 runs, but uses up to 3 hidden neurons where 1",
     "node, masters, seeds", "neuron, learned, run"),
])
edit("demos/README.md", [
    ("the ladder is only level (1.03)", "the task ladder is only level (1.03)", "ladder", "task ladder"),
    ("The switches are set by neurons that read a", "The gates are set by neurons that read a", "switches (the noun)", "gate"),
    ("answers most sums it was never shown.", "answers most held-back sums (sums kept out of its training).", "never shown (for held-back questions)", "held back"),
])
edit("docs/20261214-recap.md", [
    ("took unseen sums from 0% to 93% right", "took held-back sums from 0% to 93% right", "unseen sums", "held back"),
    ("With switches set by\nneurons", "With gates set by\nneurons", "switches (the noun)", "gate"),
    ("a quick test used as the switch between \"share\"", "a quick test used as the gate between \"share\"", "switch (the noun)", "gate"),
    ("selects them through a switch inside the network?", "selects them through a gate inside the network?", "switch (the noun)", "gate"),
    ("and switches set by", "and gates set by", "switches (the noun)", "gate"),
    ("answered unseen pairings", "answered held-back pairings", "unseen pairings", "held back"),
    ("| Gate, switch |", "| Gate (older reports: switch) |", "switch", "gate"),
])
edit("docs/related-work-draft.md", [
    ("our held-back score (0.35 to 0.46)", "our held-back accuracy (0.35 to 0.46)", "held-back score", "held-back accuracy"),
    ("Topic 7. Unseen tasks from a structured instruction; learned switches; unseen combinations",
     "Topic 7. Held-back tasks from a structured instruction; learned gates; held-back combinations", "unseen tasks, learned switches, unseen combinations", "held back; gate"),
    ("A network answering unseen tasks from an instruction", "A network answering held-back tasks from an instruction", "unseen tasks", "held back"),
])
edit(W + "The formal language.md", [
    ("Each connection has a strength", "Each connection has a weight", "strength", "weight"),
    ("How wrong the network is on a task; share of questions right; all right", "How wrong the network is on a task (the loss); share of questions right (the accuracy); all right (learned)", "error, score, mastered", "loss, accuracy, learned"),
    ("The error has stopped falling", "The loss has stopped falling", "error", "loss"),
    ("Which way a task wants a strength to move", "Which way a task wants a weight to move (the gradient)", "pull, strength", "gradient, weight"),
    ("How far a task's score falls if a node is silenced", "How far a task's accuracy falls if a node is silenced (the ablation effect)", "dependence, score", "ablation effect, accuracy"),
    ("times its pull.", "times its gradient.", "pull", "gradient"),
    ("when the error has fallen less than 1% over 200 steps and the task\nis not mastered, add a node connected from the inputs to the outputs with\nsmall random strengths.",
     "when the loss has fallen less than 1% over 200 steps and the task\nis not learned, add a node connected from the inputs to the outputs with\nsmall random weights.", "error, mastered, strengths", "loss, learned, weights"),
    ("- **Memory.** A strategy can keep a number per connection", "- **Rule state.** A strategy can keep a number per connection", "memory (for rule state)", "rule state"),
    ("mastered the bracket tasks is now written as data.", "learned the bracket tasks is now written as data.", "mastered", "learned"),
    ("memory per node", "rule state per node", "memory (for rule state)", "rule state"),
    ("decides each strength's change from that strength's own history", "decides each weight's change from that weight's own history", "strength", "weight"),
    ("network's strengths from a description", "network's weights from a description", "strengths", "weights"),
])
edit(W + "From skills to language.md", [
    ("**Ladders for the senses.** Each channel gets its own ordered list of tasks,", "**Task lists for the senses.** Each channel gets its own ordered list of tasks,", "ladder (a third meaning)", "ordered list of tasks"),
    ("\"Ladder\" here means any ordered list of tasks. It is not\nthe task ladder of 16 tasks, and it is not the Connect Four solver ladder.",
     "A \"task list\" here is any ordered list of tasks. It is not\nthe task ladder of 16 tasks, and it is not the Connect Four solver ladder.", "ladder (a third meaning)", "ordered list of tasks"),
])
edit(W + "Representations.md", [
    ("lifted the share right from 0.75 to 0.94", "lifted the accuracy from 0.75 to 0.94", "share right", "accuracy"),
])
edit(W + "Node vectors and steering.md", [
    ("on the ladder network", "on the task-ladder network", "ladder", "task ladder"),
])
edit("docs/vision-draft-rev4.md", [
    ("Can one network master task after", "Can one network learn task after", "master (for a task)", "learn"),
    ("(a node is one artificial neuron; a hidden node is one", "(a neuron is one artificial unit; a hidden neuron is one", "node", "neuron"),
    ("### 5.2 A ladder of tasks for each sense", "### 5.2 An ordered list of tasks for each sense", "ladder (a third meaning)", "ordered list of tasks"),
    ("(the ladder at 5.6 times separate networks)", "(the task ladder at 5.6 times separate networks)", "ladder", "task ladder"),
    ("on all 16 tasks of the ladder, below 1", "on all 16 tasks of the task ladder, below 1", "ladder", "task ladder"),
    ("On the ladder, learning progress cost", "On the task ladder, learning progress cost", "ladder", "task ladder"),
    ("> If one network masters task A and then learns a related task B, it\n> reaches mastery on B in far fewer examples than a fresh network would.",
     "> If one network learns task A and then learns a related task B, it\n> learns B in far fewer exposures than a network taught nothing first would.", "masters, mastery (for a task), examples, fresh network", "learns, exposures, network taught nothing first"),
    ("Mixed lessons held the small game", "Lessons held the small game", "mixed lessons", "lessons"),
    ("against every opponent on the\nladder.", "against every opponent on the\nsolver ladder.", "ladder", "solver ladder"),
    ("### The skill ladder for Stream A", "### The skill list for Stream A", "ladder (a third meaning)", "ordered list of skills"),
    ("[Reading] The ladder has not moved past rung 1.", "[Reading] The skill list has not moved past its first skill.", "ladder, rung", "ordered list"),
    ("### The ladder for Stream B", "### The task list for Stream B", "ladder (a third meaning)", "ordered list of tasks"),
    ("93.5% of 2,000 unseen pairs", "93.5% of 2,000 held-back pairs", "unseen pairs", "held back"),
    ("more unseen sums than a large one", "more held-back sums than a large one", "unseen sums", "held back"),
    ("81% against 82% on unseen three-input tasks", "81% against 82% on held-back three-input tasks", "unseen tasks", "held back"),
    ("whole-ladder ratio was corrected", "whole-task-ladder learning compute ratio was corrected", "whole-ladder ratio", "learning compute ratio"),
    ("the ratio is far above\n1 and rises", "the learning compute ratio is far above\n1 and rises", "the ratio", "learning compute ratio"),
    ("keep the ratio level at about 0.7", "keep the learning compute ratio level at about 0.7", "the ratio", "learning compute ratio"),
    ("report the ratio as tasks are", "report the learning compute ratio as tasks are", "the ratio", "learning compute ratio"),
    ("The one-network ratio fell", "The learning compute ratio fell", "one-network ratio", "learning compute ratio"),
    ("not only the strengths of a network's connections", "not only the weights of a network's connections", "strengths", "weights"),
    ("| Connection strengths; connections growing", "| Connection weights; connections growing", "strengths", "weights"),
    ("when to change a\nstrength, and what to practise next.", "when to change a\nweight, and what to practise next.", "strength", "weight"),
    ("change strengths and biases", "change weights and biases", "strengths", "weights"),
])

# node -> neuron
for p in ["wiki/Formal definitions.md", "wiki/The formal language.md", "wiki/The task bank.md",
          "docs/vision-draft-rev4.md", "wiki/Channels and shared outputs.md"]:
    node_fix(p)

edit("wiki/Formal definitions.md", [
    ("on fresh seeds)", "from other random starts)", "fresh seeds", "random start"),
    ("closing a switch, choosing what to practise", "closing a gate, choosing what to practise", "switch (the noun)", "gate"),
])

with open("swarm/agents/terms/_rows.tsv", "w", encoding="utf-8") as f:
    for r in ROWS:
        f.write("\t".join(str(x) for x in r) + "\n")
for m in MISSING:
    print("MISSING", m)
