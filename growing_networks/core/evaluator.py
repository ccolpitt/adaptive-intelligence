"""The scorer. It decides whether a network has mastered a task.

This file is the "evaluator" component (see components.json).

PROTECTED FILE. Nothing that is being measured may change the thing that
measures it. Agents and learning rules must not edit this file or tasks.py.
A checksum of both is kept in swarm/protected.sha256 and checked by
`python swarm/status.py`. To change how scoring works, propose it on the
message board; the change lands as a new version and old scores keep the
version they were measured with.

Scoring is exact. Every task lists every possible question, so the score is
the share of ALL questions answered correctly, with no sampling and no noise.
Mastery means every question right.
"""

from __future__ import annotations

VERSION = "0.1"


def score(net, task, representation, silence=()):
    """Ask the network every question in the task and count the right answers.

    `silence` lists node ids forced to zero for this measurement only. It is
    how we find where a skill lives: silence a node and see which tasks fail.
    """
    outputs = net.run(representation.inputs(task), silence=silence)
    answers = representation.read(outputs)
    correct = sum(a == want for a, (_, want) in zip(answers, task.cases))
    n = len(task.cases)
    return {
        "task": task.key,
        "representation": representation.key,
        "evaluator": VERSION,
        "correct": correct,
        "questions": n,
        "score": correct / n,
        "mastered": correct == n,
    }


def node_importance(net, task, representation):
    """For each hidden node: how far the score drops if that node is silenced.

    This is the simplest possible answer to "where does this skill live?",
    the same test a brain scientist runs by studying an injury. A drop of 0
    means the task does not need that node.
    """
    whole = score(net, task, representation)["score"]
    return {node: whole - score(net, task, representation, silence=(node,))["score"]
            for node in net.hidden_ids}
