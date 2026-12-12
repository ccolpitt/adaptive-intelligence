"""The space of schedules as data: a schedule is a *practice rule* (which introduced tasks are practised, and with what weight, at
each step) plus an *introduction rule* (when the next task comes in). Both are small dictionaries, so a schedule can be written
down, stored in an experiment record, drawn at random and searched.

    from growing_networks.work.language import sched_space as S
    f = S.make({"practice": {"kind": "newest_plus_old", "r": 0.25}, "intro": {"kind": "newest_mastered"}})
    H.run_trial(f, seq, seed, n_in=3)

Practice rules (`practice.kind`):
  newest              only the newest task
  newest_plus_old     the newest at weight 1 and every older task at weight r, every step              (r)
  newest_plus_old_every  the newest every step; every older task at weight 1 on every p-th step     (p)
  all                 every introduced task at weight 1
  unmastered          every introduced task that is not mastered now (nothing if all are mastered)
  unmastered_plus_rehearsal  as unmastered, and every p-th step also every older mastered task      (p)
  newest_plus_slipped the newest and every older task that was once mastered and is not now
  slipped_else_newest the lowest-scoring slipped older task alone if there is one, else the newest
  lowest              only the introduced task with the lowest score
  fastest             only the unmastered task whose error fell most over the last 20 steps
Introduction rules (`intro.kind`):
  newest_mastered     the newest task is mastered
  newest_mastered_none_slipped  the newest task is mastered and no older task has slipped
  all_mastered        every introduced task is mastered
  all_stable          every introduced task has been mastered on each of the last 20 steps
  every               T steps after the last arrival, whatever has been mastered                       (T)
Every rule also brings the next task in when the newest has been there `cap` steps (the harness's CAP, 400), except `every`.
"""
from __future__ import annotations

import itertools

PRACTICE = {
    "newest": [{}],
    "newest_plus_old": [{"r": r} for r in (0.1, 0.25, 1.0)],
    "newest_plus_old_every": [{"p": p} for p in (2, 4, 8)],
    "all": [{}],
    "unmastered": [{}],
    "unmastered_plus_rehearsal": [{"p": 8}],
    "newest_plus_slipped": [{}],
    "slipped_else_newest": [{}],
    "lowest": [{}],
    "fastest": [{}],
}
INTRO = {"newest_mastered": [{}], "newest_mastered_none_slipped": [{}], "all_mastered": [{}], "all_stable": [{}], "every": [{"T": 25}, {"T": 100}]}


def space():
    """Every schedule in the space, as genomes."""
    out = []
    for pk, pv in PRACTICE.items():
        for pp in pv:
            for ik, iv in INTRO.items():
                for ip in iv:
                    out.append({"practice": {"kind": pk, **pp}, "intro": {"kind": ik, **ip}})
    return out


def name(g):
    p, i = g["practice"], g["intro"]
    f = lambda d: d["kind"] + "".join(f"[{k}={v}]" for k, v in d.items() if k != "kind")
    return f(p) + " | " + f(i)


def _newest(o):
    return o["intro"][-1]


def _old(o):
    return o["intro"][:-1]


def make(g):
    pk, ik = g["practice"], g["intro"]

    def practice(o):
        kind, newest, old = pk["kind"], _newest(o), _old(o)
        if kind == "newest":
            return {newest: 1.0}
        if kind == "newest_plus_old":
            w = {t: pk["r"] for t in old}
            w[newest] = 1.0
            return w
        if kind == "newest_plus_old_every":
            w = {newest: 1.0}
            if o["t"] % pk["p"] == 0:
                for t in old:
                    w[t] = 1.0
            return w
        if kind == "all":
            return {t: 1.0 for t in o["intro"]}
        if kind == "unmastered":
            return {t: 1.0 for t in o["intro"] if not o["mastered"][t]}
        if kind == "unmastered_plus_rehearsal":
            w = {t: 1.0 for t in o["intro"] if not o["mastered"][t]}
            if o["t"] % pk["p"] == 0:
                for t in old:
                    w[t] = 1.0
            return w
        if kind == "newest_plus_slipped":
            w = {newest: 1.0}
            for t in old:
                if o["ever"][t] and not o["mastered"][t]:
                    w[t] = 1.0
            return w
        if kind == "slipped_else_newest":
            sl = [t for t in old if o["ever"][t] and not o["mastered"][t]]
            if sl:
                return {min(sl, key=lambda t: (o["score"][t], t)): 1.0}
            return {newest: 1.0}
        if kind == "lowest":
            return {min(o["intro"], key=lambda t: (o["score"][t], -t)): 1.0}
        if kind == "fastest":
            cand = [t for t in o["intro"] if not o["mastered"][t]]
            if not cand:
                return {newest: 1.0}
            return {max(cand, key=lambda t: (o["gain"][t], t)): 1.0}
        raise ValueError(kind)

    def introduce(o):
        kind, newest = ik["kind"], _newest(o)
        capped = o["age"][newest] >= o["cap"]
        if kind == "newest_mastered":
            return bool(o["mastered"][newest]) or capped
        if kind == "newest_mastered_none_slipped":
            slipped = any(o["ever"][t] and not o["mastered"][t] for t in _old(o))
            return (bool(o["mastered"][newest]) and not slipped) or capped
        if kind == "all_mastered":
            return all(o["mastered"][t] for t in o["intro"]) or capped
        if kind == "all_stable":
            return (all(o["mastered"][t] for t in o["intro"]) and all(o["stable"][t] for t in o["intro"])) or capped
        if kind == "every":
            return o["age"][newest] >= ik["T"]
        raise ValueError(kind)

    def schedule(o):
        return practice(o), introduce(o)
    return schedule


# the named schedules of l007/l009 written as genomes
NAMED = {
    "seq_pure": {"practice": {"kind": "newest"}, "intro": {"kind": "newest_mastered"}},
    "seq_mix_0.25": {"practice": {"kind": "newest_plus_old", "r": 0.25}, "intro": {"kind": "newest_mastered"}},
    "round_robin": {"practice": {"kind": "all"}, "intro": {"kind": "all_mastered"}},
    "fixed_mix_P2": {"practice": {"kind": "newest_plus_old_every", "p": 2}, "intro": {"kind": "newest_mastered"}},
    "fastest": {"practice": {"kind": "fastest"}, "intro": {"kind": "newest_mastered"}},
    "slipped_first": {"practice": {"kind": "slipped_else_newest"}, "intro": {"kind": "newest_mastered_none_slipped"}},
    "stable_intro": {"practice": {"kind": "newest_plus_slipped"}, "intro": {"kind": "all_stable"}},
    "unfinished_first": {"practice": {"kind": "unmastered"}, "intro": {"kind": "newest_mastered"}},
}
