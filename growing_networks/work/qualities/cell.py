"""cell.py: one cell = one task set, taught one way, one random start (seed). Measures everything of ql.py.
Ways of teaching (the arms):
  fixed_alone     large fixed network (32 hidden neurons), ordered code, the target task taught alone from nothing (plain control)
  grown_alone     network grown from one neuron with weight decay 0.01, target alone
  scalar_alone    as fixed_alone, numbers shown as one value on one input        (numeric task sets only)
  onehot_alone    as fixed_alone, numbers shown as one input for each value      (numeric task sets only)
  related_first   as fixed_alone, but the related tasks A are taught first, one after another, then the target
  together        as fixed_alone, A tasks and the target taught together in one training
  aux_true        OWN WAY: as fixed_alone, plus a second output asked for the true inner quantity (a+b+c, the bracket's value...) while the target is taught
  fixedwd_alone   as fixed_alone with weight decay 0.01 (a pull of every first-layer weight toward zero), no growth
  small_alone     a small fixed network of 8 hidden neurons, target alone
  grown_related   grown from one neuron with weight decay, related tasks first
  control_shuffled_related  CONTROL (thrown-away network): related_first, but the answers of the A tasks are shuffled (false answers); the target is taught true
"""
from __future__ import annotations
import sys, os, json, copy, time
import numpy as np, torch
import ql

WAYS = {
    "fixed_alone": dict(design="fixed", coding="ordered", mode="alone"),
    "grown_alone": dict(design="grown", coding="ordered", mode="alone"),
    "fixedwd_alone": dict(design="fixedwd", coding="ordered", mode="alone"),
    "small_alone": dict(design="fixed8", coding="ordered", mode="alone"),
    "scalar_alone": dict(design="fixed", coding="scalar", mode="alone"),
    "onehot_alone": dict(design="fixed", coding="onehot", mode="alone"),
    "related_first": dict(design="fixed", coding="ordered", mode="related"),
    "together": dict(design="fixed", coding="ordered", mode="together"),
    "aux_true": dict(design="fixed", coding="ordered", mode="aux"),
    "grown_related": dict(design="grown", coding="ordered", mode="related"),
    "control_shuffled_related": dict(design="fixed", coding="ordered", mode="shuffled"),
    "control_grown_shuffled_related": dict(design="grown", coding="ordered", mode="shuffled"),   # added after q02 started, for q05: the capacity control
}
NUMERIC = {"arith", "bracket"}
LR = {"fixed": 0.003, "fixedwd": 0.003, "fixed8": 0.003, "grown": 0.03}
WD = {"fixed": 0.0, "fixedwd": 0.01, "fixed8": 0.0, "grown": 0.003}
WAIT = {"fixed": 150, "fixedwd": 150, "fixed8": 150, "grown": 60}
CAP = {"fixed": (4000, 3000, 3000), "fixedwd": (4000, 3000, 3000), "fixed8": (6000, 5000, 5000), "grown": (6000, 5000, 5000)}   # target, new task, related task


def applicable(setname, way):
    if way in ("scalar_alone", "onehot_alone"): return setname in NUMERIC
    return True


WAYLIST = ["fixed_alone", "grown_alone", "fixedwd_alone", "small_alone", "scalar_alone", "onehot_alone", "related_first", "together", "aux_true", "grown_related", "control_shuffled_related"]
_scratch = {}


def scratch_E(setname, coding, design, seed, b, world):
    """Exposures to learn task b from a network of this design taught nothing (cached; used for forward help)."""
    key = (setname, coding, design, seed, b)
    if key not in _scratch:
        net = ql.new_net(world, design, seed)
        r = ql.train(net, world, [b], design, CAP[design][1], lr=LR[design], wd=WD[design], wait=WAIT[design])
        _scratch[key] = r
    return _scratch[key]


def run_cell(setname, way, seed, quick=False, want_net=False):
    cfg = WAYS[way]
    design, coding, mode = cfg["design"], cfg["coding"], cfg["mode"]
    world = ql.World(setname, coding, seed)
    S = world.S
    T, A, Bs, Bo = S["T"], S["A"], S["Bsame"], S["Bother"]
    lr, wd = LR[design], WD[design]
    aux = None
    Va = 0
    if mode == "aux":
        cols = world.wquantity()
        Va = int(max(c.max() for c in cols)) + 1
        aux = {T: torch.tensor(cols[0], dtype=torch.long)}
    net = ql.new_net(world, design, seed, Va)
    fresh = copy.deepcopy(net)
    t0 = time.time()
    out = dict(set=setname, way=way, seed=seed)
    compute = 0
    E_A = 0
    if mode in ("related", "shuffled"):
        for a in A:
            r = ql.train(net, world, [a], design, CAP[design][2], lr=lr, wd=wd, wait=WAIT[design], shuffle_seed=(seed * 31 + 5 if mode == "shuffled" else None))
            E_A += r["steps"]; compute += r["compute"]
            out["A_learned_" + a] = r["learned"]
    # head start of the target before it is shown, and the world-model score right after the preparation
    out["Z_T"] = ql.head_start(net, fresh, world, T)
    if mode in ("related", "shuffled"):
        M_a, M0_a, Mx_a = ql.world_model_score(net, world, seed, fresh)
        out["M_after_A"], out["Mx_after_A"] = M_a, Mx_a
    if mode == "together":
        r = ql.train(net, world, A + [T], design, CAP[design][0], lr=lr, wd=wd, wait=WAIT[design])
        E_T, E_total = r["steps"], r["steps"]
    else:
        probe = {}
        r = ql.train(net, world, [T], design, CAP[design][0], lr=lr, wd=wd, wait=WAIT[design], aux=aux, probe=probe)
        if probe.get("done"):
            out["M_mid"] = ql.world_model_score(probe["net"], world, seed, fresh)[2]
            out["G_mid"] = ql.held_back_accuracy(probe["net"], world, T)
            out["E_mid"] = probe["step"]
        E_T, E_total = r["steps"], E_A + r["steps"]
    compute += r["compute"]
    out.update(E_T=E_T, E_A=E_A, E_total=E_total, learned_T=r["learned"], compute=compute,
               questions_shown=r["n_questions"], n_live=net.nalive())
    out["G_T"] = ql.held_back_accuracy(net, world, T)
    out["common_T"] = ql.commonest_share(world, T)
    out["memorised_T"] = bool(r["learned"] and out["G_T"] <= out["common_T"] + 0.1)
    out["M"], out["M0"], out["Mx"] = ql.world_model_score(net, world, seed, fresh)
    out["PR"] = ql.participation_ratio(net, world)
    out["wnorm"] = float((net.W1 ** 2 * net.alive).sum() ** 0.5)
    # forward help on new tasks
    Hs = {}; Zs = {}; Epay = {}
    state = copy.deepcopy(net)
    for b in Bs + Bo:
        n2 = copy.deepcopy(state)
        Zs[b] = ql.head_start(state, fresh, world, b)
        r2 = ql.train(n2, world, [b], design, CAP[design][1], lr=lr, wd=wd, wait=WAIT[design])
        sc = scratch_E(setname, coding, design, seed, b, world)
        Hs[b] = ql.forward_help(r2["steps"], sc["steps"])
        Epay[b] = (E_total + r2["steps"]) < sc["steps"]
        out[f"E_{b}"] = r2["steps"]; out[f"Escratch_{b}"] = sc["steps"]
    out["H"] = Hs; out["Z"] = Zs; out["pays"] = Epay
    out["H_same"] = ql.breadth([Hs[b] for b in Bs]); out["H_other"] = ql.breadth([Hs[b] for b in Bo])
    out["breadth"] = ql.breadth(list(Hs.values()))
    out["Z_mean"] = ql.breadth(list(Zs.values()))
    # the target alone, from nothing, in this design (for help to the target itself)
    sc = scratch_E(setname, coding, design, seed, T, world)
    out["E_T_scratch"] = sc["steps"]
    out["H_T"] = ql.forward_help(E_T if mode != "together" else E_total, sc["steps"])
    # durability: teach the later tasks (the other-skill ones) one after another, no practice of T
    n3 = copy.deepcopy(net)
    for b in Bo:
        ql.train(n3, world, [b], design, CAP[design][1], lr=lr, wd=wd, wait=WAIT[design])
    out["D"] = ql.durability(n3, world, T)
    out["G_T_after_L"] = ql.held_back_accuracy(n3, world, T)
    r3 = ql.train(n3, world, [T], design, CAP[design][0], lr=lr, wd=wd, wait=WAIT[design])
    out["E_again"] = r3["steps"]
    out["R"] = ql.relearning_saving(E_T if mode != "together" else E_total, r3["steps"])
    out["secs"] = time.time() - t0
    if want_net: return out, net, world, fresh
    return out


if __name__ == "__main__":
    s, w, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    print(json.dumps(run_cell(s, w, seed), indent=1, default=float))
