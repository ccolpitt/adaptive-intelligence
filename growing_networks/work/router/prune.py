"""Prune-retrain: close the least useful open gates of every task, fine-tune until all tasks are right again, repeat."""
import torch
from rlib import *
from runs import record


def importance(net, t):
    with torch.no_grad():
        pre = X @ net.W1 + net.b1 + (net.G[t] if net.use_G else 0.0)
        a = torch.tanh(pre) if net.act == "tanh" else torch.relu(pre)
        return (a * net.v).abs().mean(0)


def prune_retrain(net, Y, frac=0.15, ft_steps=600, lr=0.02, min_open=1, max_rounds=60, verbose=False):
    """Returns compute spent. A failed round is restored (weights and gates) and the share closed per round is halved."""
    comp = 0.0
    K = net.K
    k_scale = frac
    for rnd in range(max_rounds):
        saved = ([p_.detach().clone() for p_ in net.params_w], net.hard.clone())
        old_hard = net.hard.clone()
        for t in range(K):
            op = int(net.hard[t].sum())
            k = max(1, int(round(k_scale * op)))
            if op - k < min_open:
                continue
            imp = importance(net, t)
            idx = [int(h) for h in torch.argsort(imp) if bool(net.hard[t, h])][:k]
            net.hard[t, idx] = False
        if bool((net.hard == old_hard).all()):
            break
        o = train_shared(net, Y, lr=lr, max_steps=ft_steps, fix_hard=True, warm=0)
        comp += o["compute"]
        if verbose:
            print("  round", rnd, "frac %.3f" % k_scale, "open %.2f" % float(net.hard.sum(1).float().mean()), "ok", o["done"], flush=True)
        if not o["done"]:
            with torch.no_grad():
                for p_, s_ in zip(net.params_w, saved[0]):
                    p_.copy_(s_)
            net.hard = saved[1]
            k_scale /= 2
            if k_scale < 0.01:
                break
    return comp


def run_prune(Y, skill, H, act, seed, lr=0.03, max_steps=8000, useG=True, frac=0.15, ft_steps=600, ft_lr=0.02, verbose=False):
    K = Y.shape[0]
    net = Shared(K, H, act, seed, use_G=useG)
    net.hard = torch.ones(K, H, dtype=torch.bool)
    o = train_shared(net, Y, lr=lr, max_steps=max_steps, fix_hard=True)
    comp = o["compute"]
    if o["done"]:
        comp += prune_retrain(net, Y, frac=frac, ft_steps=ft_steps, lr=ft_lr, verbose=verbose)
    return net, record(net, Y, skill, comp, o["steps"])
