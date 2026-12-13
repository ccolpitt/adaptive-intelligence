"""h004: join to number and seeing. One network names the count from the number 3 (as a 7-node code), 3 beeps and 3 lines.
   Does the mean hidden pattern of a count in one channel pick out the same count in another? (round seven, seeing channels: 36 to 49%, chance 14%)
   Run: cd growing_networks/work/hearing, then taskset -c 5 ../../../.venv/bin/python h004_join.py
   Uses the picture code of round seven (.worktrees/perception/perception/counting.py), imported unchanged."""
import numpy as np, time, sys
from common import *
from sounds import *

sys.path.insert(0, str(ROOT / ".worktrees" / "perception"))
from perception.counting import make_set, LocalBody  # noqa: E402

EID = "h004-join-number-beeps-lines"
CH = ["number", "beeps", "lines"]
STEPS = 1200
BS = 48


class Enc(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "number":
            self.f = nn.Linear(7, 16)
        elif kind == "beeps":
            self.body = Conv1(16)
        else:
            self.body = LocalBody(16)

    def forward(self, x):
        return F.relu(self.f(x)) if self.kind == "number" else self.body(x)


class Net(nn.Module):
    def __init__(self, nout, share=None):
        super().__init__()
        self.enc = nn.ModuleDict({c: Enc(c) for c in CH})
        self.sh = share or nn.ModuleDict({"h1": nn.Linear(16, 64), "h2": nn.Linear(64, 64), "out": nn.Linear(64, nout)})

    def forward(self, c, x, acts=False):
        e = self.enc[c](x); h1 = F.relu(self.sh["h1"](e)); h2 = F.relu(self.sh["h2"](h1)); o = self.sh["out"](h2)
        return (o, dict(enc=e, h1=h1, h2=h2)) if acts else o


def train(nets, tr, seed, scalar):
    uniq = list({id(n): n for n in nets.values()}.values())
    params = [p for n in uniq for p in n.parameters()]
    opt = torch.optim.Adam(params, lr=3e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=STEPS)
    g = np.random.default_rng(seed)
    for n in uniq:
        n.train()
    for s in range(STEPS):
        loss = 0
        for c in CH:
            if c == "number":
                v = g.integers(1, 8, BS); x = torch.from_numpy(therm(v))
            else:
                X, cnt = tr[c]; idx = g.choice(len(X), BS, replace=False); x = torch.from_numpy(X[idx]); v = cnt[idx]
            o = nets[c](c, x)
            loss = loss + (F.mse_loss(o.squeeze(-1), torch.from_numpy(v.astype(np.float32))) if scalar
                           else F.binary_cross_entropy_with_logits(o, torch.from_numpy(therm(v))))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    for n in uniq:
        n.eval()


def analyse(nets, te, scalar):
    res = {l: {} for l in ("enc", "h1", "h2")}; acc = {}
    with torch.no_grad():
        for c in CH:
            if c == "number":
                v = np.repeat(np.arange(1, 8), 100); x = torch.from_numpy(therm(v))
            else:
                X, v = te[c]; x = torch.from_numpy(X)
            o, a = nets[c](c, x, acts=True)
            pr = np.clip(np.rint(o.squeeze(-1).numpy()), 0, 9) if scalar else (o.numpy() > 0).sum(1)
            acc[c] = float((pr == v).mean())
            for l in res:
                res[l][c] = (v, a[l].numpy())
    out = {}
    for l, per in res.items():
        P = {}
        for c in CH:
            M = np.stack([per[c][1][per[c][0] == n].mean(0) for n in range(1, 8)])
            P[c] = M - M.mean(0, keepdims=True)
        ret = {}
        for ci in CH:
            for cj in CH:
                if ci == cj:
                    continue
                A, B = P[ci], P[cj]
                cos = (A @ B.T) / (np.linalg.norm(A, axis=1)[:, None] * np.linalg.norm(B, axis=1)[None] + 1e-9)
                ret[f"{ci}>{cj}"] = float((cos.argmax(1) == np.arange(7)).mean())
        out[l] = dict(retrieval=float(np.mean(list(ret.values()))),
                      beeps_number=float(np.mean([ret["beeps>number"], ret["number>beeps"]])),
                      beeps_lines=float(np.mean([ret["beeps>lines"], ret["lines>beeps"]])),
                      lines_number=float(np.mean([ret["lines>number"], ret["number>lines"]])))
    return out, acc


def main():
    args = cli([8001, 8002, 8003, 8004])
    pred = {"all": [
        {"measure": "acc_number", "arm": "joint_one", "is": ">=", "value": 0.95},
        {"measure": "acc_beeps", "arm": "joint_one", "is": ">=", "value": 0.9},
        {"measure": "acc_lines", "arm": "joint_one", "is": ">=", "value": 0.8},
        {"measure": "ret_h2", "arm": "joint_one", "is": ">=", "value": 0.30},
        {"measure": "ret_h2", "arm": "joint_one", "is": ">", "than_arm": "separate_one", "times": 1.0},
        {"measure": "ret_h2_beeps_number", "arm": "joint_one", "is": ">=", "value": 0.30}]}
    register(args, dict(id=EID, question="Does counting beeps join the number and seeing channels: after one network is trained to name the count from the number, from beeps and from lines, does a count's hidden pattern in one channel pick out the same count in another?",
        hypothesis="In round seven four channels with one number as the answer gave 36% retrieval in the second shared layer (chance 14%). Three channels, with beeps in place of dots and digits, will also give at least 30% in the one-number arm and well above separate networks (whose layers are unrelated, so about 14%), including between beeps and the number; each channel names its count at least 90% (lines 80%).",
        prediction=pred, arms={"joint_one": "three encoders (number: 7-node code; beeps: convolution over time; lines: round-seven local picture body) into shared 64-ReLU H1, 64-ReLU H2 and one number output", "joint_seven": "same, seven yes/no outputs", "separate_one": "control: three whole networks, none shared, one number output each"},
        tasks=["name_count_from_number", "name_count_from_beeps", "name_count_from_lines"], seeds=args.seeds, budget={"steps": STEPS, "batch_per_channel": BS, "pictures_and_clips_per_channel": 2000},
        command="cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h004_join.py"), "h004_join.py")
    arms = {"joint_one": (True, True), "joint_seven": (False, True), "separate_one": (True, False)}
    R = {"arms": {a: {} for a in arms}}
    t0 = time.time()
    for seed in args.seeds:
        rng = np.random.default_rng(seed * 17 + 1)
        Xb, cb = count_data(2000, rng); Xl, cl, _ = make_set(2000, rng, shapes=("line",))
        tr = {"beeps": (Xb, cb), "lines": (Xl, cl)}
        Xb2, cb2 = count_data(700, rng); Xl2, cl2, _ = make_set(700, rng, shapes=("line",))
        te = {"beeps": (Xb2, cb2), "lines": (Xl2, cl2)}
        for arm, (scalar, joint) in arms.items():
            setup(seed)
            nout = 1 if scalar else 7
            if joint:
                net = Net(nout); nets = {c: net for c in CH}
            else:
                nets = {c: Net(nout) for c in CH}
            train(nets, tr, seed, scalar)
            an, acc = analyse(nets, te, scalar)
            A = R["arms"][arm]
            for c in CH:
                A.setdefault(f"acc_{c}", []).append(acc[c])
            for l in an:
                for k, v in an[l].items():
                    A.setdefault(f"ret_{l}" if k == "retrieval" else f"ret_{l}_{k}", []).append(v)
            print(seed, arm, {c: round(acc[c], 3) for c in CH}, {l: round(an[l]["retrieval"], 3) for l in an}, round(time.time() - t0), flush=True)
    R["chance_retrieval"] = 1 / 7
    finish(args, EID, R, "acc = share of unseen clips or pictures per channel named exactly (700 per sensory channel, 100 per count for the number); ret_h2 = share of 6 ordered channel pairs x 7 counts where the count's centred mean pattern in the second shared layer best matches (cosine) the same count's pattern in the other channel; chance 1/7=14%; 4 runs (8001-8004)")


main()
