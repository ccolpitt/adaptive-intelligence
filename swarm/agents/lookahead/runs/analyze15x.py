"""Tables for exp-152, exp-154 and exp-153 from the jsonl files (run from anywhere)."""
import json, statistics as st, collections
R = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs"


def rows(f):
    try:
        return [json.loads(l) for l in open(f"{R}/{f}")]
    except FileNotFoundError:
        return []


def med(xs): return statistics_median(xs)


def statistics_median(xs): return st.median(xs) if xs else None


def fmt(x): return "-" if x is None else f"{x:.3f}"


print("== exp-152 (from-scratch nets distilled from the 12-ply teacher; 2 seeds: 13530, 13531) and exp-154 (3 seeds)")
cells = collections.defaultdict(list)
for r in rows("exp152.jsonl") + rows("exp154.jsonl"):
    cells[(r["ch"], r["N_champ"], r["wm"])].append(r)
print("ch  N_champ  wm  weights  runs | held-champ top1 | held-rand top1 | vs C8 share | vs C12 share | seconds")
for k in sorted(cells):
    rs = cells[k]
    print(k[0], k[1], k[2], rs[0]["weights"], len(rs), "|",
          fmt(med([r["held_champ"]["top1"] for r in rs])), "|", fmt(med([r["held_rand"]["top1"] for r in rs])), "|",
          fmt(med([r["vs_C8"]["share"] for r in rs])), "[" + ",".join(fmt(r["vs_C8"]["share"]) for r in rs) + "] |",
          fmt(med([r["vs_C12"]["share"] for r in rs])), "|", med([r["train_seconds"] for r in rs]))
print()
print("== exp-153 (champion fine-tuned on 12-ply teacher labels, then DAgger rounds)")
for r in rows("exp153.jsonl"):
    print(r["seed"], r["tag"], "positions", r.get("train_positions"), "| held-champ top1", fmt(r["held_champ"]["top1"]),
          "win_found", fmt(r["held_champ"]["win_found"]), "loss_avoided", fmt(r["held_champ"]["loss_avoided"]),
          "| held-rand top1", fmt(r["held_rand"]["top1"]), "|",
          " ".join(f"{k}={r[k]['share']:.3f}({r[k]['wdl'][0]}-{r[k]['wdl'][1]}-{r[k]['wdl'][2]})" for k in ("vs_C6", "vs_C8", "vs_C10", "vs_C12")),
          "| s", r.get("elapsed"))
