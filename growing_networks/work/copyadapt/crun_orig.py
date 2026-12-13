"""run_main.py FAM N [seeds=200..209] [rules=fresh,a,b,c,open] [tag=main] [hp json]
One family at one number of tasks: for each seed, the separate baselines (S1 = same code, one hidden layer, size and step
size tuned per task on seeds 100-103, only the final run charged; S7 = round seven's tuned two-layer separate networks,
where tuned) and the learner rules. Rows go to cache/rows_<tag>_<fam>_<n>.json, one seed at a time (resumable)."""
import sys
from dh import *

HP_CHOSEN = json.load(open(HERE / "hp_chosen.json")) if (HERE / "hp_chosen.json").exists() else {}


def s7_available(famname, n): return famname == "ops" or (famname == "nested" and n <= 4) or (famname == "mixed" and n in (4, 8))


def shared_cfg(famname, n):
    """Round seven's tuned shared network for the same family (read-only copy in ucache), or None."""
    name = {("ops", 2): "c_ops_2_easy_hard", ("ops", 4): "c_ops_4_easy_hard", ("ops", 8): "c_ops_8_easy_hard", ("ops", 16): "c_ops_16_easy_hard",
            ("nested", 2): "a_brackets_2_easy_hard", ("nested", 4): "a_brackets_4_easy_hard", ("mixed", 4): "d_skills_4_easy_hard",
            ("mixed", 8): "d_mixed_8_mixed"}.get((famname, n))
    f = UC / f"sh_{name}.json" if name else None
    return jload(f) if f and f.exists() else None


def one(famname, n, seed, rules, hp, with_shared=True):
    tasks = order_easy_s1(famname, fam(famname, n)); row = dict(order=[t["name"] for t in tasks])
    s1 = separate1(tasks, seed); row["s1"] = dict(compute=s1["compute"], ok=s1["ok"], memory=s1["memory"], per_question=s1["per_question"])
    if s7_available(famname, n):
        s7 = separate(famname, tasks, seed); row["s7"] = dict(compute=s7["compute"], ok=s7["ok"], memory=s7["memory"], per_question=s7["per_question"])
    cfg = shared_cfg(famname, n) if with_shared else None
    if cfg:                                  # round seven's learner, its own order (easy to hard by round-seven separate cost), same ledger
        o7 = order_easy(famname, fam(famname, n)) if famname == "ops" else tasks
        if famname == "mixed" and n == 4: o7 = [skills_ext()[k] for k in ["R_add", "L_xor_and_or", "B2", "R_max"]]
        r = teach_sequence(o7, cfg["N"], seed, lr=cfg["lr"], keep_net=True); C = r["net"].connections(); del r["net"]
        row["shared"] = dict(compute=r["compute"], all_ok=r["all_ok"], N=cfg["N"], memory=C, per_question={t["name"]: C for t in tasks})
    for rule in rules:
        t0 = time.time(); r = learn(tasks, rule, seed, dict(HP_CHOSEN.get("all", {}), **HP_CHOSEN.get(rule, {}), **hp))
        r["seconds"] = time.time() - t0; row[rule] = r
    return row


def order_easy_s1(famname, tasks):
    if famname in ("nested", "chain", "mixed"): return list(tasks)
    return sorted(tasks, key=lambda t: s1_cfg(t)["med"] or 1e18)


if __name__ == "__main__":
    famname, n = sys.argv[1], int(sys.argv[2]); seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else ",".join(map(str, range(200, 210)))).split(",")]
    rules = (sys.argv[4] if len(sys.argv) > 4 else "fresh,a,b,c,open").split(","); tag = sys.argv[5] if len(sys.argv) > 5 else "main"
    hp = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    f = CACHE / f"rows_{tag}_{famname}_{n}.json"; rows = jload(f)
    for s in seeds:
        if str(s) in rows and all(r in rows[str(s)] for r in rules): continue
        cur = rows.get(str(s), {}); new = one(famname, n, s, [r for r in rules if r not in cur], hp, with_shared=("shared" not in cur))
        cur.update(new); rows[str(s)] = cur; jsave(f, rows)
        sp = cur["s1"]["compute"]
        print(famname, n, s, "s1", f"{sp:.2e}", " ".join(f"{r}:{cur[r]['compute']/sp:.2f}{'' if cur[r]['all_ok'] else '!'}" for r in rules + ["shared"] if r in cur and "compute" in cur[r]), flush=True)
