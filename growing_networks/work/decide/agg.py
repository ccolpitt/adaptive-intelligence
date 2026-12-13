"""agg.py [tag]: table of medians over seeds from cache/rows_<tag>_*.json."""
import sys, glob, re
from dh import *

tag = sys.argv[1] if len(sys.argv) > 1 else "main"
ORDER = {"ops": 0, "nested": 1, "skills": 2, "mixed": 3}


def stats(rows, rule, base):
    seeds = [s for s in rows if rule in rows[s] and base in rows[s]]
    if not seeds: return None
    r = np.array([rows[s][rule]["compute"] / rows[s][base]["compute"] for s in seeds])
    ok = sum(rows[s][rule].get("all_ok", rows[s][rule].get("ok")) for s in seeds)
    out = dict(n=len(seeds), med=float(np.median(r)), lo=float(r.min()), hi=float(r.max()), below1=int((r < 1).sum()), ok=ok)
    if "compute_nc" in rows[seeds[0]][rule]:
        out["nc"] = float(np.median([rows[s][rule]["compute_nc"] / rows[s][base]["compute"] for s in seeds]))
        pq = [np.mean(list(rows[s][rule]["per_question"].values())) / np.mean(list(rows[s][base]["per_question"].values())) for s in seeds]
        mem = [rows[s][rule]["memory"] / rows[s][base]["memory"] for s in seeds]
        out["pq"] = float(np.median(pq)); out["mem"] = float(np.median(mem))
        out["reuse"] = float(np.median([np.mean([st["n_read"] for st in rows[s][rule]["stages"][1:]] or [0]) for s in seeds]))
        out["new"] = float(np.median([np.mean([st["n_new"] for st in rows[s][rule]["stages"]]) for s in seeds]))
    elif "memory" in rows[seeds[0]][rule]:
        pq = [np.mean(list(rows[s][rule]["per_question"].values())) / np.mean(list(rows[s][base]["per_question"].values())) for s in seeds]
        out["pq"] = float(np.median(pq)); out["mem"] = float(np.median([rows[s][rule]["memory"] / rows[s][base]["memory"] for s in seeds]))
    return out


def main():
    files = sorted(glob.glob(str(CACHE / f"rows_{tag}_*.json")))
    tab = []
    for f in files:
        m = re.match(rf"rows_{tag}_(\w+?)_(\d+)\.json", Path(f).name); fm, n = m.group(1), int(m.group(2)); rows = jload(f)
        for rule in ["fresh_w", "fresh", "a", "a2", "b", "bcap", "b0", "c", "open", "shared", "s7"]:
            for base in ["s1", "s7"]:
                if rule == base or (rule == "s7" and base == "s7"): continue
                st = stats(rows, rule, base)
                if st: tab.append((ORDER.get(fm, 9), fm, n, rule, base, st))
    tab.sort(key=lambda r: (r[0], r[2], r[3], r[4]))
    print("family  tasks rule   vs   seeds  median (range)  below1  allright | no-cache | per-question | memory | reused/new per task")
    for _, fm, n, rule, base, s in tab:
        print(f"{fm:7s} {n:3d}  {rule:6s} {base:3s} {s['n']:3d}  {s['med']:6.2f} ({s['lo']:.2f}-{s['hi']:.2f})  {s['below1']:2d}/{s['n']}  {s['ok']:2d}/{s['n']}"
              + (f" | nc {s['nc']:.2f}" if "nc" in s else " |") + (f" | pq {s['pq']:.2f} mem {s['mem']:.2f}" if "pq" in s else "")
              + (f" | reuse {s['reuse']:.1f} new {s['new']:.1f}" if "reuse" in s else ""))


if __name__ == "__main__": main()
