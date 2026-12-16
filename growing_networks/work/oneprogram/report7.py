import sys, json, statistics as st
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
H = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram"
arms = {}; info = {}
for w in ("brackets", "ladder", "chain"):
    R = json.load(open(f"{H}/rows7_{w}.json")); ks = sorted(R)
    for a in ("full", "no_practice_newonly", "never_share_newonly"):
        dur = []
        for k in ks:
            f = R[k][a]; order = [l["task"] for l in f["log"] if l["ok"]]
            early = order[:-1]
            dur.append(st.mean(f["final"][n] for n in early) if early else 1.0)
        arms.setdefault(a, {})[w + "_durability"] = dur
        arms[a][w + "_all_right"] = [float(R[k][a]["all_ok"]) for k in ks]
    # sharing decisions and slips in the full arm
    share = {}; slips = {}; ratio = {}
    for k in ks:
        for l in R[k]["full"]["log"]:
            share.setdefault(l["task"], []).append(int(l["shared"])); slips.setdefault(l["task"], []).append(l.get("slips", 0))
            if "probe_loss" in l and l["const_loss"] > 0: ratio.setdefault(l["task"], []).append(l["probe_loss"] / l["const_loss"])
    info[w] = {n: dict(shared_runs=sum(share[n]), slips_median=st.median(slips[n]), probe_over_const_median=round(st.median(ratio[n]), 2) if n in ratio else None) for n in share}
    arms["full"][w + "_shared_tasks"] = [sum(int(l["shared"]) for l in R[k]["full"]["log"]) for k in ks]
    arms["full"][w + "_slips"] = [sum(l.get("slips", 0) for l in R[k]["full"]["log"]) for k in ks]
for a, d in arms.items(): print(a, {k: (round(st.median(v), 3), round(min(v), 3), round(max(v), 3)) for k, v in d.items()})
for w, d in info.items(): print(w, d)
json.dump(dict(arms=arms, per_task=info), open(f"{H}/results7.json", "w"), indent=0)
if "--post" in sys.argv:
    e = protocol.report("op007-sharing-and-durability", {"arms": arms}, notes="durability = mean final accuracy over the tasks learned before the last one taught; rows7_*.json, results7.json", agent="oneprogram"); print(e["verdict"], e["judge"])
