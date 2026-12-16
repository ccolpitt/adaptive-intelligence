import json, numpy as np
D="/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/exp142/"
N=["ttt","d43k3","d44k3","d44k4"]
for s in (12610,12611,12612,12613):
    a=json.load(open(f"{D}alone-s{s}.json"))
    aw=[a["games"][n]["cross"].get("0.9",[None,None,None])[2] for n in N]
    aw_sum=None if None in aw else sum(aw)
    ar=a["rows_0.9"]
    c=json.load(open(f"{D}chooser090-s{s}.json")); f=json.load(open(f"{D}fixed090-s{s}.json"))
    # fixed order: work until last stage ended
    print(s,"alone work to 0.90 (sum, all four reached):",aw_sum,"| fixed work",f["work"],"games",f["total_games"],"| chooser work",c["work"],"ok" if c["games_all_four"] else "not reached","games",c["total_games"],
          "| ratio fixed/alone",None if not aw_sum else round(f["work"]/aw_sum,2),"chooser/alone",None if not aw_sum else round(c["work"]/aw_sum,2))
