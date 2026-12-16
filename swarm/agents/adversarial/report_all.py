import sys, json, glob
sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence")
from swarm.protocol import report
R="/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/adversarial/runs/"
L=lambda d:[json.load(open(f)) for f in sorted(glob.glob(R+d+"/*.json"))]
r=L("exp160"); arms={}
for m in ["alone","fixed","spaced","rr","chooser"]:
    arms[m]={"all_games":[x["all_games"] for x in r if x["mode"]==m]}
e=report("exp-160",{"arms":arms},notes="never reached = None (counts as infinite). chooser: 3 seeds (13600-13602); others 4. See swarm/agents/adversarial/handoff.md",agent="adversarial"); print(e["verdict"],e["judge"])
r=L("exp161"); arms={}
for a in ["A","P0","P1","P2","P3"]:
    x=[y for y in r if y["arm"]==a]
    arms[a]={"parts_exposures":[y["parts_exposures"] for y in x],"part_plus_game":[y["part_plus_game"] for y in x]}
e=report("exp-161",{"arms":arms},notes="no variant reached 0.95 on both parts in 150,000 showings",agent="adversarial"); print(e["verdict"],e["judge"])
r=L("exp162"); arms={}
for a in ["base","epsdown","endfirst","pool","opening"]:
    x=[y for y in r if y["rule"]==a]
    arms[a]={"games_to_090":[y["A"]["cross"].get("0.9") for y in x],"held_points":[(y["B"]["held_first"]+y["B"]["held_second"])/2 for y in x]}
e=report("exp-162",{"arms":arms},notes="8 runs per arm = 2 games x 4 seeds; never reached 0.90 in 6000 games = None",agent="adversarial"); print(e["verdict"],e["judge"])
r=L("exp163"); arms={}
for a in ["base","pool","opening","openpool"]:
    x=[y for y in r if y["rule"]==a]
    arms[a]={"games_to_090":[y["A"]["cross"].get("0.9") for y in x],"held_points":[(y["B"]["held_first"]+y["B"]["held_second"])/2 for y in x]}
e=report("exp-163",{"arms":arms},notes="6 seeds per arm; never reached 0.90 in 12000 games = None",agent="adversarial"); print(e["verdict"],e["judge"])
