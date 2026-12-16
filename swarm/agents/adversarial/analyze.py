import json, glob, statistics as st, sys, math
R="/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/adversarial/runs/"
def med(v):
    v=[math.inf if x is None else x for x in v]
    if not v: return "-"
    m=st.median(v); return "never" if math.isinf(m) else (f"{m:.0f}" if m>5 else f"{m:.3f}")
def rng(v):
    v=[x for x in v if x is not None]
    return f"{min(v):.3g}-{max(v):.3g}" if v else "-"
def load(d): return [json.load(open(f)) for f in sorted(glob.glob(R+d+"/*.json"))]
print("== exp-160 ==")
rs=load("exp160")
for m in ["alone","fixed","spaced","rr","chooser"]:
    x=[r for r in rs if r["mode"]==m]
    if not x: continue
    ag=[r["all_games"] for r in x]
    print(m,"runs",len(x),"games all four at 0.90:",med(ag),"per run",ag,"never",sum(a is None for a in ag))
    if m!="alone":
        print("   total games used",[r["total_games"] for r in x],"revisit blocks",[r["revisits"] for r in x])
        print("   final scores",[{k[:5]:round(v,2) for k,v in r["final_scores"].items()} for r in x])
        print("   max fall",[round(r["max_fall"],3) for r in x],"work",[None if r["all_work"] is None else f"{r['all_work']:.2e}" for r in x])
    else:
        print("   work",[None if r["all_work"] is None else f"{r['all_work']:.2e}" for r in x])
print("== exp-161 ==")
rs=load("exp161")
for a in ["A","P0","P1","P2","P3"]:
    x=[r for r in rs if r["arm"]==a]
    if not x: continue
    print(a,"runs",len(x),"part exposures",[r["parts_exposures"] for r in x],"heldback",[[round(h,2) for h in r["parts"]["heldback"]] if "parts" in r else None for r in x])
    print("   score before game",[round(r["score_before_game"],3) for r in x],"game rows to 0.90",[r["game_rows"] for r in x],"parts+game",[r["part_plus_game"] for r in x])
print("== exp-162 ==")
rs=load("exp162")
for g in ["ttt","d43k3"]:
  print(g)
  for rule in ["base","epsdown","endfirst","pool","opening"]:
    x=[r for r in rs if r["game"]==g and r["rule"]==rule]
    if not x: continue
    g9=[r["A"]["cross"].get("0.9") for r in x]
    f=lambda k:statistics_mean([r["A"][k] for r in x])
    print(f" {rule:9s} n={len(x)} games to 0.90 {med(g9)} {g9} | vs perfect (pts, 0.5=perfect draw) first {st.mean(r['A']['vs_perfect_first'] for r in x):.2f} second {st.mean(r['A']['vs_perfect_second'] for r in x):.2f} | exact after 2nd game {st.mean(r['A']['first_after_second'] for r in x):.3f} (own final {st.mean(r['A']['final'] for r in x):.3f}) | B held-out openings first/second {st.mean(r['B']['held_first'] for r in x):.2f}/{st.mean(r['B']['held_second'] for r in x):.2f} trained {st.mean(r['B']['allowed_first'] for r in x):.2f}/{st.mean(r['B']['allowed_second'] for r in x):.2f} exact {st.mean(r['B']['exact'] for r in x):.3f}")
print("== exp-163 ==")
rs=load("exp163")
for rule in ["base","opening","pool","openpool"]:
    x=[r for r in rs if r["rule"]==rule]
    g9=[r["A"]["cross"].get("0.9") for r in x]
    print(f" {rule:9s} n={len(x)} games to 0.90 {med(g9)} {g9} | vs perfect first {st.mean(r['A']['vs_perfect_first'] for r in x):.2f} second {st.mean(r['A']['vs_perfect_second'] for r in x):.2f} | exact after 2nd game {st.mean(r['A']['first_after_second'] for r in x):.3f} (own final {st.mean(r['A']['final'] for r in x):.3f}) | B held first/second {st.mean(r['B']['held_first'] for r in x):.2f}/{st.mean(r['B']['held_second'] for r in x):.2f} trained {st.mean(r['B']['allowed_first'] for r in x):.2f}/{st.mean(r['B']['allowed_second'] for r in x):.2f} exact {st.mean(r['B']['exact'] for r in x):.3f}")
