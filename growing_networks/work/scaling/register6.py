import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(agent="scaling", representation="as sc001; ladder: ladder16's binary-number ladder with its own ledger", components={}, tasks=["d_skills 4 tasks (R_add, L_xor_and_or, B2, R_max)", "the 16-task ladder"],
    budget={"max_steps_per_stage": 4000, "core": "1"}, source="sc005, finding L4, ladder16 handoff", seeds=list(range(650, 660)), id="sc006-does-it-carry-over",
    question="Does fixed-size pooled replay with rotating partial tests (the best recipe so far on different operations) also lower the bill on four different skills and on the whole 16-task ladder, where the figure to beat is 0.85 of separate networks?",
    hypothesis="Pooled replay prevents slips in general, so the recipe lowers the ratio to separate networks on the four skills (by at least 20 percent) and on the ladder (below the baseline's median ratio), with every task still right.",
    prediction={"all": [
        {"measure": "ratio", "arm": "skills_h_pool256_k4_q25", "is": "<", "than_arm": "skills_base", "times": 0.8},
        {"measure": "ratio", "arm": "ladder_pool256_k", "is": "<", "than_arm": "ladder_base", "times": 1.0},
        {"measure": "all_right", "arm": "ladder_pool256_k", "is": ">=", "value": 0.9, "stat": "mean"}]},
    arms={"skills_base": "d_skills 4 tasks, unrelated's recipe", "skills_h_pool256_k4_q25": "own answer nodes, pool 256, rotating partial tests",
          "ladder_base": "ladder16 headline (64 neurons, one layer, lessons on slipped tasks)", "ladder_pool256_k": "each step the new task plus 256 random old questions; tests of 4 old tasks at a time; ladder_all: lessons on all old tasks every step"},
    command="cd growing_networks/work/scaling && sh chain_g.sh && python rep6.py", script="growing_networks/work/scaling/ladder_carry.py",
    notes="Ladder ratio = shared compute / compute of the 16 separately tuned networks (ladder16's picks), same seed. Skills ratio as unrelated's d_skills 4 (separate networks tuned by unrelated). Seeds 650-659."))
print("ok")
