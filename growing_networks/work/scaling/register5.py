import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(agent="scaling", representation="as sc001", components={}, tasks=["c_ops: different operations on the same two numbers, easy to hard, 4, 8 and 16 tasks"],
    budget={"max_steps_per_stage": 4000, "core": "1"}, source="sc001 to sc004", seeds=list(range(640, 650)), id="sc005-best-recipe-curve",
    question="Put together the cheaper pieces found so far: each task reads only its own answer nodes, each step trains the new task plus a fixed-size random pool of old questions, tests rotate over four old tasks on a quarter of the questions. What is the cost of adding task number n, against n, and how does the 16-task bill compare with separate networks and with the baseline?",
    hypothesis="The answer-node saving and the fixed-size pool together cut the 16-task bill to under half the baseline and under 30 times separate networks. The cost of adding a task still rises with n (the network is larger and old tasks still slip), but the 16th stage costs less than 2.5 times the 8th.",
    prediction={"all": [
        {"measure": "compute", "arm": "h_pool256_k4_q25_16", "is": "<", "than_arm": "base_16", "times": 0.5},
        {"measure": "ratio", "arm": "h_pool256_k4_q25_16", "is": "<", "value": 30.0},
        {"measure": "all_right", "arm": "h_pool256_k4_q25_16", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "late_over_mid", "arm": "h_pool256_k4_q25_16", "is": "<", "value": 2.5}]},
    arms={"base_n": "baseline recipe of unrelated, full answer layer", "h_base_n": "baseline recipe, but each task reads and is scored on only its own answer nodes",
          "h_les_all_n": "own answer nodes, lessons on all old tasks every step", "h_pool128_n / h_pool256_n": "own answer nodes, fixed-size pool of 128 / 256 old questions per step",
          "h_pool256_k4_q25_n": "pool 256, rotating tests of 4 tasks on a quarter of questions", "h_pool128_k4_q25_n": "same with pool 128", "h_pool512_k4_q25_n": "pool 512",
          "nh_pool256_k4_q25_n": "pool 256 with rotating partial tests but full answer layer (control)"},
    command="cd growing_networks/work/scaling && sh chain_f.sh && python rep2.py sc005-best-recipe-curve 640 650", script="growing_networks/work/scaling/sc3.py",
    notes="Own answer nodes: a question of task t costs hidden-part + (number of answer nodes t uses) * (N+1), and loss and scoring ignore other nodes: the separate networks were already counted this way, so this removes a charge that only the shared network paid. Size and step size as tuned for the baseline at each number of tasks. Seeds 640-649; baseline rerun on the same seeds. late_over_mid = compute of the 16th stage / compute of the 8th stage in the 16-task run (median over seeds)."))
print("ok")
