import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(agent="scaling", representation="as sc001", components={}, tasks=["c_ops: different operations on the same two numbers, easy to hard, 4, 8 and 16 tasks"],
    budget={"max_steps_per_stage": 4000, "core": "1"}, source="sc005 (per-stage cost over the separate cost is about flat inside one 16-task run, but the whole-run ratio rises with the number of tasks because the network is sized for the last task and charged from the first)",
    seeds=list(range(660, 670)), id="sc007-grow-the-network",
    question="If the shared network starts with 8 hidden neurons and grows toward the size tuned for the final number of tasks (neurons added at the start of each stage, computing the same function), does the cost of adding one more task, as a multiple of what that task costs alone, stay flat as tasks are added, and does the whole-run ratio stop rising with the number of tasks?",
    hypothesis="The rise of the ratio with the number of tasks (3.0 at 4, 8.1 at 8, 19.1 at 16 under the pooled recipe) comes mostly from charging a network sized for the last task to the first tasks. With growth, the cost of stage k as a multiple of the separate cost of the same task is the same in the second half of the run as in the first (ratio of the two medians below 1.5), and the 16-task ratio falls below 14.",
    prediction={"all": [
        {"measure": "ratio", "arm": "g8_pool256_k4_q25_16", "is": "<", "value": 14.0},
        {"measure": "late_over_early", "arm": "g8_pool256_k4_q25_16", "is": "<", "value": 1.5},
        {"measure": "all_right", "arm": "g8_pool256_k4_q25_16", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ratio", "arm": "g8_pool256_k4_q25_16", "is": "<", "than_arm": "h_pool256_k4_q25_16", "times": 1.0}]},
    arms={"base_n": "baseline recipe, fixed size", "h_pool256_k4_q25_n": "best recipe of sc005, fixed size tuned for n tasks", "g8_pool256_k4_q25_n": "best recipe, starting at 8 hidden neurons and growing in even steps to the size tuned for n tasks at the last stage"},
    command="cd growing_networks/work/scaling && sh chain_h.sh && python rep7.py sc007-grow-the-network", script="growing_networks/work/scaling/sc3.py",
    notes="The final size and step size are those tuned for the baseline (not retuned for growth; a limit). Growth adds neurons to both layers with zero outgoing weights, so the function is unchanged at the moment of growth; the compute ledger uses the size at each stage. late_over_early = median over stages 9-16 of (stage compute / separate compute of that task) divided by the same median over stages 1-8, at 16 tasks."))
print("ok")
