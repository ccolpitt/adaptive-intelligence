"""20261216 hardware: registers the three timing experiments BEFORE they run. Predictions were written before any timing was seen
(a first training run of the one program on seed 13800 was done only to get the real sizes: 49 question inputs, 48 instruction inputs, 15 answer
neurons, 88 hidden neurons, 4 to 32 open per task). No setting was tuned."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
C = dict(agent="hardware", components=protocol.component_versions(), tasks=["none: timing of operations, no task is learned"],
         representation="a layer of arithmetic on random numbers or the trained one-program network (op.py); no task content matters for timing")
w = sys.argv[1]
if w == "hw01":
    protocol.register(dict(C, id="hw01-layer-operations-vs-dense", seeds=list(range(13800, 13810)), script="growing_networks/work/hardware/bench1.py",
        question="On one processor core, how long does one layer of our kinds of arithmetic take against a plain dense matrix multiply, from width 16 to 4,096, and at what share of neurons open does skipping the closed ones start to pay?",
        hypothesis="Finding P4 timed small networks and found skipping closed neurons slower than computing all of them, because the time to call the code swamped the arithmetic. We expect that to hold at our width (128) and to reverse at large widths, where the arithmetic dominates, for a gather of open rows; and a contiguous block of open neurons (a view, no copy) to cost no more than dense at our width.",
        prediction={"all": [
            {"measure": "ratio_n128_open10", "arm": "gather_rows", "is": ">", "value": 1.0},
            {"measure": "ratio_n4096_open5", "arm": "gather_rows", "is": "<", "value": 0.5},
            {"measure": "ratio_n128_open10", "arm": "contiguous_slice", "is": "<", "value": 1.0},
            {"measure": "ratio_n4096_open5", "arm": "csr_unstructured", "is": ">", "value": 0.5}]},
        arms={"dense_full": "x @ W.T over all neurons (the reference)", "masked_dense": "dense over all neurons then multiply by the 0/1 gate",
              "gather_rows": "copy the open rows of W, then multiply", "contiguous_slice": "open neurons stored side by side; a view, no copy",
              "csr_unstructured": "same share of weights kept at random positions, compressed sparse row", "csr_rows": "whole rows kept, compressed sparse row"},
        budget="batch 32 questions; widths 16,32,64,128,256,512,1024,2048,4096; open shares 1,2,5,10,25,50,100 percent; one core, one thread",
        command="taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/hardware/bench1.py 13800,...,13809"))
if w == "hw02":
    protocol.register(dict(C, id="hw02-real-network-answering-and-training", seeds=list(range(13800, 13805)), script="growing_networks/work/hardware/bench2.py",
        question="For the trained one-program network (16-task ladder, 88 hidden neurons, 4 to 32 open per task), how long does answering take as the code now does it (gather open neurons), as masked dense, as per-task compacted dense, and for all 16 tasks at once as a batched multiply; and how long does a training step take in each form?",
        hypothesis="Finding P4: at these sizes the time to call the code dominates. So gathering open neurons (what forward_answer does) is slower than computing all 88 and masking, a per-task compacted copy removes the gather cost and is faster than masked dense, and one batched multiply over all 16 tasks is much faster than 16 calls.",
        prediction={"all": [
            {"measure": "answer_time_ratio", "arm": "gather_open", "is": ">", "than_arm": "masked_dense", "times": 1.0},
            {"measure": "answer_time_ratio", "arm": "compacted_per_task", "is": "<", "than_arm": "masked_dense", "times": 1.0},
            {"measure": "all16_time_ratio", "arm": "batched_all_tasks", "is": "<", "value": 0.5}]},
        arms={"masked_dense": "all 88 neurons computed, closed ones multiplied by 0", "gather_open": "op.py forward_answer: index the open neurons then multiply",
              "compacted_per_task": "weights of the open neurons copied once into a dense small network per task", "batched_all_tasks": "all 16 tasks in one padded batched multiply"},
        budget="5 networks trained with the one program on seeds 13800-13804, then timed; one core one thread",
        command="taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/hardware/bench2.py"))
if w == "hw03":
    protocol.register(dict(C, id="hw03-growth-many-small-nets-curvature", seeds=list(range(13810, 13820)), script="growing_networks/work/hardware/bench3.py",
        question="How much do growing the network one neuron at a time (copying the arrays), running many small separate networks one after another, and a curvature (second-order) step cost in seconds against the better layout of each?",
        hypothesis="Growing by copying all arrays on each added neuron costs more than writing into spare room; 16 separate small networks run one by one cost far more than one batched multiply; a curvature step on the trained network's 5,000 or so weights costs over 100 times an Adam step in time, which is the price of the tens-of-exposures result of finding Q5.",
        prediction={"all": [
            {"measure": "grow_time_ratio", "arm": "copy_each_time", "is": ">", "than_arm": "spare_room", "times": 2.0},
            {"measure": "small_nets_time_ratio", "arm": "loop_of_16", "is": ">", "than_arm": "batched_16", "times": 3.0},
            {"measure": "step_time_ratio_vs_adam", "arm": "curvature_step", "is": ">", "value": 100.0}]},
        arms={"copy_each_time": "torch.cat every added neuron (what op.py does)", "spare_room": "arrays with spare capacity, doubling when full", "loop_of_16": "16 separate dense networks, one call each",
              "batched_16": "the same 16 as one batched matrix multiply", "curvature_step": "Levenberg-Marquardt step: Jacobian and solve of an n by n system", "adam_step": "one Adam step"},
        budget="one core one thread; sizes of the trained network (88 hidden, 49 inputs, 15 outputs)",
        command="taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/hardware/bench3.py"))
