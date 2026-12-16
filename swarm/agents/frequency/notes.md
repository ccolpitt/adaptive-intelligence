# 20261216 notes, frequency
- Pilot of old experts code (24 tasks, H=128, seed 12500): all 24 right, 4340 steps, 18 s. Only tuning done.
- Task pool: 64 true tasks, 4 skills (product residue, sum residue, parity, bit count), instruction 15 numbers. Code: growing_networks/work/frequency/flib.py.
- Separate-network search over the pool: sep_pool.py -> sep_pool.json.
- Registered f001, f002, f003 before running.
