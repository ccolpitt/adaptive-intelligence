"""20261216 hardware, hw01: time one layer of each operation against a dense multiply of the same useful work. One core, one thread."""
import sys, time, json, statistics
sys.dont_write_bytecode = True
import torch
torch.set_num_threads(1)
B = 32
WIDTHS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
OPEN = [1, 2, 5, 10, 25, 50, 100]

def timeit(fn, budget=0.02, reps=3):
    fn(); fn()
    t0 = time.perf_counter(); n = 0
    while time.perf_counter() - t0 < budget / 4 or n < 3: fn(); n += 1
    per = (time.perf_counter() - t0) / n; k = max(3, int(budget / max(per, 1e-9)))
    k = min(k, 2000); out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(k): fn()
        out.append((time.perf_counter() - t0) / k)
    return statistics.median(out)

def one(seed):
    g = torch.Generator().manual_seed(seed); res = {}
    for n in WIDTHS:
        x = torch.randn(B, n, generator=g); W = torch.randn(n, n, generator=g) / n ** 0.5
        res[(n, 100, "dense_full")] = timeit(lambda: x @ W.T)
        for p in OPEN:
            k = max(1, round(n * p / 100)); perm = torch.randperm(n, generator=g); on = perm[:k].sort().values
            mask = torch.zeros(n); mask[on] = 1
            Wc = W[:k].contiguous()                      # open neurons stored side by side
            res[(n, p, "ideal_compact_dense")] = timeit(lambda: x @ Wc.T)       # a dense multiply of exactly the useful work (no gather, no mask)
            res[(n, p, "contiguous_slice")] = timeit(lambda: x @ W[:k].T)       # view of the first k rows, no copy
            res[(n, p, "masked_dense")] = timeit(lambda: (x @ W.T) * mask)
            res[(n, p, "gather_rows")] = timeit(lambda: x @ W[on].T)
            res[(n, p, "index_select")] = timeit(lambda: x @ torch.index_select(W, 0, on).T)
            if n >= 64 and p < 100:
                Wr = torch.zeros(n, n); Wr[on] = W[on]; csr = Wr.to_sparse_csr()
                res[(n, p, "csr_rows")] = timeit(lambda: torch.sparse.mm(csr, x.T))
                keep = (torch.rand(n, n, generator=g) < p / 100); Wu = (W * keep); csu = Wu.to_sparse_csr()
                res[(n, p, "csr_unstructured")] = timeit(lambda: torch.sparse.mm(csu, x.T))
                coo = Wu.to_sparse_coo().coalesce()
                if n <= 1024: res[(n, p, "coo_unstructured")] = timeit(lambda: torch.sparse.mm(coo, x.T))
                bs = 16 if n >= 64 else 8; nb = n // bs; kb = max(1, round(nb * p / 100)); blocks = torch.randperm(nb, generator=g)[:kb].sort().values
                Wb = W.view(nb, bs, n)
                res[(n, p, "block16_gather")] = timeit(lambda: (x @ Wb[blocks].reshape(-1, n).T))
    return res

if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1].split(",")]
    allr = {}
    for s in seeds:
        r = one(s)
        for key, v in r.items(): allr.setdefault("|".join(map(str, key)), []).append(v)
        print("seed", s, "done", flush=True)
    # empty-call floor (the time to call the code)
    a = torch.zeros(1)
    allr["floor|empty_add"] = [timeit(lambda: a + 1) for _ in seeds]
    json.dump(allr, open("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware/bench1_raw.json", "w"))
