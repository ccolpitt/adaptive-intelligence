import json, statistics as st
r = json.load(open("bench1_raw.json"))
def med(w, p, v): return st.median(r[f"{w}|{p}|{v}"])
print("floor empty add us", st.median(r["floor|empty_add"]) * 1e6)
print("ABS dense_full time us by width:", {w: round(med(w, 100, "dense_full") * 1e6, 1) for w in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]})
vars_ = ["ideal_compact_dense", "contiguous_slice", "masked_dense", "gather_rows", "index_select", "csr_rows", "csr_unstructured", "coo_unstructured", "block16_gather"]
for p in [1, 5, 10, 25, 50]:
    print(f"\nopen {p}% : time / dense_full time  (median of 10 seeds)")
    print("width  " + " ".join(f"{v[:12]:>12}" for v in vars_))
    for w in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        row = []
        for v in vars_:
            k = f"{w}|{p}|{v}"
            row.append(f"{st.median(r[k]) / med(w, 100, 'dense_full'):12.2f}" if k in r else f"{'-':>12}")
        print(f"{w:5d}  " + " ".join(row))
# breakeven open share for gather_rows: smallest tested share where gather < dense_full
print("\nbreak-even (largest tested open share at which a variant is faster than dense_full):")
for v in vars_[1:]:
    be = {}
    for w in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        ok = [p for p in [1, 2, 5, 10, 25, 50] if f"{w}|{p}|{v}" in r and st.median(r[f"{w}|{p}|{v}"]) < med(w, 100, "dense_full")]
        be[w] = max(ok) if ok else 0
    print(v, be)
print("\noverhead factor of gather_rows vs ideal compact dense (same useful work):")
for p in [5, 10, 25]: print(p, {w: round(med(w, p, "gather_rows") / med(w, p, "ideal_compact_dense"), 2) for w in [16, 64, 128, 512, 4096]})
