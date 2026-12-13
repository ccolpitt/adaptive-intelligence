import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/chooser")
import ch_core as C
H = int(sys.argv[1]); lr = float(sys.argv[2]); steps = int(sys.argv[3])
n = C.Net(C.ORDER, H, 1, lr)
t0 = time.time()
for s in range(steps):
    st = n.train_all()
    if s % 500 == 0 or all(v[0] == 0 for v in st.values()):
        print(s, {k: v[0] for k, v in st.items() if v[0]}, round(time.time() - t0, 1), flush=True)
    if all(v[0] == 0 for v in st.values()):
        break
print("work", n.work)
