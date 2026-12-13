from ul import *
S=skills()
def go(names,N=48,lr=0.03,**kw):
    r=teach_sequence([S[k] for k in names],N,100,lr=lr,**kw)
    print(names,N,lr,r["all_ok"],[(s["steps"],s["ok"]) for s in r["stages"]],f"{r['compute']:.1e}",flush=True)
go(["R_add"]); go(["R_add"],lr=0.1)
go(["R_max","R_add"]); go(["L_xor_and_or","R_add"]); go(["R_max","L_xor_and_or","R_add"])
go(["R_add","L_xor_and_or"])
