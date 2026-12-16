import json,sys
S=sys.argv[1]
for e in ["k1","l4"]:
    r=json.load(open(f"{S}/pilot_{e}.json"))["13790"]
    sep=r["sep"];sa=r["sep_all"]
    print(e,"sep",round(sep["ledger_total"]/1e6,1),round(sep["seconds"],2),sep["all_ok"],"sep_all",round(sa["ledger_total"]/1e6,1),round(sa["seconds"],2),sa["all_ok"])
    for a,v in r["arms"].items(): print(" ",a,v["all_ok"],v["n_right"],"H",v["H"],"led %.1f"%(v["ledger_total"]/1e6),"sec %.2f"%v["seconds"],"expo",v["expo_all"],"skipped",v["skipped"],"shared",v["shared_n"],"parked",v["parked"])
r=json.load(open(f"{S}/pilot_k3.json"))["13790"]
for a,v in r["arms"].items(): print("k3",a,v["all_ok"],"led %.1f"%(v["ledger_total"]/1e6),"sec %.2f"%v["seconds"],"skipped",v["skipped"],v["parked"])
r=json.load(open(f"{S}/pilot_e1.json"))["13790"]; print(r["names"])
for a,v in r["arms"].items(): print("e1",a,v["n_right"],"led %.2f"%(v["ledger_total"]/1e6),"sec %.2f"%v["seconds"],"slips",v["slips"],v["parked"])
r=json.load(open(f"{S}/pilot_c2.json"))["13790"]
for t,v in r["tasks"].items(): print("c2",t,{k:(x["learned"],x["H"],x.get("H_pruned")) for k,x in v.items()})
r=json.load(open(f"{S}/pilot_m2.json"))["13790"]
for t,v in r["tasks"].items(): print("m2",t,v["commonest"],{k:(x["fitted"],x["H"],round(x["held"],2)) for k,x in v.items() if isinstance(x,dict)})
