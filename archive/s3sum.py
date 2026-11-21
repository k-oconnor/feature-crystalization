import json, collections, sys
R=[json.loads(l) for l in open(sys.argv[1])]
R.sort(key=lambda r:-r["max_te"])
print("n",len(R),"max_te>.95:",sum(r["max_te"]>.95 for r in R),"final_te>.95:",sum(r["final_te"]>.95 for r in R),"max_te>.7:",sum(r["max_te"]>.7 for r in R))
for r in R[:12]:
    c=r["cfg"]; print(r["final_tr"],r["final_te"],r["max_te"],c["layers"],"ns",c["nsel"],"neg",int(c["neg"]),"cw",c["cw"],c["head"],c["hs"],c.get("opt","adamw"),"lr",c["lr"],"wd",c["wd"],"nt",c["ntrain"],"s",c["seed"])
for key in ["layers","nsel","neg","cw","head","hs","opt","lr","wd","ntrain","q","delta","prune_every","prune_until"]:
    d=collections.defaultdict(list)
    for r in R: d[str(r["cfg"].get(key))].append(r["max_te"]>.9)
    print(key,{k:f"{sum(v)}/{len(v)}" for k,v in d.items()})
