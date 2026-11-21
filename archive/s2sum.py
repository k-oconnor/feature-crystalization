import json, collections
R=json.load(open("runs/sweep2.json"))
for key in ["nsel","width","cw","hs","head","logits","lr","opt"]:
    d=collections.defaultdict(list)
    for r in R: d[r["cfg"][key]].append(r["te"]>.95)
    print(key,{k:f"{sum(v)}/{len(v)}" for k,v in d.items()})
