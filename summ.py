import json
R=[json.loads(l) for l in open("runs/sweep.jsonl")]
R.sort(key=lambda r:-r["max_te"])
for r in R[:12]:
    c=r["cfg"]; print(r["max_tr"],r["final_tr"],r["max_te"],r["final_te"],c["layers"],"nsel",c["nsel"],"neg",c["neg"],"wi",c["winit"],c["opt"],"lr",c["lr"],"wd",c["wd"],"n",c["ntrain"],"s",c["seed"])
print("mem>0.9:",sum(r["max_tr"]>0.9 for r in R),"of",len(R))
