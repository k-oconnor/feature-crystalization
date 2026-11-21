"""Fresh finite stress tests; these do not constitute a universal certificate."""
import json
from pathlib import Path
import torch
from models.accumulator import Accumulator, encode, labels, programs


def stress_sets():
    cases={'random_256':programs(128,256,914773)}
    g=torch.Generator().manual_seed(811903)
    c=torch.zeros(128,256,dtype=torch.long)
    a=torch.randint(0,16,c.shape,generator=g)
    raw={'reset_free_256':(c,a)}
    for name,operand in [('increment',1),('add15',15)]:
        raw[name]=(torch.zeros(1,1024,dtype=torch.long),torch.full((1,1024),operand))
    c=torch.ones(16,1024,dtype=torch.long);c[:,0]=0
    a=torch.zeros_like(c);a[:,0]=torch.arange(16)
    raw['hold_1024']=(c,a)
    c=torch.zeros(16,256,dtype=torch.long);c[:,1::4]=2;c[:,3::4]=1
    a=torch.full_like(c,15);a[:,0]=torch.arange(16)
    raw['reset_overflow']=(c,a)
    for name,(c,a) in raw.items():cases[name]={'x':encode(c,a),'y':labels(c,a)[0]}
    return cases


@torch.no_grad()
def main():
    torch.set_num_threads(1);cases=stress_sets();rows=[]
    for folder in sorted(Path('runs/accumulator').glob('*_w*')):
        plan=json.loads((folder/'plan.json').read_text());ck=torch.load(folder/'latest.pt',weights_only=True)
        for seed in plan['seeds']:
            m=Accumulator(plan['kind'],plan['width']);m.load_state_dict(dict(zip(m.state_dict(),[p[seed] for p in ck['params']])))
            results={}
            for name,d in cases.items():
                wrong=(m(d['x'])>=.5)!=d['y'].bool()
                results[name]=dict(bit_errors=int(wrong.sum()),bits=wrong.numel(),program_errors=int(wrong.any(-1).any(-1).sum()),programs=len(wrong))
            row=dict(group=folder.name,seed=seed,step=ck['step'],tests=results);rows.append(row)
            print(folder.name,seed,ck['step'],{k:v['bit_errors'] for k,v in results.items()},flush=True)
    Path('runs/accumulator/stress_results.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()
