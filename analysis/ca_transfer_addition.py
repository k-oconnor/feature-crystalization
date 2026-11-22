"""Matched long-addition validation and carry certificates for CA transfer arms."""
import argparse,hashlib,json
from pathlib import Path
import torch
from models.ca_transfer_adder import CATransferAdder
from models.serial_addition import targets
from analysis.serial_addition import certify
from analysis.symbolic_distillation import json_tree


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,default=100000);a=p.parse_args()
    torch.set_num_threads(1);root=Path('runs/ca_transfer_addition');g=torch.Generator().manual_seed(2026112413);sets={}
    for length,count in [(64,256),(256,64),(1024,16)]:
        sets[f'random_{length}']=torch.nn.functional.pad(torch.randint(0,2,(count,length,2),generator=g).float(),(0,0,0,1))
        x=torch.zeros(4,length+1,2);x[0,:length,0]=1;x[0,0,1]=1;x[1]=x[0].flip(-1);x[2,:length]=1
        x[3,0]=1;x[3,1:length,0]=torch.arange(length-1)%2;x[3,1:length,1]=1-x[3,1:length,0]
        sets[f'carry_{length}']=x
    results=[]
    for condition in ['random','learned','wsp','shuffled']:
        path=root/condition/f'step_{a.step:06d}.pt';ck=torch.load(path,weights_only=True)
        for seed in range(8):
            m=CATransferAdder(condition,seed);m.load_state_dict(dict(zip(m.state_dict(),[v[seed] for v in ck['params']])))
            tests={};states=[];carries=[]
            for name,x in sets.items():
                y,c=targets(x);out,h=m(x,return_states=True);bad=(out>=.5)!=y.bool()
                tests[name]=dict(bit_errors=int(bad.sum()),bits=y.numel(),sequence_errors=int(bad.any(1).sum()))
                states.append(h[:,1:,0].flatten());carries.append(c[:,1:].flatten())
            h=torch.cat(states);c=torch.cat(carries);ranges=[[float(h[c==i].min()),float(h[c==i].max())] for i in [0,1]]
            proof=certify(m,ranges)
            result=dict(condition=condition,seed=seed,step=a.step,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),tests=tests,ranges=ranges,certificate=proof)
            results.append(result);print(condition,seed,'errors',sum(v['bit_errors'] for v in tests.values()),'certified',proof['certified'],flush=True)
    (root/f'validation_step{a.step}.json').write_text(json.dumps(json_tree(results),indent=2,default=str))


if __name__=='__main__':main()
