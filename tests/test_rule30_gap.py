"""Split integrity and independent-versus-vectorized optimization checks."""
import torch
from torch import nn
from torch.func import functional_call,vmap
from experiments.rule30_gap import dataset
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import rule30_step

def main():
    torch.set_num_threads(1)
    for n in [16,32,64]:
        d=dataset(n)
        assert len(d['train'])==n and len(d['heldout'])==256-n
        assert not set(d['train_ids'].tolist())&set(d['heldout_ids'].tolist())
        assert len(torch.cat([d['train'],d['heldout']]).unique(dim=0))==256
        assert bool((d['pattern_counts']>0).all())
    x=dataset()['train'];y=rule30_step(x)
    for kind in ['logic','mlp']:
        ms=[make(kind,4,8,32,i,'positive0.5' if kind=='logic' else 'default') for i in range(2)]
        keys=list(ms[0].state_dict());ps=nn.ParameterList([nn.Parameter(torch.stack([m.state_dict()[k] for m in ms])) for k in keys])
        opt=torch.optim.Adam(ps,lr=.003)
        p=vmap(lambda z:functional_call(ms[0],dict(zip(keys,z)),(x,)))(tuple(ps))
        loss=(p-y).square().mean((1,2)).sum();loss.backward();opt.step()
        for i,m in enumerate(ms):
            o=torch.optim.Adam(m.parameters(),lr=.003);o.zero_grad();(m(x)-y).square().mean().backward();o.step()
            for a,b in zip(m.parameters(),ps):torch.testing.assert_close(a,b[i],atol=2e-6,rtol=2e-5)
    print('PASS: disjoint exhaustive splits, neighborhood coverage, and independent Adam update equivalence')

if __name__=='__main__':main()
