"""Check supervision, splits, trainability, and vectorized independent updates."""
import torch
from torch import nn
from torch.func import functional_call,vmap
from models.learned_universal_ca import LearnedUniversalCA
from models.universal_ca import UniversalCA
from models.sequence_rule30 import elementary_step
from experiments.learn_all_rules import dataset


def main():
    torch.set_num_threads(1);d=dataset()
    assert not set(d['train_sequence_ids'].tolist())&set(d['held_sequence_ids'].tolist())
    for key in ['train','held','long']:
        split=d[key];assert set(split['rules'].tolist())==set(range(256))
        for r in range(256):
            ids=split['rules']==r
            assert torch.equal(split['y'][ids],elementary_step(split['x'][ids],r))
    x=d['train']['x'][:32];padded=torch.nn.functional.pad(x,(1,1)).long()
    assert len(torch.unique(4*padded[:,:-2]+2*padded[:,1:-1]+padded[:,2:]))==8
    # Nontrivial mix of rules, not merely rule0.
    ids=torch.arange(0,8192,127)[:32];x=d['train']['x'][ids];b=d['train']['bits'][ids];y=d['train']['y'][ids]
    for kind in ['logic','mlp']:
        models=[]
        for seed in [0,1]:torch.manual_seed(seed);models.append(LearnedUniversalCA(kind,8))
        assert all(p.requires_grad for m in models for p in m.parameters())
        keys=list(models[0].state_dict());ps=nn.ParameterList([nn.Parameter(torch.stack([m.state_dict()[k] for m in models])) for k in keys])
        opt=torch.optim.Adam(ps,lr=.003)
        pred=vmap(lambda p:functional_call(models[0],dict(zip(keys,p)),(x,b)))(tuple(ps))
        (pred-y).square().mean((1,2)).sum().backward();opt.step()
        for i,m in enumerate(models):
            independent=torch.optim.Adam(m.parameters(),lr=.003)
            (m(x,b)-y).square().mean().backward();independent.step()
            for k,p in zip(keys,ps):assert torch.allclose(p[i],m.state_dict()[k],atol=1e-6,rtol=1e-5)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps)
    assert sum(p.numel() for p in LearnedUniversalCA().parameters())==sum(p.numel() for p in UniversalCA().parameters())==99
    print('PASS: all256 rule targets, disjoint splits, all8 training neighborhoods, trainability, and independent Adam equivalence')


if __name__=='__main__':main()
