"""Independent ridge probes of hidden primitives never supplied to pretraining."""
import argparse,json
from pathlib import Path
import torch
from experiments.feature_learning_search import FeatureNet,accuracy,labels

@torch.no_grad()
def probe(features,z,n):
    # Independent examples after pretraining/monitoring split.
    f=features.double();target=z.double()
    tr=slice(12288,12288+n);val=slice(14336,15360);test=slice(16384,28672)
    mean=f[tr].mean(0);scale=f[tr].std(0).clamp(min=1e-6)
    f=(f-mean)/scale;f=torch.cat([f,torch.ones(len(f),1)],1)
    a=f[tr];b=target[tr];identity=torch.eye(a.shape[1],dtype=torch.float64);identity[-1,-1]=0
    scores=[];weights=[]
    for reg in [.0001,.001,.01,.1,1.,10.,100.]:
        w=torch.linalg.solve(a.T@a+reg*identity,a.T@b)
        acc=((f[val]@w>=.5)==target[val].bool()).double().mean().item()
        scores.append(acc);weights.append(w)
    idx=max(range(len(scores)),key=lambda i:scores[i]);p=f[test]@weights[idx]
    correct=(p>=.5)==target[test].bool()
    return dict(n=n,validation_accuracy=scores[idx],regularization=[.0001,.001,.01,.1,1.,10.,100.][idx],
        test_accuracy=float(correct.double().mean()),per_feature=correct.double().mean(0).tolist(),
        all_features=float(correct.all(1).double().mean()),
        readout=dict(mean=mean.tolist(),scale=scale.tolist(),weights=weights[idx].tolist()))

@torch.no_grad()
def main(a):
    torch.set_num_threads(2);root=Path(a.run);cfg=json.loads((root/'config.json').read_text())
    data=torch.load(root/'data.pt',weights_only=True);x,z=data['x'],data['z']
    result=dict(config=cfg,probe_method='Ridge readouts; penalties selected only on separate probe validation; pretraining loss never sees these labels',rows=[])
    for name,f in [('raw_bits',x),('teacher_task_outputs',data['y'])]:
        for n in [64,128,512]:result['rows'].append(dict(representation=name,**probe(f,z,n)))
    for step in [0,500,1000,2000,10000]:
        ck=torch.load(root/f'step_{step:06d}.pt',weights_only=True)
        m=FeatureNet(cfg['kind']);m.load_state_dict(ck['model'])
        f=torch.cat([m.encoder(b) for b in x.split(512)])
        for n in [64,128,512]:
            r=dict(representation=f'encoder_{step}',step=step,**probe(f,z,n));result['rows'].append(r)
            print(cfg['kind'],step,n,r['per_feature'],flush=True)
    # Exact information ceiling if a representation retains only the 3 task labels.
    latent=((torch.arange(8)[:,None]>>torch.arange(3))&1).float();aa,bb,cc=latent.unbind(1)
    y=torch.stack([aa*bb,1-(1-bb)*(1-cc),(aa.bool()^cc.bool()).float()],1)
    best=torch.zeros(3)
    for group in torch.unique(y,dim=0):
        v=latent[(y==group).all(1)];counts=v.sum(0);best+=torch.maximum(counts,len(v)-counts)
    result['task_outputs_only_bayes_accuracy']=(best/8).tolist()
    (root/'probes.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);main(p.parse_args())
