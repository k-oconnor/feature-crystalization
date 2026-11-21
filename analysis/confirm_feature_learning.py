"""Reserved new inputs and nuisance counterfactuals after model/probe selection."""
import json
from pathlib import Path
import torch
from experiments.feature_learning_search import FeatureNet,labels

@torch.no_grad()
def main():
    torch.set_num_threads(2);rows=[]
    for kind in ['logic','mlp']:
        for seed in range(3):
            root=Path(f'runs/feature_motifs_{kind}{seed}')
            data=torch.load(root/'data.pt',weights_only=True)
            pp=json.loads((root/'probes.json').read_text())
            p=next(r for r in pp['rows'] if r['representation']=='encoder_10000' and r['n']==512)
            g=torch.Generator().manual_seed(20261121+seed)
            x=torch.unique(torch.randint(0,2,(70000,32),generator=g),dim=0).float()
            powers=2**torch.arange(32,dtype=torch.int64)
            x=x[~torch.isin(x.long()@powers,data['x'].long()@powers)][:65536]
            assert len(x)==65536
            m=FeatureNet(kind);m.load_state_dict(torch.load(root/'step_010000.pt',weights_only=True)['model'])
            y,z=labels(x,data['pairs'])
            f=torch.cat([m.encoder(b) for b in x.split(512)])
            r=p['readout'];mean=torch.tensor(r['mean'],dtype=torch.float64);scale=torch.tensor(r['scale'],dtype=torch.float64);w=torch.tensor(r['weights'],dtype=torch.float64)
            def readout(h):
                h=(h.double()-mean)/scale
                return torch.cat([h,torch.ones(len(h),1)],1)@w
            pred=readout(f);ok=(pred>=.5)==z.bool()
            out=torch.cat([m.decoder(b) for b in f.split(512)])
            # Preserve the six relevant bits; redraw only the 26 distractors.
            counter=torch.randint(0,2,x.shape,generator=g).float()
            counter[:,data['pairs'].flatten()]=x[:,data['pairs'].flatten()]
            fc=torch.cat([m.encoder(b) for b in counter.split(512)])
            pc=readout(fc);yc=torch.cat([m.decoder(b) for b in fc.split(512)])
            row=dict(kind=kind,seed=seed,examples=len(x),probe_per_feature=ok.double().mean(0).tolist(),
                probe_accuracy=float(ok.double().mean()),pretrain_task_per_output=((out>=.5)==y.bool()).double().mean(0).tolist(),
                nuisance_probe_flip_rate=float(((pc>=.5)!=(pred>=.5)).double().mean()),
                nuisance_task_flip_rate=float(((yc>=.5)!=(out>=.5)).double().mean()))
            rows.append(row);print(row,flush=True)
    target=Path('runs/feature_learning');target.mkdir(exist_ok=True)
    (target/'confirmation.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
