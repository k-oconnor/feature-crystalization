"""Frozen-weight interventions and before/during/after local weight slices."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call, vmap
from analysis.explore_rule30_weights import bounds, OUT
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import all_sequences,rule30_step


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    ck=torch.load(OUT/'trajectory.pt',weights_only=True);weights=ck['weights']
    shapes=ck['shapes'];keys=ck['keys'];sizes=[int(np.prod(s)) for s in shapes]
    def state(v):return {k:a.reshape(s) for k,a,s in zip(keys,v.split(sizes),shapes)}
    model=make('logic',1,1,2,8,'positive0.25');x=all_sequences(8);y=rule30_step(x)
    def assess(v):
        model.load_state_dict(state(v));p=model(x)
        return dict(train_errors=int(((p>=.5)!=y.bool()).sum()),certified_margin=bounds(state(v))[0])
    report=json.loads((OUT/'analysis.json').read_text());first=report['first_perfect_train_and_screen']
    before=weights[first-1];after=weights[first]
    names=['encoder.bit','encoder.history','encoder.head','decoder.L_A','decoder.L_B',
           'decoder.C_A','decoder.C_B','decoder.R_A','decoder.R_B','decoder.head_A','decoder.head_B']
    interventions=[]
    for i,name in enumerate(names):
        v=before.clone();v[i]=after[i]
        u=after.clone();u[i]=before[i]
        interventions.append(dict(parameter=name,before=float(before[i]),after=float(after[i]),delta=float(after[i]-before[i]),
                                  change_only_this=assess(v),revert_only_this=assess(u)))
    hybrids=[]
    for enc,dec in [(first-1,first),(first,first-1),(400,1250),(1250,400)]:
        v=torch.cat([weights[enc,:3],weights[dec,3:]])
        hybrids.append(dict(encoder_step=enc,decoder_step=dec,**assess(v)))
    neighborhoods=all_sequences(3);features=[]
    for step in [0,100,200,300,400,first-1,first,750,1250,2000]:
        model.load_state_dict(state(weights[step]));f=model.features(neighborhoods)[:,1,:]
        h=model.decoder.representations(f);p=model.decoder(f)
        features.append(dict(step=step,neighborhoods=neighborhoods.int().tolist(),context_features=f.tolist(),
                             clauses=h.tolist(),prediction=p.tolist()))
    memory=next(r['step'] for r in report['rows'] if r['encoder_ranges']==[[0.,0.],[1.,1.]])
    result=dict(first_exact_previous_bit_memory=memory,first_rule_certificate=first,
                weight_names=names,interventions=interventions,hybrids=hybrids,features=features)
    (OUT/'mechanism.json').write_text(json.dumps(result,indent=2))
    print('Exact bit memory starts at',memory,'rule at',first)
    print('Single-weight interventions',[(r['parameter'],r['change_only_this']['train_errors'],r['revert_only_this']['train_errors']) for r in interventions])
    print('Hybrids',hybrids)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    axes=np.load(OUT/'geometry.npz')['axes'][:2]
    grid=np.linspace(-.3,.3,41);aa,bb=np.meshgrid(grid,grid)
    displacement=torch.tensor(aa.reshape(-1,1)*axes[0]+bb.reshape(-1,1)*axes[1],dtype=torch.float32)
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for col,step in enumerate([400,first,1250]):
        errors=[];loss=[]
        for chunk in (weights[step]+displacement).split(64):
            ps={k:v.reshape(len(chunk),*s) for k,v,s in zip(keys,chunk.split(sizes,dim=1),shapes)}
            p=vmap(lambda z:functional_call(model,z,(x,)))(ps)
            errors.extend(((p>=.5)!=y.bool()).sum((1,2)).tolist());loss.extend((p-y).square().mean((1,2)).tolist())
        for row,values,label,vmax in [(0,errors,'Train errors / 2,048 bits',2048),(1,loss,'Mean squared error',.3)]:
            ax=axs[row,col];im=ax.imshow(np.array(values).reshape(41,41),origin='lower',extent=[-.3,.3,-.3,.3],
                                        cmap='magma_r',vmin=0,vmax=vmax,aspect='auto')
            ax.plot(0,0,'+',color='cyan',ms=10)
            if row==0:ax.set_title(f'Step {step}: '+['before','first certified','after'][col])
            ax.set_xlabel('PC1 displacement (L2 weight units)');ax.set_ylabel('PC2 displacement (L2 weight units)')
            fig.colorbar(im,ax=ax,label=label)
    fig.suptitle('Same two weight directions, centered at three checkpoints\nAll 256 training strings; raw-coordinate slices, not the full loss landscape')
    fig.savefig(OUT/'before_during_after.png',dpi=170);fig.savefig(OUT/'before_during_after.pdf');plt.close(fig)


if __name__=='__main__':main()
