"""Weight trajectories, exact interval margins, and local slices for Rule30.

Scientific figures use raw Euclidean parameter coordinates, not a claim about
parameterization-invariant geometry. Empirical perturbation probes are distinct
from exact real-arithmetic, arbitrary-length certificates.
"""
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call, vmap
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import all_sequences, rule30_step
from analysis.symbolic_distillation import exact_tree, encoder_bounds, decoder_bounds, Q

OUT = Path('runs/rule30_weight_space')


def bounds(state):
    w = {k: exact_tree(v.tolist()) for k,v in state.items()}
    enc = {b: encoder_bounds('logic', w, b) for b in (0,1)}
    margins = []
    for l,c,r in itertools.product([None,0,1], [0,1], [None,0,1]):
        a = (Q(0),Q(0)) if l is None else enc[l]
        b = (Q(0),Q(0)) if r is None else enc[r]
        lo,hi = decoder_bounds('logic',w,[a[0],Q(c),b[0]],[a[1],Q(c),b[1]])
        y = int(bool(l) ^ (bool(c) or bool(r)))
        margins.append(float(lo if y else -hi))
    return min(margins), [[float(v) for v in enc[b]] for b in (0,1)]


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    model = make('logic',1,1,2,8,'positive0.25')
    keys = list(model.state_dict()); shapes = [v.shape for v in model.state_dict().values()]
    sizes = [v.numel() for v in model.state_dict().values()]
    def state(vector):
        return {k:v.reshape(s) for k,v,s in zip(keys,vector.split(sizes),shapes)}
    def flat(): return torch.cat([p.detach().flatten() for p in model.parameters()])
    x = all_sequences(8); y = rule30_step(x)
    monitor = torch.randint(0,2,(64,100),generator=torch.Generator().manual_seed(24681)).float()
    ym = rule30_step(monitor)
    optimizer = torch.optim.Adam(model.parameters(),lr=.003)
    g = torch.Generator().manual_seed(7191)
    trajectory = [flat().clone()]
    # Preserve every optimizer update; feature/interval analysis can be rerun.
    for base in range(0,2000,2):
        for ids in torch.randperm(256,generator=g).split(128):
            optimizer.zero_grad(); loss=(model(x[ids])-y[ids]).square().mean()
            loss.backward(); optimizer.step(); trajectory.append(flat().clone())
    trajectory = torch.stack(trajectory)
    reference = torch.load('runs/minimal_sequence/certified_logic.pt',weights_only=True)
    reference_vector = torch.cat([reference['model'][k].flatten() for k in keys])
    deviation = float((trajectory[1250]-reference_vector).abs().max())
    torch.save(dict(weights=trajectory,keys=keys,shapes=shapes,config=dict(seed=8,init='positive0.25',lr=.003),
                    shuffle_seed=7191,reference_max_abs_difference=deviation), OUT/'trajectory.pt')
    rows=[]
    @torch.no_grad()
    def evaluate(step):
        model.load_state_dict(state(trajectory[step]))
        p=model(x); q=model(monitor)
        margin,enc=bounds(model.state_dict())
        return dict(step=step,train_errors=int(((p>=.5)!=y.bool()).sum()),
                    monitor_errors=int(((q>=.5)!=ym.bool()).sum()),mse=float((p-y).square().mean()),
                    train_margin=float(((2*y-1)*(p-.5)).min()),
                    monitor_margin=float(((2*ym-1)*(q-.5)).min()),
                    certified_margin=margin,encoder_ranges=enc)
    rows=[evaluate(s) for s in range(0,2001)]
    first_grid=next(r['step'] for r in rows if r['train_errors']==r['monitor_errors']==0)
    cert_grid=next(r['step'] for r in rows if r['certified_margin']>0)
    extra=set()
    rows=sorted(rows+[evaluate(s) for s in extra if s%10],key=lambda r:r['step'])
    first=next(r['step'] for r in rows if r['train_errors']==r['monitor_errors']==0)
    cert=next(r['step'] for r in rows if r['certified_margin']>0)
    for label,step in [('before',first-1),('crossing',first),('certified',cert),('after',1250),('late',2000)]:
        model.load_state_dict(state(trajectory[step]))
        torch.save(dict(step=step,model=model.state_dict(),representations=model.snapshot(monitor[:8])),OUT/f'{label}.pt')
    print('Replay reference max difference',deviation,'first perfect',first,'first certificate',cert,flush=True)
    # Batched empirical functions for weight-space interventions.
    @torch.no_grad()
    def batch_stats(vectors,inputs,targets):
        errors=[];losses=[]
        for chunk in vectors.split(64):
            ps={k:v.reshape(len(chunk),*s) for k,v,s in zip(keys,chunk.split(sizes,dim=1),shapes)}
            p=vmap(lambda z:functional_call(model,z,(inputs,)))(ps)
            errors.extend(((p>=.5)!=targets.bool()).sum((1,2)).tolist())
            losses.extend((p-targets).square().mean((1,2)).tolist())
        return np.array(errors),np.array(losses)
    # Raw-weight PCA is a descriptive projection of this one trajectory.
    sampled=trajectory[::10].double().numpy(); center=sampled.mean(0)
    _,sv,axes=np.linalg.svd(sampled-center,full_matrices=False)
    projection=(trajectory.numpy()-center)@axes[:2].T
    variance=(sv[:2]**2/(sv**2).sum()).tolist()
    grid=np.linspace(-.3,.3,41)
    aa,bb=np.meshgrid(grid,grid)
    vectors=trajectory[first]+torch.tensor(aa.reshape(-1,1)*axes[0]+bb.reshape(-1,1)*axes[1],dtype=torch.float32)
    errors,losses=batch_stats(vectors,x,y)
    # Same random directions across stages; radius is absolute L2 displacement.
    rng=torch.Generator().manual_seed(1937)
    directions=torch.randn(128,11,generator=rng);directions/=directions.norm(dim=1,keepdim=True)
    radii=np.logspace(-5,-.3,12); robustness=[]
    for step in dict.fromkeys([first-1,first,cert,1250,2000]):
        for radius in radii:
            vec=trajectory[step]+float(radius)*directions
            err,_=batch_stats(vec,x,y)
            # Interval certificate certifies correctness on arbitrary lengths;
            # a failed bound is inconclusive, not necessarily an incorrect model.
            certified=[bounds(state(v))[0]>0 for v in vec]
            robustness.append(dict(step=step,radius=float(radius),train_perfect_fraction=float((err==0).mean()),
                                   certified_fraction=float(np.mean(certified)),directions=128))
        print('Perturbation probes completed',step,flush=True)
    # Interpolate across the observed crossing without taking optimizer steps.
    alphas=np.linspace(-1,2,121)
    interpolation=trajectory[first-1]+torch.tensor(alphas[:,None],dtype=torch.float32)*(trajectory[first]-trajectory[first-1])
    ie,il=batch_stats(interpolation,x,y)
    im=[bounds(state(v))[0] for v in interpolation]
    report=dict(reference_max_abs_difference=deviation,first_perfect_train_and_screen=first,
                first_positive_certificate=cert,pca_variance=variance,rows=rows,robustness=robustness,
                interpolation=dict(alpha=alphas.tolist(),errors=ie.tolist(),mse=il.tolist(),certified_margin=im),
                scope='One selected successful seed. Exact rational interval bounds use stored weights as real numbers; nonpositive bound is inconclusive. PCA and perturbations use raw Euclidean weight coordinates.')
    (OUT/'analysis.json').write_text(json.dumps(report,indent=2))
    np.savez(OUT/'geometry.npz',projection=projection,axes=axes,center=center,grid=grid,errors=errors.reshape(41,41),loss=losses.reshape(41,41))
    plot(report,trajectory.numpy(),projection,grid,errors.reshape(41,41),losses.reshape(41,41))


def plot(report,weights,projection,grid,errors,losses):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    first=report['first_perfect_train_and_screen']; cert=report['first_positive_certificate']
    rows=report['rows'];steps=[r['step'] for r in rows]
    ax=axs[0,0]
    for key,label in [('train_errors','Train / 2,048 bits'),('monitor_errors','Screen / 6,400 bits')]:
        ax.plot(steps,[r[key] for r in rows],label=label)
    ax.set(yscale='symlog',xlabel='Optimizer update',ylabel='Misclassified bits',title='A. Predictions cross the threshold');ax.legend(fontsize=8)
    ax=axs[0,1]
    names=['enc bit','enc history','enc head','L to A','L to B','C to A','C to B','R to A','R to B','head A','head B']
    for i in range(11):ax.plot(weights[:,i],lw=1,label=names[i])
    ax.axvline(first,color='black',ls=':',label=f'First perfect: {first}')
    ax.set(xlabel='Optimizer update',ylabel='Stored weight value',title='B. All eleven weights');ax.legend(ncol=3,fontsize=7)
    ax=axs[0,2]
    for k,label in [('monitor_margin','Finite screen'),('certified_margin','All-length lower bound')]:
        ax.plot(steps,[r[k] for r in rows],label=label)
    ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Optimizer update',ylabel='Signed decision margin',title='C. Correctness gains a margin');ax.legend(fontsize=8)
    ax=axs[1,0];sc=ax.scatter(projection[:,0],projection[:,1],c=np.arange(len(weights)),s=4,cmap='viridis')
    ax.scatter(*projection[first],marker='*',s=120,color='red',label='First perfect')
    ax.set(xlabel='PC1 (raw weight units)',ylabel='PC2 (raw weight units)',title=f'D. Weight trajectory ({sum(report["pca_variance"]):.1%} variance)');ax.legend(fontsize=8)
    fig.colorbar(sc,ax=ax,label='Optimizer update')
    ax=axs[1,1];im=ax.imshow(errors,origin='lower',extent=[grid[0],grid[-1],grid[0],grid[-1]],aspect='auto',cmap='magma_r')
    if errors.min()==0 and errors.max()>0:ax.contour(grid,grid,errors,levels=[.5],colors='cyan',linewidths=1)
    ax.plot(0,0,'w+',ms=10);ax.set(xlabel='Displacement along PC1 (L2 units)',ylabel='Displacement along PC2 (L2 units)',title='E. Local slice at first perfect checkpoint')
    fig.colorbar(im,ax=ax,label='Train errors / 2,048 bits')
    ax=axs[1,2]
    for step in dict.fromkeys([first-1,first,cert,1250,2000]):
        rr=[r for r in report['robustness'] if r['step']==step]
        ax.plot([r['radius'] for r in rr],[r['certified_fraction'] for r in rr],label=f'Step {step}')
    ax.set(xscale='log',xlabel='Absolute L2 weight perturbation',ylabel='Fraction certified correct (128 directions)',ylim=(-.03,1.03),title='F. Size of the certified neighborhood');ax.legend(fontsize=8)
    fig.suptitle('Rule 30 crystallization: one successful 11-parameter logic trajectory',fontsize=16)
    fig.savefig(OUT/'weight_space.png',dpi=170);fig.savefig(OUT/'weight_space.pdf');plt.close(fig)


if __name__=='__main__':main()
