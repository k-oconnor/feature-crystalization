"""Scientific figures for the per-update learned interpreter dissection."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis.rule_interpreter_mechanism import contributions
from models.universal_ca import UniversalCA

ROOT=Path('runs/rule_interpreter_crystallization')


def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(ROOT/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    rows=json.loads((ROOT/'trajectory.json').read_text());report=json.loads((ROOT/'analysis.json').read_text())
    c=json.loads((ROOT/'clause_trajectory.json').read_text());x=np.arange(len(rows))
    weights=torch.load(ROOT/'trajectory.pt',weights_only=True)['weights'].numpy().astype(float)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for b,color in [(0,'#0072b2'),(1,'#d55e00')]:
        from fractions import Fraction
        low=[float(Fraction(r['encoder_intervals'][b][0])) for r in rows];high=[float(Fraction(r['encoder_intervals'][b][1])) for r in rows]
        axes[0,0].fill_between(x,low,high,color=color,alpha=.2);axes[0,0].plot(x,low,color=color,label=f'Input bit {b}');axes[0,0].plot(x,high,color=color,lw=.8)
    axes[0,0].axvline(546,color='#555555',ls='--',lw=1);axes[0,0].set(title='Neighbor memory becomes exact at update 546',ylabel='Encoder output bounds over all prior states');axes[0,0].legend()
    axes[0,1].plot(x,[r['bound_min_margin'] for r in rows],color='#0072b2')
    axes[0,1].axhline(0,color='#555555',lw=1);axes[0,1].axvline(1509,color='#555555',ls='--',lw=1)
    axes[0,1].set(title='All-rule decision certificate first passes at 1,509',ylabel='Worst signed decision margin (bound)')
    correct=(np.array(c['errors'])==0).T
    axes[1,0].imshow(correct,aspect='auto',origin='lower',extent=[0,3000,-.5,7.5],cmap='Greys',vmin=0,vmax=1,interpolation='nearest')
    axes[1,0].set_yticks(range(8),[f'Clause {i}: {p:03b} AND r{p}' for i,p in enumerate(c['mapping'])]);axes[1,0].axvline(1509,color='#d55e00',ls='--',lw=1)
    axes[1,0].set(title='Individual clause predicates finish aligning at 1,969',ylabel='Black = all 2,048 Boolean cases match')
    window=np.arange(1490,1526);values=[]
    for step in window:
        v=weights[step];values.append(min(1,contributions(v[3:91].reshape(11,8),v[91:99])[150*8+4].sum()))
    axes[1,1].plot(window,values,'o-',color='#0072b2',ms=3);axes[1,1].axhline(.5,color='#555555',ls='--');axes[1,1].axvline(1509,color='#555555',ls=':',lw=1)
    axes[1,1].set(title='Last error: Rule 150, neighborhood 100 → 1',ylabel='Network output (decision threshold = 0.5)')
    for ax in axes.flat:ax.set_xlabel('Optimizer update');ax.grid(alpha=.12)
    fig.suptitle('Learned CA interpreter: memory → correct computation → clause alignment',fontsize=16,y=.99)
    fig.text(.5,.01,'Seed 1 · 99 weights · every update replayed; exact matches at 0/1k/2k/3k. Certificate uses exact rational arithmetic; plotted margins and clause timelines use float64.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.95));save(fig,'formation')
    ck=torch.load('runs/learn_all_rules/logic_w8/step_100000.pt',weights_only=True)
    learned=ck['params'][2][1].numpy();heads=ck['params'][3][1].numpy().T
    order=np.argsort(c['mapping']);learned=np.concatenate([learned[:,order],heads[:,order]],axis=0)
    wsp=UniversalCA();reference=np.concatenate([wsp.decoder.clause_weights.numpy(),wsp.decoder.head_weights.numpy().T],axis=0)
    fig,axs=plt.subplots(1,2,figsize=(12,7),layout='constrained')
    for ax,matrix,title in zip(axs,[reference,learned],['WSP construction','Learned at 100k · columns reordered by function']):
        im=ax.imshow(matrix,cmap='RdBu_r',vmin=-1.5,vmax=1.5,aspect='auto')
        ax.set_xticks(range(8),[f'{i:03b}' for i in range(8)]);ax.set_yticks(range(12),['L','C','R']+[f'r{i}' for i in range(8)]+['OR head'])
        ax.set(title=title,xlabel='Neighborhood assigned to clause',ylabel='Input weight / output-head weight')
    fig.colorbar(im,ax=axs,label='Signed weight');fig.suptitle('Same Boolean clause predicates; different continuous weights',fontsize=15)
    save(fig,'wsp_weight_comparison')


if __name__=='__main__':main()
