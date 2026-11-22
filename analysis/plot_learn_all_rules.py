"""Raw learning curves for the shared elementary-CA rule interpreter."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

ROOT=Path('runs/learn_all_rules')
GROUPS=[('logic_w8','Logic · 99 weights'),('logic_w32','Logic · 387 weights'),
        ('mlp_w8','MLP · 110 parameters'),('mlp_w32','MLP · 422 parameters')]
COLORS=['#0072b2','#d55e00','#009e73','#cc79a7']


def base(ax):
    ax.set_xscale('symlog',linthresh=1000);ax.set_xlim(0,100000)
    ax.set_xticks([0,1000,10000,100000]);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1000:g}k'))
    for x in [20000,50000,80000]:ax.axvline(x,color='#777777',lw=.7,ls=':',alpha=.5)
    ax.grid(alpha=.15);ax.set_xlabel('Optimizer updates (linear to 1k, then log)')


def loss_axis(ax):
    ax.set_yscale('symlog',linthresh=1e-10);ax.set_ylim(0,1)
    ax.set_yticks([0,1e-8,1e-6,1e-4,1e-2,1]);ax.set_ylabel('Mean squared error')


def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(ROOT/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    data={g:[json.loads(s) for s in (ROOT/g/'metrics.jsonl').read_text().splitlines()] for g,_ in GROUPS}
    summary={};fig,axes=plt.subplots(2,4,figsize=(18,9),sharex=True,sharey='row')
    for col,(group,title) in enumerate(GROUPS):
        rows=data[group];assert rows[-1]['step']==100000
        x=[r['step'] for r in rows];summary[group]=[]
        for seed,color in enumerate(COLORS):
            trials=[next(t for t in r['trials'] if t['seed']==seed) for r in rows]
            for key,ls in [('train','--'),('held','-')]:
                axes[0,col].plot(x,[t[key]['mse'] for t in trials],color=color,ls=ls,lw=1.2,alpha=.9)
            counts=[sum(all(t[k]['errors_by_rule'][rule]==0 for k in ['train','held','long']) for rule in range(256)) for t in trials]
            axes[1,col].plot(x,counts,color=color,lw=1.4,marker='.',ms=2)
            good=[step for step,count in zip(x,counts) if count==256]
            summary[group].append(dict(seed=seed,first_all_monitors_perfect=good[0] if good else None,
                final_rules_passing_all_monitors=counts[-1]))
        axes[0,col].set_title(title);loss_axis(axes[0,col]);axes[1,col].set_ylim(-5,261)
        axes[1,col].set_yticks([0,64,128,192,256]);axes[1,col].set_ylabel('Rules with zero errors on all three sets')
        for ax in axes[:,col]:base(ax)
    legend=[Line2D([0],[0],color=c,label=f'Seed {i}') for i,c in enumerate(COLORS)]
    legend += [Line2D([0],[0],color='#444444',ls='--',label='Training MSE'),Line2D([0],[0],color='#444444',label='Held-out MSE')]
    fig.legend(handles=legend,loc='upper center',ncol=6,bbox_to_anchor=(.5,.945),frameon=False)
    fig.suptitle('Learning one interpreter for all 256 elementary CA rules',fontsize=18,y=.99)
    fig.text(.5,.015,'Raw evaluations every 1,000 updates; no smoothing. Loss axis is linear below 1e−10, logarithmic above, including zero. Dotted lines: learning-rate drops at 20k, 50k, 80k.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.87,bottom=.11,wspace=.19,hspace=.37)
    save(fig,'learning_curves_all')
    rows=data['logic_w8'];x=[r['step'] for r in rows];trials=[r['trials'][1] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(13,5.6))
    for key,color,label in [('train',COLORS[0],'Train: 32 strings per rule'),('held',COLORS[1],'Held-out: 224 strings per rule'),('long',COLORS[2],'Monitor: one 64-cell row per rule')]:
        axes[0].plot(x,[t[key]['mse'] for t in trials],color=color,label=label,lw=1.5)
        axes[1].plot(x,[100*t[key]['bit_errors']/t[key]['bits'] for t in trials],color=color,lw=1.5)
    for ax in axes:base(ax);ax.axvline(2000,color='#777777',ls='--',lw=.8)
    loss_axis(axes[0]);axes[0].set_title('Output MSE continues to decrease')
    axes[1].set_yscale('symlog',linthresh=.01);axes[1].set_ylim(0,60)
    axes[1].set_yticks([0,.01,.1,1,10,50]);axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
    axes[1].set_ylabel('Output-bit error (%)');axes[1].set_title('All three sets first pass at sampled update 2k')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.91),fontsize=9,frameon=False)
    fig.suptitle('The successful 99-weight logic interpreter · seed 1',fontsize=16,y=.99)
    fig.text(.5,.015,'Selected successful seed, not an average. Binary decision accuracy and continuous output loss are different measurements. Monitoring curves are not rollout certificates.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.76,bottom=.16,wspace=.25);save(fig,'learning_curves_99_weights')
    (ROOT/'curve_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
