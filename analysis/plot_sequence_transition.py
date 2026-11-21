"""Export scientific figures from saved measurements, without rerunning training."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.sequence_transition import ROOT

rows={}
for stage in ['coarse','fine','unit']:
    for line in (ROOT/stage/'metrics.jsonl').read_text().splitlines():
        r=json.loads(line);rows[r['step']]=r
rows=[rows[k] for k in sorted(rows)]
summary=json.loads((ROOT/'summary.json').read_text())
fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for key,label in [('train','Train: all 256 length-8 strings'),('test1000','Fixed test: 1,000 length-1,000 strings')]:
    axs[0,0].plot([r['step'] for r in rows],[r[key]['bit_accuracy'] for r in rows],'.-',label=label)
    near=[r for r in rows if 470<=r['step']<=510]
    axs[0,1].plot([r['step'] for r in near],[r[key]['min_margin'] for r in near],'.-',label=label)
axs[0,0].set(title='Classification improves during training',ylabel='Bit accuracy',xlabel='Optimizer step')
axs[0,0].legend(fontsize=8)
axs[0,1].axhline(0,color='black',linewidth=.7)
axs[0,1].set(title='Last classification-margin crossing',ylabel='Minimum signed margin from 0.5',xlabel='Optimizer step')
for i in [0,4]:
    axs[1,0].plot([r['step'] for r in rows],[r['test1000']['patterns'][i]['mean_prediction'] for r in rows],label=f'{i:03b} mean')
    axs[1,0].fill_between([r['step'] for r in rows],[r['test1000']['patterns'][i]['min_prediction'] for r in rows],
                          [r['test1000']['patterns'][i]['max_prediction'] for r in rows],alpha=.15)
axs[1,0].axhline(.5,color='black',linewidth=.7)
axs[1,0].set(title='Two late-error neighborhoods (shading: full range)',ylabel='Prediction',xlabel='Optimizer step')
axs[1,0].legend()
mechanism=json.loads((ROOT/'mechanism.json').read_text())
for step in [str(mechanism['before']),str(mechanism['after']),'800']:
    pats=mechanism['checkpoints'][step]['counterfactual']['patterns']
    axs[1,1].plot([p['pattern'] for p in pats],[p['mean'] for p in pats],'.-',label=f'Step {step}')
axs[1,1].plot(range(8),[0,1,1,1,1,0,0,0],'kx',label='Rule-30 target')
axs[1,1].axhline(.5,color='black',linewidth=.7)
axs[1,1].set(title='Fixed neighborhood, randomized distant context',ylabel='Mean prediction',xlabel='Left / center / right bits')
axs[1,1].legend(fontsize=8)
fig.suptitle('Seed 0: Rule-30 logic network, 99,992 parameters\nTwo optimizer steps per epoch; fixed finite monitoring set')
fig.savefig(ROOT/'transition.png',dpi=180)
fig.savefig(ROOT/'transition.pdf')
