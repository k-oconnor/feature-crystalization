"""Native CNF comparison with archived DNF and separately labeled dual controls."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_rows(path):
    rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def main():
    root=Path('runs/cnf_comparison')
    plan=json.loads((root/'plan.json').read_text())
    sources=[dict(label='dnf',loss=c['loss'],path=c['source']) for c in plan['controls']]
    sources += [dict(label='cnf' if c['polarity']=='native' else 'dual_control',loss=c['loss'],path=c['out']) for c in plan['configs']]
    records=[]
    for source in sources:
        p=Path(source['path']);rows=read_rows(p/'metrics.jsonl')
        if not rows:
            continue
        first=next((r['step'] for r in rows if r['train_errors']==0),None)
        tail=len(rows)
        while tail>0 and rows[tail-1]['train_errors']==0:
            tail-=1
        record=dict(**source,complete=(p/'summary.json').exists(),latest=rows[-1],
                    first_train_perfect=first,perfect_train_since=rows[tail]['step'] if tail<len(rows) else None,
                    first_heldout_perfect=next((r['step'] for r in rows if r['heldout_errors']==0),None),
                    imperfect_checks_after_first=sum(r['train_errors']>0 for r in rows if first is not None and r['step']>first),rows=rows)
        if record['complete']:
            checkpoint=p/'step_050000.pt'
            record['final_checkpoint_sha256']=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        records.append(record)
    equivalences=[]
    for loss in ['temperature_ce','temperature_ce_guard']:
        paired={r['label']:r for r in records if r['loss']==loss}
        if 'dnf' in paired and 'dual_control' in paired:
            a={r['step']:r for r in paired['dnf']['rows']}
            b={r['step']:r for r in paired['dual_control']['rows']}
            common=sorted(a.keys()&b.keys())
            equivalences.append(dict(loss=loss,through_step=common[-1],
                initial_loss_difference=abs(a[0]['train_loss']-b[0]['train_loss']),
                max_train_accuracy_difference=max(abs(a[k]['train_accuracy']-b[k]['train_accuracy']) for k in common),
                max_heldout_accuracy_difference=max(abs(a[k]['heldout_accuracy']-b[k]['heldout_accuracy']) for k in common)))
    replications=[]
    rep_rows=[]
    paths=[(2,root/'cnf_native_temperature_ce_guard')]
    rep_root=Path('runs/cnf_replication')
    if (rep_root/'plan.json').exists():
        paths += [(c['seed'],Path(c['out'])) for c in json.loads((rep_root/'plan.json').read_text())['configs']]
    for seed,path in paths:
        rows=read_rows(path/'metrics.jsonl')
        if not rows:
            continue
        tail=len(rows)
        while tail>0 and rows[tail-1]['train_errors']==0 and rows[tail-1]['heldout_errors']==0:
            tail-=1
        replications.append(dict(seed=seed,path=str(path),complete=(path/'summary.json').exists(),latest=rows[-1],
            first_train_perfect=next((r['step'] for r in rows if r['train_errors']==0),None),
            first_heldout_perfect=next((r['step'] for r in rows if r['heldout_errors']==0),None),
            jointly_perfect_since=rows[tail]['step'] if tail<len(rows) else None))
        rep_rows.append((seed,rows))
    report=dict(new_runs_complete=sum(r['complete'] for r in records if r['label']!='dnf'),new_runs_planned=4,
                records=[{k:v for k,v in r.items() if k!='rows'} for r in records],
                guarded_native_replications=replications,
                float32_equivalent_control_trajectory_comparison=equivalences,
                scope='Single seed and split. Native CNF targets class support directly. Dual controls complement output and negate hidden W to match DNF in real arithmetic; float32 trajectories may diverge.')
    (root/'report.json').write_text(json.dumps(report,indent=2))
    fig,axes=plt.subplots(3,2,figsize=(13,11),sharex=True)
    colors={'dnf':'#2563eb','cnf':'#e66c24','dual_control':'#009d77'}
    for col,loss in enumerate(['temperature_ce','temperature_ce_guard']):
        for record in records:
            if record['loss']!=loss:
                continue
            rows=record['rows'];label=record['label'];style='--' if label=='dual_control' else '-'
            for row,key in enumerate(['train_accuracy','heldout_accuracy','train_loss']):
                factor=100 if row<2 else 1
                axes[row,col].plot([r['step'] for r in rows],[factor*r[key] for r in rows],color=colors[label],ls=style,label=label)
        axes[0,col].set_title('Temperature CE'+(' + mirrored guard' if loss.endswith('guard') else ''))
        for row in range(3):
            axes[row,col].grid(alpha=.2)
            if row<2:
                axes[row,col].set_ylim(-2,102)
        axes[0,col].legend()
    axes[0,0].set_ylabel('Train accuracy (%)')
    axes[1,0].set_ylabel('Held-out accuracy (%)')
    axes[2,0].set_ylabel('Training objective')
    fig.supxlabel('Optimizer updates')
    fig.suptitle(f'DNF vs CNF: {report["new_runs_complete"]}/4 new runs complete; archived DNF controls\nSame seed 2, widths, initialization scales, lr 0.0003, temperature 0.1; true gradients')
    fig.tight_layout(rect=(0,.02,1,.94))
    fig.savefig(root/'curves.png',dpi=170)
    fig.savefig(root/'curves.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharex=True,sharey=True)
    for seed,rows in rep_rows:
        for ax,split in zip(axes,['train','heldout']):
            ax.plot([r['step'] for r in rows],[100*r[split+'_accuracy'] for r in rows],label=f'seed {seed}')
            ax.set_title(split+' accuracy')
    for ax in axes:
        ax.set_ylim(-2,102)
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('Guarded native CNF replications | original shared split, three initialization seeds')
    fig.supxlabel('Optimizer updates')
    fig.supylabel('Accuracy (%)')
    fig.tight_layout(rect=(0,.02,1,.92))
    fig.savefig(root/'replications.png',dpi=170)
    fig.savefig(root/'replications.pdf')
    for r in records:
        print(r['label'],r['loss'],r['latest']['step'],round(r['latest']['train_accuracy'],4),round(r['latest']['heldout_accuracy'],4),'first fit',r['first_train_perfect'])
    for r in replications:
        print('replication',r['seed'],r['latest']['step'],round(r['latest']['heldout_accuracy'],4),'first perfect heldout',r['first_heldout_perfect'])


if __name__=='__main__':
    main()
