"""Native CNF plus De Morgan controls against the archived matched DNF trials."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import torch
from experiments.or_semantics_fit import SemanticOR,objective,run


class NormalFormModel(SemanticOR):
    def __init__(self, form='cnf', dual=False, seed=2):
        super().__init__('true',seed)
        self.form,self.dual=form,dual
        if dual:
            assert form=='cnf'
            with torch.no_grad():
                self.w.neg_()

    def stages(self,x):
        x=self.embedding(x).sigmoid().flatten(1)
        if self.form=='dnf':
            z=x@self.w+1-self.w.clamp(min=0).sum(0)
        else:
            z=x@self.w+(-self.w).clamp(min=0).sum(0)
        h=self.clamp(z)
        if self.form=='dnf':
            q=h@self.v+(-self.v).clamp(min=0).sum(0)
        else:
            q=h@self.v+1-self.v.clamp(min=0).sum(0)
        p=self.clamp(q)
        # q stays the native output preactivation for correct diagnostics/guard.
        return (1-p if self.dual else p),z,h,q


def cnf_objective(p,q,y,kind):
    # Mirrored guard: relu((1-q)-1)^2 == relu(-q)^2.
    return objective(p,1-q,y,kind)


def trial(c):
    torch.set_num_threads(1)
    return run(c,model=NormalFormModel('cnf',c['polarity']=='complement',c['seed']),loss_function=cnf_objective)


def main():
    root=Path('runs/cnf_comparison')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[]
    controls=[]
    for loss in ['temperature_ce','temperature_ce_guard']:
        name=f'standard_true_{loss}_lr0.0003'
        controls.append(dict(label='dnf',source=str(Path('runs/or_semantics_extended')/name),loss=loss))
        for polarity in ['native','complement']:
            configs.append(dict(seed=2,initialization='standard',gradient='true',loss=loss,lr=.0003,
                normal_form='cnf',polarity=polarity,output_guard='below_zero',steps=50000,checkpoint_every=5000,
                out=str(root/f'cnf_{polarity}_{loss}')))
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,controls=controls,
        task='Same modulo-53 split, embeddings, 256->128->53 gate widths, 46,336 weights, full-batch AdamW lr0.0003/wd0.03, temperature0.1, true clamp gradients.',
        native='Swap AND->OR for OR->AND with identical initial parameter tensors; high output still means support for class. Output guard reflects to q<0.',
        complement='CNF with hidden W negated, same head V and embedding E, and complemented final truth output. It equals the original DNF in real arithmetic, including the mirrored-guard objective. Label this a control, not native CNF.',
        equivalence='Floating-point arithmetic can break exact trajectory identity. Verify initial forward/loss/gradient equivalence in float64 and report paired trajectory differences.',
        controls_note='Reuse completed original DNF 50k controls rather than rerunning identical training. Single-seed comparison, not a robustness claim.'),indent=2))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(trial,configs))


if __name__=='__main__':
    main()
