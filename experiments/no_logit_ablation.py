"""Remove only output logit; retain both logical gates and tied biases."""
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
from experiments.gate_constraint_ablation import run


def main():
    root=Path('runs/no_logit_ablation')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[dict(variant=v,lr=lr,seed=2,steps=10000,out=str(root/f'{v}_lr{lr:g}'))
             for v,lr in itertools.product(['logic_no_logit','logic_ste_no_logit'],[.0003,.003,.03])]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        question='Does removing logit while retaining AND/OR forward semantics restore fitting?',
        fixed='Original saved split, embedding and gate initialization, tied biases, full-batch AdamW weight decay 0.03.',
        loss='Cross entropy applied directly to [0,1] truth scores, no logit, temperature or output rescaling.',
        gradient='True clamp versus identity straight-through derivative at both gates.',
        controls='runs/gate_constraint_ablation: logic, logic_ste, raw_head at each matched learning rate.',
        interpretation='Bounded scores have a nonzero CE floor; assess classification errors as well as loss. A 10k single-seed screen is not an impossibility test.'),indent=2))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run,configs))


if __name__=='__main__':
    main()
