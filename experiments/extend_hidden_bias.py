"""Continue fitted tied-hidden models and matched free-bias controls to 100k."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from experiments.hidden_bias_factorial import trial


def main():
    root=Path('runs/hidden_bias_extended')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[]
    for bias,activation in [('tied','relu'),('free','relu'),('free','clipped')]:
        for seed in [2,3,4]:
            name=f'{bias}_{activation}_lr0.003_s{seed}'
            source=Path('runs/hidden_bias_factorial')/name
            c=json.loads((source/'config.json').read_text())
            c.update(steps=100000,out=str(root/name),resume_from=str(source/'step_010000.pt'),checkpoint_every=5000)
            configs.append(c)
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        purpose='Test delayed generalization beyond the 10k ablation budget.',
        continuation='Restore model, AdamW moments, step counters and RNG. Keep lr=0.003, weight decay=0.03, full batch, split and objective unchanged.',
        scope='Logical AND hidden layer with free linear head; not a fully logical AND/OR network.',
        omitted='Tied clipped-ReLU duplicates omitted because all six original paired final states matched bitwise; tied ReLU implements the bounded-input AND forward computation.',
        monitoring='Every 100 updates; full optimizer checkpoints every 5000 and at first 99%/100% accuracy crossings. Preserve original 10k evidence and link source hashes.',
        interpretation='Three paired seeds on one split; monitor whether held-out success persists, not just a single perfect checkpoint.'),indent=2))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(trial,configs))
    from analysis.hidden_bias_extended import main as summarize
    summarize()


if __name__=='__main__':
    main()
