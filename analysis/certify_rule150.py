"""Certify learned Rule150 checkpoints and collect reproducible run results."""
import json
from pathlib import Path
import torch
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import all_sequences, elementary_step
from analysis.symbolic_distillation import distill, json_tree


def main():
    torch.set_num_threads(1)
    root = Path('runs/rule150')
    certificates, failures, runs = [], [], []
    for summary in sorted(root.glob('*/summary.json')):
        data = json.loads(summary.read_text())
        rows = [json.loads(line) for line in (summary.parent/'metrics.jsonl').read_text().splitlines()]
        first = next((r['step'] for r in rows if any(t['train_errors'] == t['monitor_errors'] == 0 for t in r['trials'])), None)
        runs.append(dict(run=summary.parent.name, parameters=data['plan']['parameters'],
                         steps=data['completed_steps'], trials=data['trials'], successes=data['successes'],
                         first_perfect_screen=first))
        for checkpoint in sorted(summary.parent.glob('winner_*.pt')):
            kind = data['plan']['configs'][0]['kind']
            try:
                result = distill(kind, checkpoint, rule=150)
                certificates.append(result)
                print(checkpoint, 'CERTIFIED', result['factored_rule'])
            except ValueError as error:
                ck = torch.load(checkpoint, weights_only=True)
                model = make(**ck['config']); model.load_state_dict(ck['model'])
                counterexample = None
                with torch.no_grad():
                    for length in range(1, 13):
                        x = all_sequences(length)
                        prediction = model(x) >= .5
                        target = elementary_step(x, 150).bool()
                        wrong = (prediction != target).nonzero()
                        if len(wrong):
                            i, j = wrong[0].tolist()
                            counterexample = dict(input=x[i].int().tolist(), position=j,
                                                  prediction=int(prediction[i,j]), target=int(target[i,j]))
                            break
                failures.append(dict(checkpoint=str(checkpoint), reason=str(error), counterexample=counterexample))
                print(checkpoint, 'NOT CERTIFIED', error)
    (root/'learned_certificates.json').write_text(json.dumps(json_tree(certificates), indent=2))
    (root/'results.json').write_text(json.dumps(dict(runs=runs, certified=len(certificates),
                                                   certification_failures=failures), indent=2))
    print(json.dumps(runs, indent=2))


if __name__ == '__main__':
    main()
