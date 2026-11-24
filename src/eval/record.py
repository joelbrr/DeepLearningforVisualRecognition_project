"""Add runs evaluated elsewhere (e.g. on Kaggle) to results/experiments.csv.

    python -m src.eval.record E007-... [E008-...]

Reads results/runs/<run_id>/metrics.json, written by evaluate.save_run(record=False).
"""
import json
import sys

import pandas as pd

from src.eval import log


def main(run_ids):
    for run_id in run_ids:
        run = log.ROOT / 'results' / 'runs' / run_id
        m = json.loads((run / 'metrics.json').read_text())
        # Runs saved before these columns existed all used the standard 224-pixel test set
        m['meta'].setdefault('test_size', 224)
        m['meta'].setdefault('test_erode', 0)
        if (run / 'gradcam.json').exists():  # written by src.eval.gradcam (D-020)
            gradcam = json.loads((run / 'gradcam.json').read_text())['summary']
            m['summary']['mask_energy'] = gradcam['original']['mask_energy']
        log.record_run(m['meta'], m['summary'], pd.DataFrame(m['per_class']))
        print(f'recorded {run_id}')


if __name__ == '__main__':
    main(sys.argv[1:])
