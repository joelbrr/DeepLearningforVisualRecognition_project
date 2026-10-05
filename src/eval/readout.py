"""Official vs aggregated readout for 1000-class models (D-007 sensitivity check).

    python -m src.eval.readout E001-rn50-in1k-v1 [E003-...]

Official: IN-9 class of the ImageNet argmax; unmapped ImageNet classes count as wrong.
Aggregated: argmax over the 9 IN-9 probabilities (softmax summed over each class's
ImageNet members), so the model can never "escape" to an unmapped class. Note that
classes with many members (dog: 116) get a prior boost under this readout.

Recomputed from stored predictions; writes results/runs/<run_id>/readout.csv.
"""
import sys

import pandas as pd

from src.data.variants import VARIANTS
from src.eval import log


def readout(run_id):
    run_dir = log.ROOT / 'results' / 'runs' / run_id
    p = pd.read_csv(run_dir / 'predictions.csv.gz')
    prob_cols = sorted((c for c in p.columns if c[0] == 'p' and c[1:].isdigit()), key=lambda c: int(c[1:]))
    p['pred_agg'] = p[prob_cols].to_numpy().argmax(1)
    table = (p.assign(official=p['pred'] == p['label'],
                      aggregated=p['pred_agg'] == p['label'],
                      unmapped=p['pred'] == -1)
             .groupby('variant')[['official', 'aggregated', 'unmapped']].mean().mul(100))
    table = table.loc[[v for v in VARIANTS if v in table.index]].round(2)
    gaps = table.loc['mixed_same'] - table.loc['mixed_rand']
    table.loc['bg_gap'] = [gaps['official'], gaps['aggregated'], float('nan')]
    table.to_csv(run_dir / 'readout.csv')
    return table


if __name__ == '__main__':
    for run_id in sys.argv[1:]:
        print(f'== {run_id}\n{readout(run_id).to_string()}\n')
