"""Paired BG-Gap difference between recorded runs.

    python -m src.eval.compare E001-rn50-in1k-v1 E002-rn18-in1k-v1 E003-rn50-in1k-v2

Compares every run against the first one (the reference) and appends the result
to results/comparisons.csv, so the numbers quoted in the report are traceable.
"""
import sys
from datetime import date

import pandas as pd

from src.eval import log
from src.eval.metrics import bg_gap_difference

COMPARISONS_CSV = log.ROOT / 'results' / 'comparisons.csv'


def load(run_id):
    return pd.read_csv(log.ROOT / 'results' / 'runs' / run_id / 'predictions.csv.gz')


def main(reference, others):
    ref = load(reference)
    rows = []
    for run_id in others:
        delta, lo, hi = bg_gap_difference(load(run_id), ref)
        rows.append({'date': date.today().isoformat(), 'run': run_id, 'reference': reference,
                     'delta_bg_gap': round(delta, 2), 'ci_low': round(lo, 2), 'ci_high': round(hi, 2)})
        print(f'BG-Gap({run_id}) - BG-Gap({reference}) = {delta:+.2f} pp, paired 95% CI [{lo:+.2f}, {hi:+.2f}]')
    new = pd.DataFrame(rows)
    if COMPARISONS_CSV.exists():
        old = pd.read_csv(COMPARISONS_CSV)
        keep = ~old.set_index(['run', 'reference']).index.isin(new.set_index(['run', 'reference']).index)
        new = pd.concat([old[keep], new])
    new.to_csv(COMPARISONS_CSV, index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
