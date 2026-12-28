"""Produce question-averaged source/downstream and component tables as CSV and LaTeX.

Usage: python -m analysis.tables --input-dir outputs/analysis/rq1 --output-dir outputs/tables
The original paired_intervals.csv remains the source of contrast uncertainty.
All tables preserve the originating study's question-level analysis.
Final-token downstream gain is marked undefined because no downstream token exists.
"""
import argparse
from pathlib import Path
import pandas as pd
from utils.io import save_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.input_dir / 'per_question.csv'
    if path.exists():
        frame = pd.read_csv(path)
        frame.loc[frame.arm.isin(['final', 'local']), 'downstream_gain'] = float('nan')
        metrics = ['gain', 'site_distance_gain', 'downstream_gain', 'initial_cos']
        table = frame.groupby(['dataset', 'eps', 'alpha', 'arm'])[metrics].mean()
        table['n_questions'] = frame.groupby(['dataset', 'eps', 'alpha', 'arm']).id.nunique()
        table = table.reset_index()
        save_table(table, args.output_dir / 'components_and_sites.csv')
        (args.output_dir / 'components_and_sites.tex').write_text(table.to_latex(index=False, float_format='%.4f'))
    for name in (
        'paired_intervals',
        'generation_paired',
        'causal_branch_paired',
        'failure_vs_stable',
        'signed_projection_paired',
    ):
        path = args.input_dir / (name + '.csv')
        if path.exists():
            frame = pd.read_csv(path)
            save_table(frame, args.output_dir / (name + '.csv'))
            (args.output_dir / (name + '.tex')).write_text(frame.to_latex(index=False, float_format='%.4f'))
if __name__ == '__main__':
    main()
