"""Rebuild numerical summaries from newly generated supporting-study results.

Usage: python -m analysis.supporting --input-dir outputs/supporting
    --output-dir outputs/analysis/supporting
"""
import argparse
from pathlib import Path
from utils.io import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from analysis.fixed_profiles import analyze_fixed
    from analysis.generation import analyze
    analyze_fixed(args.input_dir, args.output_dir)
    analyze(args.input_dir, args.output_dir)
    if (args.input_dir / 'probes').exists():
        from analysis.actual_prefix import summarize_followup
        cases = read_json(args.input_dir / 'cases.json')
        skipped = read_json(args.input_dir / 'skipped.json')
        causal_ids = read_json(args.input_dir / 'causal_ids.json')
        causal = [c for c in cases if c['id'] in causal_ids]
        summarize_followup(args.input_dir, args.output_dir, cases, causal, skipped)
if __name__ == '__main__':
    main()
