"""Rebuild A/B tables with original prefix/seed averaging and paired intervals.

Usage: python -m analysis.aggregate --input-dir outputs/rq1 --output-dir outputs/analysis/rq1
The shared bootstrap stream uses seed 700 and 3,000 resamples; n<8 has no CI.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from utils.io import read_json, save_table, write_json
from analysis.statistics import questions, pool


def summarize_frames(s, layers, part, sizes, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def save(df, name):
        save_table(df, out / (name + '.csv'))
        return df
    assert not s.duplicated(['job', 'seed', 'eps', 'arm', 'alpha', 'loop']).any()
    assert np.allclose(s.distance / s.initial, s.gain, rtol=1e-05)
    save(s, 'trajectories')
    shared = [
        'job',
        'id',
        'dataset',
        'input_hash',
        'seed',
        'eps',
        'alpha',
        'loop',
        'kick_hash',
        'gain',
        'distance',
        'initial',
        'clean_nll',
    ]
    save(s[s.arm == 'base'][shared], 'shared_baseline')
    metrics = [
        'gain',
        'final_distance_gain',
        'site_distance_gain',
        'downstream_gain',
        'upstream_gain',
        'step_gain',
        'proposal_gain',
        'raw_step_gain',
        'signed_step',
        'step_cos',
        'initial_cos',
        'raw_cos',
        'raw_signed',
        'predicted_gain',
        'mix_residual',
        'clean_nll',
        'kick_nll',
        'nll_cost',
        'nll_drift',
        'clean_margin',
        'kick_margin',
        'pre_relative',
        'post_relative',
        'rms_relative_ratio',
        'rms_absolute_ratio',
        'rms_angle_ratio',
        'pre_angle',
        'post_angle',
    ]
    curves = save(pool(s[s.loop > 4], ['eps', 'alpha', 'arm', 'loop'], metrics), 'curves')
    end = s[s.loop == 8].copy()
    save(questions(end, ['eps', 'alpha', 'arm'], metrics), 'per_question')
    wide = end.pivot(
        index=['dataset', 'id', 'job', 'pilot', 'eps', 'seed'],
        columns=['arm', 'alpha'],
        values='gain',
    )
    rng = np.random.default_rng(700)
    rows = []

    def compare(g, which, arm, effect, series):
        x = series.dropna().groupby(level=['id', 'job']).mean().groupby(level='id').mean().to_numpy()
        if not len(x):
            return
        lo = hi = np.nan
        if len(x) >= 8:
            lo, hi = np.quantile(rng.choice(x, (3000, len(x))).mean(1), [0.025, 0.975])
        rows.append(dict(
            dataset=ds,
            eps=ep,
            subset=which,
            arm=arm,
            contrast=effect,
            n=len(x),
            mean=x.mean(),
            median=np.median(x),
            positive=int((x > 0).sum()),
            ci_low=lo,
            ci_high=hi,
        ))
    for (ds, ep), group in wide.groupby(level=['dataset', 'eps']):
        for which, g in [
            ('all', group),
            ('excluding_pilot', group[~group.index.get_level_values('pilot')]),
        ]:
            if g.empty:
                continue
            for arm in g.columns.get_level_values(0).unique():
                compare(g, which, arm, 'native_minus_damped', g[arm, 1.0] - g[arm, 0.3])
                compare(g, which, arm, 'native_minus_one', g[arm, 1.0] - 1)
                if arm == 'base':
                    continue
                ref = 'middle' if arm == 'mid_map' else 'base'
                x = g[ref, 1.0] - g[arm, 1.0]
                y = g[ref, 0.3] - g[arm, 0.3]
                compare(g, which, arm, ref + '_minus_arm_native', x)
                compare(g, which, arm, ref + '_minus_arm_damped', y)
                compare(g, which, arm, 'difference_in_reductions', x - y)
            if part == 'B':
                for al in [1.0, 0.3]:
                    for k in ['first', 'early', 'evidence', 'random_site', 'middle']:
                        compare(
                            g,
                            which,
                            k,
                            'matched_site_minus_final_' + str(al),
                            g[k, al] - g['final', al],
                        )
    contrasts = save(pd.DataFrame(rows), 'paired_intervals')
    layer = pd.concat(layers, ignore_index=True)
    layer['growth'] = (layer.outgoing - layer.incoming) / layer.initial
    ly = save(
        pool(
            layer,
            ['arm', 'alpha', 'eps', 'loop', 'layer'],
            [
                'growth',
                'att_signed',
                'mlp_signed',
                'att_response',
                'mlp_response',
                'relative',
                'angular',
            ],
        ),
        'layer_means',
    )
    return (curves, contrasts, ly)


def aggregate(root, output):
    root, output = (Path(root), Path(output))
    manifest = read_json(root / 'manifest.json')
    frames, layers = ([], [])
    for path in sorted((root / 'shards').glob('*')):
        if not path.is_dir() or path.name.endswith('.partial'):
            continue
        meta = read_json(path / 'meta.json')
        from utils.io import sha
        assert meta['key'] == sha(manifest)
        for name, expected in meta['files'].items():
            import hashlib
            assert hashlib.sha256((path / name).read_bytes()).hexdigest() == expected
        assert meta['job'] in manifest['jobs']
        frame = pd.read_csv(path / 'states.csv')
        assert len(frame) == len(meta['arms']) * len(manifest['probe']['sizes']) * 10
        frames.append(frame)
        layer = pd.read_csv(path / 'layers.csv')
        layers.append(layer.assign(
            job=meta['job']['job'],
            dataset=meta['job']['dataset'],
            id=meta['job']['id'],
        ))
    if not frames:
        raise ValueError('No complete checkpoints')
    print(f"Coverage: {len(frames)}/{len(manifest['jobs']) * len(manifest['probe']['seeds'])} prefix/seed checkpoints")
    summarize_frames(
        pd.concat(frames, ignore_index=True),
        layers,
        manifest['probe']['part'],
        manifest['probe']['sizes'],
        output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    aggregate(args.input_dir, args.output_dir)
if __name__ == '__main__':
    main()
