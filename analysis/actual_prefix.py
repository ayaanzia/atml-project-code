"""Original actual-prefix summaries with strict replay and score-matched sensitivity sets."""
import numpy as np
import pandas as pd
from utils.io import read_json, save_json


def summarize_followup(root, output, cases, causal, skipped):
    p = [read_json(f) for f in sorted((root / 'probes').glob('*.json'))]
    t = [read_json(f) for f in sorted((root / 'interventions').glob('*.json'))]
    rows = [dict(
        id=c['id'],
        group=c['group'],
        position=c['position'],
        replay_match=c['replay_match'],
        **r,
    ) for c in p for r in c['rows']]
    tr = [dict(
        id=c['id'],
        group=c['group'],
        replay_match=c['replay_match'],
        **r,
    ) for c in p for r in c['trajectory']]
    if rows:
        d = pd.DataFrame(rows)
        d.to_csv(output / 'signed_gain_per_question.csv', index=False)
        pd.DataFrame(tr).to_csv(output / 'native_branch_margins.csv', index=False)
        s = d[d.replay_match].copy()
        if len(s):
            s['above_one'] = (s.signed_gain > 1).astype(float)
            s['negative'] = (s.signed_gain < 0).astype(float)
            cols = ['group', 'alpha', 'from_loop', 'direction', 'scale']
            m = [
                'signed_gain',
                'norm_gain',
                'raw_signed_gain',
                'above_one',
                'negative',
                'branch_projection',
            ]
            s.groupby(cols)[m].agg(['mean', 'median', 'count']).to_csv(output / 'signed_gain_by_group.csv')
            paired = []
            for kk, g in s.groupby(['group', 'from_loop', 'direction', 'scale']):
                a = g[g.alpha == 1].set_index('id')
                b = g[g.alpha == 0.3].set_index('id')
                ids = a.index.intersection(b.index)
                if not len(ids):
                    continue
                for metric in ['signed_gain', 'norm_gain', 'raw_signed_gain']:
                    delta = (b.loc[ids, metric] - a.loc[ids, metric]).to_numpy()
                    ix = np.random.default_rng(42).integers(0, len(delta), (5000, len(delta)))
                    ci = np.quantile(delta[ix].mean(1), [0.025, 0.975])
                    paired.append(dict(
                        zip(['group', 'from_loop', 'direction', 'scale'], kk),
                        metric=metric,
                        n=len(delta),
                        native=float(a.loc[ids, metric].mean()),
                        damped=float(b.loc[ids, metric].mean()),
                        delta=float(delta.mean()),
                        ci_low=float(ci[0]),
                        ci_high=float(ci[1]),
                    ))
            pd.DataFrame(paired).to_csv(output / 'signed_gain_paired.csv', index=False)
            contrast = []
            z = s[(s.alpha == 1) & (s.scale == 0.005) & (s.direction == 'branch')].groupby(['group', 'id'])[['signed_gain', 'norm_gain']].mean().reset_index()
            for metric in ['signed_gain', 'norm_gain']:
                aa = z[z.group == 'deteriorated'][metric].to_numpy()
                bb = z[z.group == 'stable_correct'][metric].to_numpy()
                if len(aa) and len(bb):
                    rng = np.random.default_rng(42)
                    boot = aa[rng.integers(len(aa), size=(5000, len(aa)))].mean(1) - bb[rng.integers(len(bb), size=(5000, len(bb)))].mean(1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    contrast.append(dict(
                        metric=metric,
                        n_failure=len(aa),
                        n_stable=len(bb),
                        failure=float(aa.mean()),
                        stable=float(bb.mean()),
                        delta=float(aa.mean() - bb.mean()),
                        ci_low=float(lo),
                        ci_high=float(hi),
                    ))
            pd.DataFrame(contrast).to_csv(output / 'failure_vs_stable.csv', index=False)
    if t:
        rec = [dict(
            id=c['id'],
            group=c['group'],
            replay_match=c['native_token_replay_match'],
            branch_and_score_match=c['native_branch_and_score_match'],
            archived_native_correct=c['archived_native_correct'],
            arm=k,
            correct=v['robust_correct'],
            margin=v['margin'],
            chosen_early=v['chosen_early'],
            chosen_late=v['chosen_late'],
            requested_dose=sum((x['requested'] for x in v['doses'].values())),
            realized_dose=sum((x['realized'] for x in v['doses'].values())),
        ) for c in t for k, v in c['arms'].items()]
        d = pd.DataFrame(rec)
        d.to_csv(output / 'causal_branch_per_question.csv', index=False)
        d[d.replay_match].groupby(['group', 'arm']).agg(
            n=('id', 'size'),
            correct=('correct', 'sum'),
            margin=('margin', 'mean'),
            early_tokens=('chosen_early', 'sum'),
            realized_dose=('realized_dose', 'mean'),
        ).to_csv(output / 'causal_branch_summary.csv')
        d[d.branch_and_score_match].groupby(['group', 'arm']).agg(
            n=('id', 'size'),
            correct=('correct', 'sum'),
            margin=('margin', 'mean'),
            early_tokens=('chosen_early', 'sum'),
            realized_dose=('realized_dose', 'mean'),
        ).to_csv(output / 'causal_branch_score_matched_sensitivity.csv')
        pairs = []
        from scipy.stats import binomtest
        for group, g in d[d.replay_match].groupby('group'):
            wide = g.pivot(index='id', columns='arm', values='correct').astype(int)
            for a in ['target', 'random', 'uniform']:
                delta = wide[a] - wide['native']
                fix = int((delta == 1).sum())
                br = int((delta == -1).sum())
                pairs.append(dict(
                    group=group,
                    baseline='native',
                    arm=a,
                    n=len(delta),
                    fixes=fix,
                    breaks=br,
                    delta=float(delta.mean()),
                    p=1.0 if fix + br == 0 else float(binomtest(fix, fix + br, 0.5).pvalue),
                ))
            delta = wide['target'] - wide['random']
            fix = int((delta == 1).sum())
            br = int((delta == -1).sum())
            pairs.append(dict(
                group=group,
                baseline='random',
                arm='target',
                n=len(delta),
                fixes=fix,
                breaks=br,
                delta=float(delta.mean()),
                p=1.0 if fix + br == 0 else float(binomtest(fix, fix + br, 0.5).pvalue),
            ))
        pd.DataFrame(pairs).to_csv(output / 'causal_branch_paired.csv', index=False)
    status = dict(
        probe_done=len(p),
        probe_expected=len(cases),
        probe_strict_match=sum((x['replay_match'] for x in p)),
        causal_done=len(t),
        causal_expected=len(causal),
        causal_strict_match=sum((x['native_token_replay_match'] for x in t)),
        no_divergence=len(skipped),
    )
    save_json(output / 'status.json', status)
    print('STATUS', status, flush=True)
