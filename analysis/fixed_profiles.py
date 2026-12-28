"""Executed fixed-prefix analysis, with original grouping, resampling and correlations.

Historical Experiment-8 correctness-group associations are omitted: those labels
are measurements from a different run. All retained quantities use new results.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from utils.io import read_json, save_table
from analysis.statistics import continuous_pair


def write_if_rows(root, name, rows):
    if len(rows):
        save_table(pd.DataFrame(rows), root / name)


def gather(root, pattern):
    return [read_json(p) for p in sorted(root.glob(pattern))]


def analyze_fixed(root, output):
    profiles = gather(root, 'profiles/*/*.json')
    latent = []
    attention = []
    for rec in profiles:
        common = dict(
            id=rec['id'],
            dataset=rec['dataset'],
            alpha=rec['alpha'],
            rival=rec['rival'],
            runtime_id=rec['runtime_id'],
            archive_group=None,
        )
        for g, q in zip(rec['geometry'], rec['quality']):
            assert g['loop'] == q['loop']
            latent.append(dict(common, **g, **{k: v for k, v in q.items() if k != 'loop'}))
        attention.extend((dict(common, **r) for r in rec['attention']))
    write_if_rows(output, 'latent_per_question_loop.csv', latent)
    write_if_rows(output, 'attention_per_question_loop.csv', attention)
    L = pd.DataFrame(latent)
    A = pd.DataFrame(attention)
    loop_metrics = [
        'raw_norm',
        'accepted_norm',
        'relative_raw',
        'raw_cosine',
        'accepted_cosine',
        'raw_growth',
        'distance_d4',
        'persistence',
        'fluctuation',
        'persistence_fraction',
        'margin',
        'gold_nll',
        'final_nll',
        'final_token_accuracy',
        'open_correct',
        'candidate_correct',
    ]
    attention_metrics = [
        'entropy',
        'max_weight',
        'sink_mass',
        'tv_d4',
        'tv_previous',
        'question_numbers',
        'question_all',
        'gold_ownership',
        'gold_object',
        'rival_object',
        'all_distractors',
    ]
    for df, name, metrics in [(L, 'latent', loop_metrics), (A, 'attention', attention_metrics)]:
        if df.empty:
            continue
        cols = [m for m in metrics if m in df.columns]
        summary = df.groupby(['dataset', 'alpha', 'loop'])[cols].agg(['mean', 'count'])
        summary.columns = ['_'.join(c) for c in summary.columns]
        save_table(summary.reset_index(), output / f'{name}_curves.csv')
        paired = []
        for ds, g in df.groupby('dataset'):
            for a in sorted(g.alpha.unique()):
                if a == 1:
                    continue
                for d in (5, 6, 7, 8):
                    base = g.loc[(g.alpha == 1) & (g.loop == d)]
                    treat = g.loc[(g.alpha == a) & (g.loop == d)]
                    for m in cols:
                        row = continuous_pair(
                            base,
                            treat,
                            m,
                            dataset=ds,
                            baseline_alpha=1,
                            baseline_loop=d,
                            alpha=a,
                            loop=d,
                            comparison='equal_depth',
                        )
                        if row:
                            paired.append(row)
                if a in (0.25, 0.5, 0.75, 0.0):
                    d = round(4 + 4 * a)
                    for m in cols:
                        row = continuous_pair(
                            g.loc[(g.alpha == 1) & (g.loop == d)],
                            g.loc[(g.alpha == a) & (g.loop == 8)],
                            m,
                            dataset=ds,
                            baseline_alpha=1,
                            baseline_loop=d,
                            alpha=a,
                            loop=8,
                            comparison='matched_nominal_step',
                        )
                        if row:
                            paired.append(row)
        write_if_rows(output, f'{name}_paired_effects.csv', paired)
    if not L.empty and (L.dataset == 'semantic').any():
        s = L.loc[L.dataset == 'semantic']
        cols = ['open_correct', 'candidate_correct']
        save_table(
            s.groupby(['alpha', 'loop'])[cols].agg(['sum', 'count', 'mean']).reset_index(),
            output / 'semantic_accuracy_by_loop.csv',
        )
        w = s.loc[(s.alpha == 1) & s.loop.isin([4, 8]) | (s.alpha == 0.3) & (s.loop == 8)].copy()
        w['condition'] = w.apply(
            lambda r: 'native_d4' if r.loop == 4 else 'native_d8' if r.alpha == 1 else 'damp_d8',
            axis=1,
        )
        for metric in cols:
            pivot = w.pivot(index='id', columns='condition', values=metric).dropna()
            if set(['native_d4', 'native_d8', 'damp_d8']) <= set(pivot.columns):
                pivot['category'] = pivot.apply(
                    lambda r: f'{int(r.native_d4)}{int(r.native_d8)}{int(r.damp_d8)}',
                    axis=1,
                )
                save_table(pivot.reset_index(), output / f'semantic_categories_{metric}.csv')
    probes = gather(root, 'perturbation/*/*.json')
    gains = []
    for rec in probes:
        for row in rec['rows']:
            item = dict(
                id=rec['id'],
                dataset=rec['dataset'],
                alpha=rec['alpha'],
                scale=rec['scale'],
                direction=rec['direction'],
                realized=rec['realized'],
                runtime_id=rec['runtime_id'],
                archive_group=None,
                **row,
            )
            item['margin_effect'] = item['margin_kicked'] - item['margin_base']
            gains.append(item)
    write_if_rows(output, 'perturbation_per_question_direction.csv', gains)
    G = pd.DataFrame(gains)
    if not G.empty:
        metrics = [m for m in [
            'gain_local',
            'gain_full',
            'consecutive_alignment',
            'initial_alignment',
            'margin_effect',
            'rival_attention_delta',
        ] if m in G]
        write_if_rows(
            output,
            'perturbation_curves.csv',
            G.groupby(['dataset', 'alpha', 'scale', 'direction', 'loop'])[metrics].mean().reset_index(),
        )
        effects = []
        for (ds, scale, direction), g in G.groupby(['dataset', 'scale', 'direction']):
            for a in [0.3, 0.5]:
                for d in [5, 6, 7, 8]:
                    for m in metrics:
                        row = continuous_pair(
                            g.loc[(g.alpha == 1) & (g.loop == d)],
                            g.loc[(g.alpha == a) & (g.loop == d)],
                            m,
                            dataset=ds,
                            scale=scale,
                            direction=direction,
                            alpha=a,
                            loop=d,
                            baseline_loop=d,
                            comparison='equal_depth',
                        )
                        if row:
                            effects.append(row)
                if a == 0.5:
                    for m in metrics:
                        row = continuous_pair(
                            g.loc[(g.alpha == 1) & (g.loop == 6)],
                            g.loc[(g.alpha == a) & (g.loop == 8)],
                            m,
                            dataset=ds,
                            scale=scale,
                            direction=direction,
                            alpha=a,
                            loop=8,
                            baseline_loop=6,
                            comparison='matched_nominal_step',
                        )
                        if row:
                            effects.append(row)
        write_if_rows(output, 'perturbation_paired_effects.csv', effects)
        if not L.empty:
            corr = []
            for (ds, a, scale, direction), g in G.loc[G.loop == 8].groupby(['dataset', 'alpha', 'scale', 'direction']):
                measure = L.loc[
                    (L.dataset == ds) & (L.alpha == a) & (L.loop == 8),
                    ['id', 'margin'],
                ]
                anchor = L.loc[
                    (L.dataset == ds) & (L.alpha == 1) & (L.loop == 4),
                    ['id', 'margin'],
                ].rename(columns={'margin': 'margin4'})
                xy = g.merge(measure, on='id').merge(anchor, on='id')
                xy['margin_loss'] = xy.margin4 - xy.margin
                for m in ['gain_local', 'gain_full', 'initial_alignment']:
                    valid = xy[[m, 'margin_loss']].dropna()
                    if len(valid) >= 4 and valid[m].nunique() > 1 and (valid.margin_loss.nunique() > 1):
                        r, p = spearmanr(valid[m], valid.margin_loss)
                        corr.append(dict(
                            dataset=ds,
                            alpha=a,
                            scale=scale,
                            direction=direction,
                            n=len(valid),
                            metric=m,
                            spearman=float(r),
                            p_uncorrected=float(p),
                        ))
            write_if_rows(output, 'gain_vs_margin_loss_exploratory.csv', corr)
    causal = gather(root, 'causal/*/*.json')
    edits = []
    edit_gains = []
    for r in causal:
        row = dict(
            id=r['id'],
            mode=r['mode'],
            rival=r['rival'],
            control=r['matched_control'],
            runtime_id=r['runtime_id'],
            mean_dose=float(np.mean([v['mean_dose'] for v in r['doses']])),
            changed_heads=int(sum((v['modified_heads'] for v in r['doses']))),
        )
        for key in ['margin', 'open_correct', 'candidate_correct', 'gold_nll']:
            row['native_' + key] = r['native'][key]
            row['edited_' + key] = r['edited'][key]
            row['delta_' + key] = float(r['edited'][key]) - float(r['native'][key])
        for key in ['rival_object', 'gold_object', 'all_distractors']:
            row['native_' + key] = r['native_attention'][-1][key]
            row['edited_' + key] = r['edited_attention'][-1][key]
            row['delta_' + key] = row['edited_' + key] - row['native_' + key]
        edits.append(row)
        if r['edited_gain']:
            for a, b in zip(r['native_gain'], r['edited_gain']):
                edit_gains.append(dict(
                    id=r['id'],
                    mode=r['mode'],
                    loop=a['loop'],
                    gain_native=a['gain_local'],
                    gain_edited=b['gain_local'],
                    gain_delta=b['gain_local'] - a['gain_local'],
                    gain_full_native=a['gain_full'],
                    gain_full_edited=b['gain_full'],
                ))
    write_if_rows(output, 'causal_per_question.csv', edits)
    write_if_rows(output, 'causal_gain_per_question.csv', edit_gains)
    E = pd.DataFrame(edits)
    if len(E):
        effects = []
        for metric in [c for c in E.columns if c.startswith('delta_')] + ['mean_dose', 'changed_heads']:
            r = continuous_pair(
                E.loc[E['mode'] == 'suppress_control'],
                E.loc[E['mode'] == 'suppress_rival'],
                metric,
                comparison='rival_suppression_minus_control',
            )
            if r:
                effects.append(r)
        write_if_rows(output, 'causal_vs_control_paired.csv', effects)
    if edit_gains:
        E2 = pd.DataFrame(edit_gains)
        effects = []
        for loop, g in E2.groupby('loop'):
            r = continuous_pair(
                g.loc[g['mode'] == 'suppress_control'],
                g.loc[g['mode'] == 'suppress_rival'],
                'gain_delta',
                loop=loop,
                comparison='rival_gain_change_minus_control',
            )
            if r:
                effects.append(r)
        write_if_rows(output, 'causal_gain_vs_control.csv', effects)

    if not G.empty:
        # Post-hoc projection analysis from the CPU report notebook. Its stream
        # and loop ordering are separate from the primary 5,000-draw intervals.
        raw=G.copy()
        assert not raw.duplicated(['id','dataset','alpha','scale','direction','loop']).any()
        raw['signed_gain']=raw.gain_local*raw.initial_alignment
        rng=np.random.default_rng(314159)
        rows=[]
        for (dataset,scale,direction,loop),group in raw.groupby(['dataset','scale','direction','loop']):
            for metric in ['signed_gain','margin_effect']:
                wide=group.pivot(index='id',columns='alpha',values=metric).dropna()
                assert len(wide)>0
                delta=(wide[.3]-wide[1]).to_numpy()
                boot=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(axis=1)
                rows.append([
                    dataset,
                    scale,
                    direction,
                    loop,
                    metric,
                    len(wide),
                    wide[1].mean(),
                    wide[.3].mean(),
                    delta.mean(),
                    *np.quantile(boot,[.025,.975]),
                ])
        save_table(
            pd.DataFrame(
                rows,
                columns=[
                    'dataset',
                    'scale',
                    'direction',
                    'loop',
                    'metric',
                    'n',
                    'native_mean',
                    'damped_mean',
                    'delta',
                    'ci_low',
                    'ci_high',
                ],
            ),
            output/'signed_projection_paired.csv',
        )
        save_table(raw,output/'signed_projection_raw.csv')
