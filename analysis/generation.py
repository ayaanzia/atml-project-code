"""Executed generation summary, primary contrast and secondary Holm family.

Primary: native d8 versus alpha=.3 d8. Holm adjustment is applied jointly to all
non-primary robust-score contrasts, as in the recorded implementation. Each CI
uses 10,000 paired question draws. Percentage-aware scoring remains separate.
"""
import numpy as np
import pandas as pd
from configs.experiments import generation_arms
from data.gsm8k import development_bank
from utils.io import read_json, save_table
from analysis.statistics import paired_row, holm_adjust
PRIMARY = ('native_d8', 'damp_030_d8')


def analyze(root, output):
    records = [read_json(p) for p in sorted((root / 'behavior' / 'records').glob('*.json'))]
    if not records:
        return
    bank = development_bank()
    arms = generation_arms()
    cols = (
        'id',
        'index',
        'cohort',
        'condition',
        'depth',
        'alpha',
        'text',
        'target',
        'robust_answer',
        'robust_correct',
        'percent_answer',
        'percent_correct',
        'strict_answer',
        'strict_correct',
        'flexible_answer',
        'flexible_correct',
        'robust_parse_failure',
        'tokens',
        'stop_reason',
        'seconds',
        'gpu_name',
        'runtime_id',
        'torch_version',
        'loop_token_cost',
    )
    df = pd.DataFrame([{k: r.get(k) for k in cols} for r in records])
    assert not df.duplicated(['id', 'condition']).any()
    save_table(df, output / 'generations.csv')
    groups = {name: g for name, g in df.groupby('condition')}
    summary = []
    for arm in arms:
        g = groups.get(arm['name'], df.iloc[:0])
        summary.append(dict(
            condition=arm['name'],
            depth=arm['depth'],
            alpha=arm['alpha'],
            nominal_depth=4 + (arm['depth'] - 4) * arm['alpha'],
            n=len(g),
            correct=int(g.robust_correct.sum()),
            accuracy=g.robust_correct.mean(),
            percent_accuracy=g.percent_correct.mean(),
            strict_accuracy=g.strict_correct.mean(),
            flexible_accuracy=g.flexible_correct.mean(),
            parse_failures=int(g.robust_parse_failure.sum()),
            cap_hits=int((g.stop_reason == 'limit').sum()),
            mean_seconds=g.seconds.mean(),
            mean_tokens=g.tokens.mean(),
            expected_n=len(bank),
        ))
    summary = pd.DataFrame(summary)
    save_table(summary, output / 'available_case_summary.csv')
    comparisons = {(PRIMARY[0], PRIMARY[1]): 'primary'}
    for arm in arms:
        name = arm['name']
        if name != 'native_d4':
            comparisons.setdefault(('native_d4', name), 'vs_d4')
        if arm['kind'] == 'damping':
            comparisons.setdefault((f"native_d{arm['depth']}", name), 'equal_depth')
    for native_depth, alpha in [(4, 0.0), (5, 0.25), (6, 0.5), (7, 0.75)]:
        pair = (f'native_d{native_depth}', f'damp_{round(alpha * 100):03d}_d8')
        if pair != ('native_d4', 'damp_000_d8'):
            comparisons[pair] = 'matched_nominal_step'
    pairs = []
    for (base, treatment), family in comparisons.items():
        if base not in groups or treatment not in groups:
            continue
        for metric in ['robust_correct', 'percent_correct']:
            row = paired_row(groups[base], groups[treatment], metric, base, treatment, family)
            if row:
                hardware = groups[base][['id', 'gpu_name', 'torch_version', 'runtime_id']].merge(
                    groups[treatment][['id', 'gpu_name', 'torch_version', 'runtime_id']],
                    on='id',
                    suffixes=('_base', '_treatment'),
                )
                for field in ('gpu_name', 'torch_version', 'runtime_id'):
                    row[f'same_{field}_n'] = int((hardware[field + '_base'] == hardware[field + '_treatment']).sum())
                pairs.append(row)
    if pairs:
        pd_pairs = pd.DataFrame(pairs)
        pd_pairs['holm_secondary_p'] = np.nan
        subset = (pd_pairs.metric == 'robust_correct') & (pd_pairs.family != 'primary')
        pd_pairs.loc[subset, 'holm_secondary_p'] = holm_adjust(pd_pairs.loc[subset, 'mcnemar_p'])
        save_table(pd_pairs, output / 'paired_effects.csv')
    if 'native_d4' in groups and 'damp_000_d8' in groups:
        freeze = groups['native_d4'][['id', 'text', 'robust_correct']].merge(
            groups['damp_000_d8'][['id', 'text', 'robust_correct']],
            on='id',
            suffixes=('_d4', '_freeze'),
            validate='one_to_one',
        )
        freeze['same_text'] = freeze.text_d4 == freeze.text_freeze
        freeze['same_correctness'] = freeze.robust_correct_d4 == freeze.robust_correct_freeze
        save_table(freeze, output / 'freeze_control.csv')
    if 'native_d4' in groups and 'native_d8' in groups:
        transitions = []
        for arm in arms:
            if arm['kind'] != 'damping' or arm['depth'] != 8 or arm['name'] not in groups:
                continue
            anchors = groups['native_d4'][['id', 'robust_correct']].rename(columns={'robust_correct': 'd4_correct'})
            late = groups['native_d8'][['id', 'robust_correct']].rename(columns={'robust_correct': 'native_d8_correct'})
            damp = groups[arm['name']][['id', 'robust_correct']].rename(columns={'robust_correct': 'damped_d8_correct'})
            common = anchors.merge(late, on='id').merge(damp, on='id')
            for row in common.to_dict('records'):
                a, b, c = (int(row[k]) for k in ('d4_correct', 'native_d8_correct', 'damped_d8_correct'))
                labels = {
                    (1, 1, 1): 'preserved',
                    (1, 0, 1): 'rescued',
                    (1, 0, 0): 'unrescued_native_break',
                    (1, 1, 0): 'damping_break',
                    (0, 1, 1): 'native_fix_preserved',
                    (0, 1, 0): 'native_fix_prevented',
                    (0, 0, 1): 'damping_new_fix',
                    (0, 0, 0): 'all_wrong',
                }
                transitions.append(dict(row, condition=arm['name'], category=labels[a, b, c]))
        if transitions:
            t = pd.DataFrame(transitions)
            save_table(t, output / 'question_categories.csv')
            save_table(
                t.groupby(['condition', 'category']).size().rename('n').reset_index(),
                output / 'category_counts.csv',
            )
