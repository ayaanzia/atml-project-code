"""Executed supporting profile, directional probe and rival-attention stages.

Checkpoint paths are local to a newly generated run; no archived outputs are read.
Case order remains fixed because random directions use seed 56000 + case index.
"""
import copy
import time
import os
from pathlib import Path
import torch
import numpy as np
from configs.experiments import ALPHAS_MATH, ALPHAS_SEM
from experiments.clean import trace_forward, readout, summarize_attention, direction_vectors, gain_rows
from utils.attention import ATTN_METRICS
from utils.io import read_json, save_json


def alpha_name(alpha):
    return f'a{round(alpha * 100):03d}'


def filename(case):
    return case['id'].replace(':', '_')


def log_progress(label, done, total, started):
    seconds = time.monotonic() - started
    print(f'{label} {done}/{total} | {seconds / 60:.1f} min this stage', flush=True)


def save_npz(path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **kwargs)
    os.replace(tmp, path)


def profile_path(root, case, alpha):
    return root / 'profiles' / filename(case) / f'{alpha_name(alpha)}.json'


def native_rival(root, model, case):
    path = profile_path(root, case, 1.0)
    if path.exists():
        return read_json(path)['rival']
    states, _, _, _ = trace_forward(model, case, 1.0, metrics=False)
    return readout(model, states[-1], case)['rival_token']


def profile_stage(model, root, cases):
    """Experiments 2 and 3 share each forward to avoid duplicate compute."""
    start = time.monotonic()
    total = sum((len(ALPHAS_MATH if c['dataset'] == 'gsm8k' else ALPHAS_SEM) for c in cases))
    done = sum((profile_path(root, c, a).exists() for c in cases for a in (ALPHAS_MATH if c['dataset'] == 'gsm8k' else ALPHAS_SEM)))
    for case in cases:
        rival = None
        for a in ALPHAS_MATH if case['dataset'] == 'gsm8k' else ALPHAS_SEM:
            path = profile_path(root, case, a)
            if path.exists():
                if a == 1.0:
                    rival = read_json(path)['rival']
                continue
            states, geometry, att, _ = trace_forward(model, case, a, profile=a in (1.0, 0.3, 0.1))
            if a == 1.0:
                rival = readout(model, states[-1], case)['rival_token']
            assert rival is not None
            quality = [dict(
                loop=d,
                **readout(model, states[d], case, full=True, rival=rival),
            ) for d in range(1, 9)]
            attention = summarize_attention(att, case, rival)
            arr = dict(
                selected_states=torch.stack([s[0, list(case['queries'].values())].half().cpu() for s in states]).numpy(),
                query_names=np.array(list(case['queries'])),
                query_positions=np.array(list(case['queries'].values())),
            )
            if att:
                arr.update(
                    head_metrics=att.data(),
                    metric_names=np.array(list(ATTN_METRICS) + list(case['groups'])),
                )
            save_npz(path.with_suffix('.npz'), **arr)
            save_json(
                path,
                dict(
                    id=case['id'],
                    dataset=case['dataset'],
                    alpha=a,
                    rival=int(rival),
                    geometry=geometry,
                    quality=quality,
                    attention=attention,
                    runtime_id='current',
                ),
            )
            del states, att, arr
            done += 1
            log_progress('Latent + attention', done, total, start)


def probe_path(root, case, a, scale, direction):
    return root / 'perturbation' / filename(case) / f'{alpha_name(a)}_{round(scale * 10000):04d}_{direction}.json'


def probe_stage(model, root, cases):
    start = time.monotonic()
    alpha_scales = {1.0: (0.005, 0.01), 0.3: (0.005, 0.01), 0.5: (0.005,)}
    names = ('error_plus', 'error_minus', 'random_0', 'random_1', 'native_update')
    total = len(cases) * sum((len(s) for s in alpha_scales.values())) * len(names)
    done = sum((probe_path(root, c, a, s, n).exists() for c in cases for a, scales in alpha_scales.items() for s in scales for n in names))
    for i, case in enumerate(cases):
        rival = native_rival(root, model, case)
        vectors = None
        for a, scales in alpha_scales.items():
            todos = [(s, n) for s in scales for n in names if not probe_path(root, case, a, s, n).exists()]
            if not todos:
                continue
            semantic = case['dataset'] == 'semantic'
            base, _, batt, _ = trace_forward(
                model,
                case,
                a,
                profile=semantic and a in (1.0, 0.3),
                metrics=False,
            )
            if vectors is None:
                if a == 1.0:
                    direction_base = base
                else:
                    direction_base, _, _, _ = trace_forward(model, case, 1.0, metrics=False)
                vectors = direction_vectors(
                    model,
                    case,
                    direction_base,
                    rival,
                    seed=56000 + case.get('_probe_index', i),
                )
                del direction_base
            bat = summarize_attention(batt, case, rival)
            anchor = base[4][0, case['probe_pos']].float()
            for scale, name in todos:
                if name not in vectors:
                    save_json(
                        root / 'probe_skips' / filename(case) / f'{alpha_name(a)}_{round(scale * 10000):04d}_{name}.json',
                        dict(
                            id=case['id'],
                            alpha=a,
                            scale=scale,
                            direction=name,
                            reason='zero native loop-5 update',
                        ),
                    )
                    continue
                kick = (case['probe_pos'], vectors[name] * scale * anchor.norm())
                measure_att = semantic and a in (1.0, 0.3) and (scale == 0.005)
                changed, _, cat, _ = trace_forward(
                    model,
                    case,
                    a,
                    kick=kick,
                    profile=measure_att,
                    metrics=False,
                )
                realized = float((changed[4][0, case['probe_pos']].float() - anchor).norm() / anchor.norm())
                assert 0.75 * scale < realized < 1.25 * scale, (case['id'], scale, realized)
                rows = gain_rows(model, case, base, changed, rival)
                ca = summarize_attention(cat, case, rival)
                if ca:
                    for row in rows:
                        j = row['loop'] - 1
                        row.update(
                            rival_attention_base=bat[j]['rival_object'],
                            rival_attention_kicked=ca[j]['rival_object'],
                            rival_attention_delta=ca[j]['rival_object'] - bat[j]['rival_object'],
                        )
                save_json(
                    probe_path(root, case, a, scale, name),
                    dict(
                        id=case['id'],
                        dataset=case['dataset'],
                        alpha=a,
                        scale=scale,
                        direction=name,
                        rival=int(rival),
                        realized=realized,
                        rows=rows,
                        runtime_id='current',
                    ),
                )
                del changed, cat
                done += 1
                log_progress('Perturbation', done, total, start)
            del base, batt


def matched_masks(case, rival):
    alternatives = [k for k in case['candidate_ids'] if k not in {rival, case['gold']}]
    rival_keys = case['groups'][f'obj_{rival}']
    control = min(
        alternatives,
        key=lambda k: (abs(len(case['groups'][f'obj_{k}']) - len(rival_keys)), k),
    )
    control_keys = case['groups'][f'obj_{control}']
    n = min(len(rival_keys), len(control_keys))

    def center(x):
        return x[(len(x) - n) // 2:(len(x) - n) // 2 + n]
    c = copy.deepcopy(case)
    c['groups']['edit_rival'] = center(rival_keys)
    c['groups']['edit_control'] = center(control_keys)
    assert n > 0 and (not set(c['groups']['edit_rival']) & set(c['groups']['edit_control']))
    return (c, control)


def causal_path(root, case, mode):
    return root / 'causal' / filename(case) / f'{mode}.json'


def causal_stage(model, root, cases, probe_ids):
    start = time.monotonic()
    arms = ('suppress_rival', 'suppress_control')
    total = len(cases) * len(arms)
    done = sum((causal_path(root, c, a).exists() for c in cases for a in arms))
    for i, case in enumerate(cases):
        if all((causal_path(root, case, a).exists() for a in arms)):
            continue
        rival = native_rival(root, model, case)
        c, control = matched_masks(case, rival)
        native, _, na, _ = trace_forward(model, c, 1.0, profile=True, metrics=False)
        native_quality = readout(model, native[8], c, rival=rival)
        native_attention = summarize_attention(na, c, rival)
        anchor = native[4][0, c['probe_pos']].float()
        direction = direction_vectors(model, c, native, rival, seed=81000 + i)['error_plus']
        kick = (c['probe_pos'], 0.005 * anchor.norm() * direction)
        baseline_gain = None
        if case['id'] in probe_ids:
            changed, _, _, _ = trace_forward(model, c, 1.0, kick=kick, metrics=False)
            baseline_gain = gain_rows(model, c, native, changed, rival)
            del changed
        for mode in arms:
            path = causal_path(root, case, mode)
            if path.exists():
                continue
            states, _, att, _ = trace_forward(
                model,
                c,
                1.0,
                profile=True,
                mode=mode,
                rival='edit_rival',
                control='edit_control',
                metrics=False,
            )
            quality = readout(model, states[8], c, rival=rival)
            attention = summarize_attention(att, c, rival)
            gain = None
            if baseline_gain:
                changed, _, _, _ = trace_forward(
                    model,
                    c,
                    1.0,
                    kick=kick,
                    mode=mode,
                    rival='edit_rival',
                    control='edit_control',
                    metrics=False,
                )
                gain = gain_rows(model, c, states, changed, rival)
                del changed
            save_json(
                path,
                dict(
                    id=case['id'],
                    dataset=case['dataset'],
                    mode=mode,
                    rival=int(rival),
                    matched_control=int(control),
                    native=native_quality,
                    edited=quality,
                    native_attention=native_attention,
                    edited_attention=attention,
                    doses=att.doses,
                    native_gain=baseline_gain,
                    edited_gain=gain,
                    rival_keys=c['groups']['edit_rival'],
                    control_keys=c['groups']['edit_control'],
                    runtime_id='current',
                ),
            )
            del states, att
            done += 1
            log_progress('Causal', done, total, start)
        del native, na
