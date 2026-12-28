"""Reconstruct retrospective branch selection by rescoring immutable replay tokens.

No correctness measurements are stored in the input bank. These token sequences
are required to hold the original first-divergence prefixes fixed across runs.
Only strict branch-replay matches enter the primary actual-prefix analyses.
"""
import json
from data.gsm8k import INPUTS, development_bank
from data.prompts import task_config, task_prompt
from utils.scoring import score


def classify(a, b):
    return {
        (True, False): 'deteriorated',
        (True, True): 'stable_correct',
        (False, True): 'corrected',
        (False, False): 'stable_wrong',
    }[bool(a), bool(b)]


def first_divergence(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def read_cases(tokenizer, smoke=False, num_samples=None):
    inputs = json.loads((INPUTS / 'branch_replays.json').read_text())
    bank = {q['index']: q for q in development_bank()}
    cfg = task_config()
    cases = []
    skipped = []
    for r in inputs:
        q = bank[r['index']]
        assert tokenizer.encode(
            task_prompt(cfg, q['question'], 3),
            add_special_tokens=False,
        ) == r['prompt_ids']
        correctness = []
        for key in ('d4', 'd8'):
            text = tokenizer.decode(
                r[key],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for stop in cfg['generation_kwargs']['until']:
                text = text.split(stop, 1)[0]
            correctness.append(score(cfg, text, q['target'], 'native_d8')['robust_correct'])
        group = classify(*correctness)
        pos = first_divergence(r['d4'], r['d8'])
        if pos is None:
            skipped.append(dict(
                id=q['id'],
                group=group,
                reason='no shared-prefix token divergence',
            ))
            continue
        cases.append(dict(
            id=q['id'],
            index=q['index'],
            group=group,
            position=pos,
            prompt_ids=r['prompt_ids'],
            shared=r['d4'][:pos],
            early=r['d4'][pos],
            late=r['d8'][pos],
            target=q['target'],
            native4_correct=correctness[0],
            native8_correct=correctness[1],
            native8_token_ids=r['d8'],
        ))
    assert len(cases) + len(skipped) == 50
    cases.sort(key=lambda c: (
        {'deteriorated': 0, 'corrected': 1, 'stable_correct': 2, 'stable_wrong': 3}[c['group']],
        c['index'],
    ))
    if smoke:
        cases = cases[:1] + [c for c in cases if c['group'] == 'stable_correct'][:1]
    failures = [c for c in cases if c['group'] == 'deteriorated']
    stable = [c for c in cases if c['group'] == 'stable_correct']
    controls = []
    for q in failures:
        if not stable:
            break
        c = min(stable, key=lambda c: (abs(c['position'] - q['position']), c['index']))
        controls.append(c)
        stable.remove(c)
    causal = failures + controls + [c for c in cases if c['group'] == 'corrected']
    if num_samples is not None and (not smoke):
        ids = {c['id'] for c in cases[:num_samples]}
        cases = [c for c in cases if c['id'] in ids]
        causal = [c for c in causal if c['id'] in ids]
    return (cases, skipped, causal)
