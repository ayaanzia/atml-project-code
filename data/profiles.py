"""Teacher-forced gold solutions and a separate seed-20261228 synthetic bank."""
import re
import random
import numpy as np
from data.prompts import task_config, task_prompt
from data.gsm8k import development_bank
from data.synthetic import make_bank
from utils.io import digest


def encode_math(tok, q, cfg, task_prompt):
    prompt = task_prompt(cfg, q['question'], 3)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    pids = list(enc['input_ids'])
    qstart = prompt.rfind(q['question'])
    assert qstart >= 0

    def overlap(offsets, a, b):
        return [i for i, (u, v) in enumerate(offsets) if v > u and u < b and (v > a)]
    nums = sorted({i for m in re.finditer('\\d[\\d,.]*', q['question']) for i in overlap(enc['offset_mapping'], qstart + m.start(), qstart + m.end())})
    question = overlap(enc['offset_mapping'], qstart, qstart + len(q['question']))
    solution = ' ' + re.sub('<<[^>]+>>', '', q['answer'].split('####')[0]).strip() + '\nThe answer is '
    ref = solution + q['target'] + '.'
    y = tok(ref, add_special_tokens=False, return_offsets_mapping=True)
    yids = list(y['input_ids'])[:512]
    final = [i for i in overlap(
        y['offset_mapping'],
        len(solution),
        len(solution) + len(q['target']),
    ) if i < len(yids)]
    assert final, f"No gold final-answer position: {q['id']}"
    probe_idx = final[0]
    probe = len(pids) - 1 + probe_idx
    ids = pids + yids[:-1]
    eval_idx = sorted(set(final + np.linspace(0, len(yids) - 1, min(8, len(yids)), dtype=int).tolist()))
    return dict(
        id=q['id'],
        dataset='gsm8k',
        prompt=prompt,
        reference=ref,
        ids=ids,
        probe_pos=probe,
        gold=yids[probe_idx],
        gold_text=q['target'],
        candidate_ids=[],
        eval_positions=[len(pids) - 1 + i for i in eval_idx],
        eval_targets=[yids[i] for i in eval_idx],
        final_positions=[len(pids) - 1 + i for i in final],
        final_targets=[yids[i] for i in final],
        queries={'prompt_last': len(pids) - 1, 'final_numeric': probe},
        groups={'question_numbers': nums, 'question_all': question, 'first_token': [0]},
    )


def encode_semantic(tok, q):
    w = q['worlds']['receiver']
    ids = w['ids']
    enc = tok(w['prompt'], add_special_tokens=False, return_offsets_mapping=True)
    assert list(enc['input_ids']) == ids
    offsets = enc['offset_mapping']

    def span(a, b):
        return [i for i, (u, v) in enumerate(offsets) if v > u and u < b and (v > a) and (i != 0)]
    gold_text = w['answer']
    candidates = [tok.encode(' ' + obj, add_special_tokens=False)[0] for obj in q['objects']]
    gold = candidates[q['objects'].index(gold_text)]
    groups = {'first_token': [0]}
    for obj, k in zip(q['objects'], candidates):
        sent = next((m for m in re.finditer('[^.]+\\.', w['context']) if f' contains a {obj}.' in m.group()))
        groups[f'obj_{k}'] = span(sent.start(), sent.end())
        assert groups[f'obj_{k}']
    subject = w['stem'][len(w['prefix']):].strip()
    own = next((m for m in re.finditer('[^.]+\\.', w['context']) if f"{subject} owns the {w['bridge']} " in m.group()))
    groups['gold_ownership'] = span(own.start(), own.end())
    groups['gold_object'] = groups[f'obj_{gold}']
    groups['all_distractors'] = sorted({i for k in candidates if k != gold for i in groups[f'obj_{k}']})
    final = len(ids) - 1
    pos = q['sites']['anchor'][0]
    assert all((i < final for g in groups.values() for i in g))
    return dict(
        id='semantic:' + q['id'],
        dataset='semantic',
        prompt=w['prompt'],
        ids=ids,
        probe_pos=final,
        gold=gold,
        gold_text=gold_text,
        candidate_ids=candidates,
        eval_positions=[final],
        eval_targets=[gold],
        final_positions=[final],
        final_targets=[gold],
        queries={'anchor': pos, 'final': final},
        groups=groups,
    )


def profile_cases(tokenizer, num_samples=None):
    bank = development_bank()
    semantic_bank, _ = make_bank(tokenizer, {'confirm': 48}, seed=20261228)
    cfg = task_config()
    math = [encode_math(tokenizer, q, cfg, task_prompt) for q in bank]
    semantic = [encode_semantic(tokenizer, q) for q in semantic_bank]
    cases = math + semantic
    random.Random(81222).shuffle(cases)
    mprobes = sorted(random.Random(5451).sample(math, 30), key=lambda x: x['id'])
    sprobes = sorted(random.Random(5452).sample(semantic, 32), key=lambda x: x['id'])
    probes = mprobes + sprobes
    random.Random(5453).shuffle(probes)
    gain_ids = set((c['id'] for c in sprobes[:24]))
    assert digest(semantic_bank) == '0b582a40e5092ee2176099d48d6db81bae68e05ba7b4f2a1819ac33f3f5f8a11'
    assert digest(cases) == 'e9901fbc08b86914fe8905c6324b54b25b77dcc081d91e9d15f6b34f04fc70ca'
    for index, case in enumerate(probes):
        case['_probe_index'] = index
    if num_samples is not None:
        ids = {c['id'] for c in math[:num_samples] + semantic[:num_samples]}
        cases = [c for c in cases if c['id'] in ids]
        probes = [c for c in probes if c['id'] in ids]
        semantic = semantic[:num_samples]
    return (cases, probes, semantic, gain_ids)
