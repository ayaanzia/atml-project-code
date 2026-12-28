"""Build the exact 108 fixed-prefix jobs; never use the target token as its own input."""
import re
import json
import numpy as np
from data.gsm8k import INPUTS, replay_bank
from utils.io import sha


def enc(t, s):
    return t.encode(s, add_special_tokens=False)


def offsets(t, s, expected):
    v = t(s, add_special_tokens=False, return_offsets_mapping=True)
    if list(v['input_ids']) != list(expected):
        raise ValueError('Tokenizer offsets and archived IDs differ')
    return v['offset_mapping']


def span(off, a, b):
    return [i for i, (u, v) in enumerate(off) if v > u and u < b and (v > a)]


def oracle_job(t, q, d):
    rec = q['responses'][str(d)]
    p = enc(t, rec['prompt'])
    assert len(p) == rec['prompt_tokens'], q['id']
    seq = rec['token_ids']
    assert seq
    ids = p + seq[:-1]
    P = len(p)
    off = offsets(t, rec['prompt'], p)
    char = rec['prompt'].rfind(q['question'])
    assert char >= 0, q['id']
    question = span(off, char, char + len(q['question']))
    nums = sorted({i for m in re.finditer('\\d[\\d,.]*', q['question']) for i in span(off, char + m.start(), char + m.end())})
    queries = {
        'prompt_last': P - 1,
        'response_early': P - 1 + (len(seq) - 1) // 4,
        'response_mid': P - 1 + (len(seq) - 1) // 2,
        'response_last': len(ids) - 1,
    }
    groups = {
        'question': question,
        'question_numbers': nums,
        'question_other': sorted(set(question) - set(nums)),
        'demonstrations': list(range(min(question))),
        'response': list(range(P, len(ids))),
        'first_token': [0],
    }
    return dict(
        id=q['id'],
        job_id=q['id'].replace(':', '_') + f'_replay_d{d}',
        dataset='gsm8k',
        replay_depth=d,
        ids=ids,
        queries=queries,
        groups=groups,
        P=P,
        targets=seq,
        gold=q['target'],
        question=q['question'],
    )


def semantic_job(t, q, world='receiver'):
    w = q['worlds'][world]
    ids = w['ids']
    assert enc(t, w['prompt']) == ids
    off = offsets(t, w['prompt'], ids)
    subject = w['stem'][len(w['prefix']):].strip()
    template = q['template']
    ctx = w['context']
    sentences = list(re.finditer('[^.]+\\.', ctx))
    own = next((s for s in sentences if re.search(
        '\\b' + re.escape(subject) + ' owns the ' + re.escape(w['bridge']) + ' ',
        s.group(),
    )))
    obj = next((s for s in sentences if re.search(
        'The ' + re.escape(w['bridge']) + ' ' + re.escape(template) + ' contains a ' + re.escape(w['answer']) + '\\.',
        s.group(),
    )))

    def ix(s):
        return [i for i in span(off, s.start(), s.end()) if i != 0]
    ownership = ix(own)
    objects = ix(obj)
    distractors = [ix(s) for s in sentences if ' owns the ' in s.group() and s != own]
    control = min(
        distractors,
        key=lambda x: (abs(len(x) - len(ownership)), abs(np.mean(x) - np.mean(ownership)), x),
    )
    k = min(len(ownership), len(control))
    assert k > 0

    def center(x, k):
        start = (len(x) - k) // 2
        return x[start:start + k]
    e = center(ownership, k)
    c = center(control, k)
    assert len(e) == len(c) and (not set(e) & set(c))
    query = q['sites']['query_all']
    assert max(e + c) < min(query)
    groups = {
        'ownership_sentence': ownership,
        'object_sentence': objects,
        'ownership_evidence': q['sites']['ownership_evidence'],
        'task_evidence': sorted(set(ownership + objects)),
        'matched_ownership': c,
        'matched_target': e,
        'context': span(off, 0, len(ctx)),
        'query': query,
        'first_token': [0],
    }
    labels = {x: enc(t, ' ' + x) for x in q['objects']}
    assert all((len(v) == 1 and enc(t, w['prompt'] + ' ' + x) == ids + v for x, v in labels.items()))
    gold = labels[w['answer']][0]
    cf = labels[q['cf_answer']][0]
    return dict(
        id=q['id'],
        job_id=q['id'] + '_' + world,
        dataset='semantic',
        world=world,
        template=template,
        ids=ids,
        queries={'anchor': q['sites']['anchor'][0], 'final': len(ids) - 1},
        groups=groups,
        edit_rows=query,
        edit_target=e,
        edit_control=c,
        target=gold,
        cf=cf,
        allowed=[v[0] for v in labels.values()],
        gold=w['answer'],
        question=w['prompt'],
    )


def cohort(tokenizer, mode='full', num_samples=None):
    semantic = json.loads((INPUTS / 'synthetic_receivers.json').read_text())
    oracle = replay_bank()
    if num_samples is not None:
        semantic, oracle = (semantic[:num_samples], oracle[:num_samples])
    sem = [semantic_job(tokenizer, q) for q in semantic]
    gsm = [oracle_job(tokenizer, q, d) for q in oracle for d in (2, 4)]
    jobs = sem[:2] + gsm[:4] + sem[2:] + gsm[4:]
    assert len({j['job_id'] for j in jobs}) == len(jobs)
    assert max((len(j['ids']) for j in jobs)) <= 768
    return jobs[:{'smoke': 1, 'pilot': 6, 'full': 108}[mode]]


def pilot_ids():
    semantic = json.loads((INPUTS / 'synthetic_receivers.json').read_text())
    return [q['id'] for bank in (semantic, replay_bank()) for q in bank[:2]]


def design(job):
    return dict(
        job=job['job_id'],
        dataset=job['dataset'],
        id=job['id'],
        length=len(job['ids']),
        pilot=job['id'] in pilot_ids(),
        input_hash=sha(job['ids']),
    )
