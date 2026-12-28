"""Exact aligned two-hop bank generator.

A/B uses seed 20261226 with fit=96, discovery=24, confirm=48 in that order,
then selects only confirm receivers. Supporting profiles use confirm=48,
seed 20261228; these are different prompts despite matching local IDs.
"""
import random
COLORS = ['red', 'blue', 'green', 'black', 'white', 'yellow', 'orange', 'purple']
OBJECTS = [
    'book',
    'coin',
    'ring',
    'key',
    'ball',
    'apple',
    'stone',
    'pen',
    'cup',
    'toy',
    'spoon',
    'shell',
    'bell',
    'brush',
]
NAMES = [
    'Alice',
    'Bob',
    'Carol',
    'David',
    'Emma',
    'Frank',
    'Grace',
    'Henry',
    'Jack',
    'Lucy',
    'Mary',
    'John',
]


def enc(t, s):
    return t.encode(s, add_special_tokens=False)


def tok(t, s):
    a = enc(t, ' ' + s)
    return a[0] if len(a) == 1 else None


def span(t, full, start, end):
    f = enc(t, full)
    a = enc(t, full[:start])
    b = enc(t, full[:end])
    if f[:len(a)] != a or f[:len(b)] != b or len(b) <= len(a):
        raise ValueError('unaligned span')
    return list(range(len(a), len(b)))


def make_bank(t, counts, seed):
    rng = random.Random(seed)
    colors = [w for w in COLORS if tok(t, w) != None]
    objs = [w for w in OBJECTS if tok(t, w) != None]
    names = [w for w in NAMES if tok(t, w) != None]
    assert len(colors) >= 4 and len(objs) >= 4 and (len(names) >= 4)
    result = []
    seen = set()
    for split, n in counts.items():
        out = []
        attempt = 0
        while len(out) < n and attempt < 100 * n:
            attempt += 1
            ps = rng.sample(names, 4)
            cs = rng.sample(colors, 4)
            ob = rng.sample(objs, 4)
            a, b, c = rng.sample(range(4), 3)
            container = ('box', 'bag', 'basket')[len(out) % 3] if split == 'confirm' else ('box', 'bag')[len(out) % 2]
            order = list(range(8))
            rng.shuffle(order)
            swapcs = cs.copy()
            swapcs[a], swapcs[b] = (swapcs[b], swapcs[a])
            crossob = ob.copy()
            crossob[b], crossob[c] = (crossob[c], crossob[b])

            def world(own, things, subject):
                lines = [f'{p} owns the {col} {container}.' for p, col in zip(ps, own)]
                lines += [f'The {col} {container} contains a {v}.' for col, v in zip(cs, things)]
                context = ' '.join((lines[i] for i in order)) + '\n'
                prefix = f'The {container} owned by'
                stem = context + prefix + ' ' + subject
                full = stem + ' contains a'
                first = context + f'The color of the {container} owned by {subject} is'
                actual = own[ps.index(subject)]
                second = context + f'The {actual} {container} contains a'
                answer = things[cs.index(actual)]
                return dict(
                    prompt=full,
                    first=first,
                    second=second,
                    bridge=actual,
                    answer=answer,
                    context=context,
                    stem=stem,
                    prefix=context + prefix,
                )
            worlds = {
                'receiver': world(cs, ob, ps[a]),
                'minimal': world(swapcs, ob, ps[a]),
                'crossed': world(swapcs, crossob, ps[a]),
                'same_context': world(cs, ob, ps[b]),
            }
            r = worlds['receiver']
            R = enc(t, r['prompt'])
            if r['prompt'] in seen:
                continue
            try:
                site = {}
                for name, w in worlds.items():
                    f = w['prompt']
                    ids = enc(t, f)
                    q = len(w['context'])
                    p = len(w['prefix'])
                    e = len(w['stem'])
                    ss = {
                        'anchor': span(t, f, p, e),
                        'query_prefix': span(t, f, q, e),
                        'query_tail': span(t, f, e, len(f)),
                        'final': [len(ids) - 1],
                        'query_all': span(t, f, q, len(f)),
                    }
                    if len(ss['anchor']) != 1 or not ss['anchor'][0] < ss['final'][0]:
                        raise ValueError()
                    if name == 'receiver':
                        site = ss
                    elif ss != site or len(ids) != len(R):
                        raise ValueError()
                    for prompt, labels in ((w['prompt'], ob), (w['first'], cs), (w['second'], ob)):
                        base = enc(t, prompt)
                        if not all((enc(t, prompt + ' ' + v) == base + [tok(t, v)] for v in labels)):
                            raise ValueError()
                    w['ids'] = ids
                m = worlds['minimal']
                x = worlds['crossed']
                s = worlds['same_context']
                assert r['bridge'] != x['bridge'] and m['bridge'] == s['bridge'] == x['bridge']
                assert len({r['answer'], m['answer'], x['answer']}) == 3 and s['answer'] == m['answer']
                diff = lambda u, v: [i for i, (j, k) in enumerate(zip(u, v)) if j != k]
                dm = diff(R, m['ids'])
                dx = diff(m['ids'], x['ids'])
                dq = diff(R, s['ids'])
                if len(dm) != 2 or len(dx) != 2 or dq != site['anchor'] or set(dm + dx) & set(site['query_all']):
                    raise ValueError()
                site['ownership_evidence'] = dm
                cf2 = r['context'] + f"The {m['bridge']} {container} contains a"
                if not all((enc(t, cf2 + ' ' + v) == enc(t, cf2) + [tok(t, v)] for v in ob)):
                    raise ValueError()
            except ValueError:
                continue
            seen.add(r['prompt'])
            out.append(dict(
                id=f'{split}_{len(out):04d}',
                split=split,
                template=container,
                worlds=worlds,
                sites=site,
                colors=cs,
                objects=ob,
                cf_answer=m['answer'],
                bridge=r['bridge'],
                cf_bridge=m['bridge'],
                cross_answer=x['answer'],
                cf_second=cf2,
                changes=dict(ownership=dm, objects=dx, query=dq),
            ))
        assert len(out) == n, (split, len(out), n)
        result += out
    return (result, colors)


def verify_receivers(tokenizer):
    """Rebuild original RNG stream before selecting the 48 confirm receivers."""
    import json
    from data.gsm8k import INPUTS
    generated, _ = make_bank(tokenizer, {'fit': 96, 'discovery': 24, 'confirm': 48}, 20261226)
    confirmation = [q for q in generated if q['split'] == 'confirm']
    immutable = json.loads((INPUTS / 'synthetic_receivers.json').read_text())
    for expected, actual in zip(immutable, confirmation):
        for key in ('id', 'split', 'template', 'sites', 'objects', 'cf_answer'):
            assert actual[key] == expected[key], (expected['id'], key)
        for key, value in expected['worlds']['receiver'].items():
            assert actual['worlds']['receiver'][key] == value, (expected['id'], key)
    assert len(confirmation) == len(immutable) == 48
