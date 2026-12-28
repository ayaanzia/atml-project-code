"""One-step central secants and branch-token edits at recorded depth divergence.

The target suppresses only the positive raw-update projection onto the branch
contrast. Random edits use the same requested dose. Subsequent continuation
recomputes native depth-8 KV from the chosen branch; no edited cache survives.
"""
import math
import torch
import numpy as np
from models.ouro import set_depth, run_forward
from data.prompts import task_config
from utils.scoring import score
from utils.io import write_json


def tensor_ids(model, ids):
    return torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)


class PrefixHook:
    """Capture last-position states; damping edits whole sequence; kicks/causal edits last token only."""

    def __init__(self, model, alpha=1.0, kick=None, mode=None, vector=None, dose_schedule=None):
        self.model = model
        self.alpha = alpha
        self.kick = kick
        self.mode = mode
        self.vector = vector
        self.dose_schedule = dose_schedule or {}
        self.states = []
        self.raw = []
        self.doses = {}
        self.h = None

    def emb(self, m, args, out):
        assert self.h is None
        self.h = out
        self.states = [out[0, -1].float().clone()]

    def norm(self, m, args, out):
        j = len(self.states)
        incoming = self.h
        self.raw.append(out[0, -1].float().clone())
        changed = False
        if j > 4 and self.alpha != 1:
            new = (incoming.float() + self.alpha * (out.float() - incoming.float())).to(out.dtype)
            changed = True
        else:
            new = out
        if j > 4 and self.mode is not None:
            if self.mode == 'target':
                amp = 0.75 * max(
                    0.0,
                    float((out[0, -1].float() - incoming[0, -1].float()) @ self.vector),
                )
            else:
                amp = float(self.dose_schedule[j])
            new = new.clone()
            pre = new[0, -1].float()
            new[0, -1] = (pre - amp * self.vector).to(out.dtype)
            self.doses[j] = {'requested': amp, 'realized': float((new[0, -1].float() - pre).norm())}
            changed = True
        if self.kick is not None and self.kick[0] == j:
            new = new.clone()
            new[0, -1] = (new[0, -1].float() + self.kick[1]).to(out.dtype)
            changed = True
        self.h = new
        self.states.append(new[0, -1].float().clone())
        if changed:
            return new

    def __enter__(self):
        self.hs = [
            self.model.model.embed_tokens.register_forward_hook(self.emb),
            self.model.model.norm.register_forward_hook(self.norm),
        ]
        return self

    def __exit__(self, *args):
        for h in self.hs:
            h.remove()


@torch.inference_mode()
def prefix_forward(model, ids, depth=8, alpha=1.0, kick=None, mode=None, vector=None, doses=None):
    set_depth(model, depth)
    with PrefixHook(model, alpha, kick, mode, vector, doses) as h:
        r = run_forward(model, ids, None, 0, depth, use_cache=False)
    assert len(h.states) == depth + 1 and len(h.raw) == depth
    assert torch.equal(
        model.lm_head(h.states[-1].to(model.lm_head.weight.dtype)[None, None, :]),
        r.logits,
    ), 'Boundary readout differs from native output'
    assert bool(torch.isfinite(r.logits).all())
    return (h, r.logits[0, -1].float())


def unit(x):
    return x / x.norm().clamp_min(1e-12)


def directions(model, c):
    w = model.lm_head.weight
    v = unit(w[c['late']].float() - w[c['early']].float())
    g = torch.Generator(device=v.device).manual_seed(91000 + c['index'])
    r = torch.randn(v.shape, device=v.device, generator=g)
    r = unit(r - r @ v * v)
    assert abs(float(v @ r)) < 0.0001
    return {'branch': v, 'random': r}


def margins(model, h, c):
    w = model.lm_head.weight
    v = w[c['late']].float() - w[c['early']].float()
    return [float(s @ v) for s in h.states[1:]]


@torch.inference_mode()
def probe_case(model, c):
    ids = tensor_ids(model, c['prompt_ids'] + c['shared'])
    vecs = directions(model, c)
    native, z = prefix_forward(model, ids)
    _, z4 = prefix_forward(model, ids, 4)
    strict = int(z.argmax()) == c['late'] and int(z4.argmax()) == c['early']
    rows = []
    traj = []
    for alpha in (1.0, 0.3):
        base = native if alpha == 1 else prefix_forward(model, ids, alpha=alpha)[0]
        traj.extend((dict(alpha=alpha, loop=j, branch_margin=m) for j, m in enumerate(margins(model, base, c), 1)))
        for j in (4, 5, 6, 7):
            s = base.states[j]
            norm = float(s.norm())
            for direction, v in vecs.items():
                scales = (0.005, 0.01) if c['group'] == 'deteriorated' else (0.005,)
                for e in scales:
                    eps = e * norm
                    p, _ = prefix_forward(model, ids, depth=j + 1, alpha=alpha, kick=(j, eps * v))
                    m, _ = prefix_forward(model, ids, depth=j + 1, alpha=alpha, kick=(j, -eps * v))
                    di = p.states[j] - m.states[j]
                    denom = float(di @ v)
                    assert denom > 0 and 0.8 < denom / (2 * eps) < 1.2
                    raw = p.raw[j] - m.raw[j]
                    accepted = p.states[j + 1] - m.states[j + 1]
                    raw_gain = float(raw @ v) / denom
                    signed = float(accepted @ v) / denom
                    rows.append(dict(
                        alpha=alpha,
                        from_loop=j,
                        to_loop=j + 1,
                        direction=direction,
                        scale=e,
                        input_relative=denom / (2 * norm),
                        input_off_axis=float((di - denom * v).norm() / denom),
                        signed_gain=signed,
                        norm_gain=float(accepted.norm() / di.norm()),
                        raw_signed_gain=raw_gain,
                        raw_norm_gain=float(raw.norm() / di.norm()),
                        relaxation_identity_error=signed - (1 - alpha + alpha * raw_gain),
                        branch_projection=float(accepted @ vecs['branch']) / denom,
                    ))
    return dict(
        id=c['id'],
        index=c['index'],
        group=c['group'],
        position=c['position'],
        replay_match=strict,
        replay_d4=int(z4.argmax()),
        replay_d8=int(z.argmax()),
        archived_d4=c['early'],
        archived_d8=c['late'],
        rows=rows,
        trajectory=traj,
    )


@torch.inference_mode()
def continue_native(model, tok, c, first):
    """Branch token chosen by intervention; recompute all KV from that branch, no edited cache survives."""
    cfg = task_config()
    stops = cfg['generation_kwargs']['until']
    generated = c['shared'] + [first]
    eos = model.config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    set_depth(model, 8)
    cache = None
    past = 0

    def stopped():
        return generated[-1] in eos or any((s in tok.decode(
            generated,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ) for s in stops))
    while len(generated) < 512 and (not stopped()):
        allids = c['prompt_ids'] + generated
        inp = tensor_ids(model, allids if cache is None else allids[-1:])
        r = run_forward(model, inp, cache, past, 8, use_cache=True)
        cache = r.past_key_values
        past = len(allids)
        generated.append(int(r.logits[0, -1].argmax()))
    text = tok.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    for stop in stops:
        text = text.split(stop, 1)[0]
    return dict(
        text=text,
        token_ids=generated,
        first_token=first,
        **score(cfg, text, c['target'], 'native_d8'),
    )


@torch.inference_mode()
def intervene_case(model, tok, c):
    ids = tensor_ids(model, c['prompt_ids'] + c['shared'])
    v = directions(model, c)
    n, nz = prefix_forward(model, ids)
    t, tz = prefix_forward(model, ids, mode='target', vector=v['branch'])
    doses = {j: x['requested'] for j, x in t.doses.items()}
    r, rz = prefix_forward(model, ids, mode='control', vector=v['random'], doses=doses)
    u, uz = prefix_forward(model, ids, alpha=0.3)
    arms = {'native': (n, nz), 'target': (t, tz), 'random': (r, rz), 'uniform': (u, uz)}
    results = {}
    memo = {}
    for name, (h, z) in arms.items():
        first = int(z.argmax())
        if first not in memo:
            memo[first] = continue_native(model, tok, c, first)
        results[name] = {
            **memo[first],
            'margin': float(z[c['late']] - z[c['early']]),
            'doses': h.doses,
            'chosen_early': first == c['early'],
            'chosen_late': first == c['late'],
        }
    strict = results['native']['token_ids'] == c['native8_token_ids']
    return dict(
        id=c['id'],
        index=c['index'],
        group=c['group'],
        position=c['position'],
        native_token_replay_match=strict,
        native_branch_and_score_match=results['native']['first_token'] == c['late'] and results['native']['robust_correct'] == c['native8_correct'],
        archived_native_correct=c['native8_correct'],
        arms=results,
    )


def preflight(model, case):
    """Original native/observer/freeze/central-secant identity gates."""
    ids = tensor_ids(model, case['prompt_ids'] + case['shared'])
    set_depth(model, 8)
    plain = run_forward(model, ids, None, 0, 8, use_cache=False)
    native, logits = prefix_forward(model, ids)
    assert torch.equal(logits, plain.logits[0, -1].float())
    damped, _ = prefix_forward(model, ids, alpha=0.3)
    _, frozen = prefix_forward(model, ids, alpha=0.0)
    _, depth4 = prefix_forward(model, ids, depth=4)
    assert torch.equal(frozen, depth4)
    assert all((torch.equal(a, b) for a, b in zip(native.states[:5], damped.states[:5])))
    vector = directions(model, case)['branch']
    size = 0.005 * native.states[4].norm()
    positive, _ = prefix_forward(model, ids, depth=5, alpha=0.3, kick=(4, size * vector))
    negative, _ = prefix_forward(model, ids, depth=5, alpha=0.3, kick=(4, -size * vector))
    incoming = positive.states[4] - negative.states[4]
    raw = positive.raw[4] - negative.raw[4]
    accepted = positive.states[5] - negative.states[5]
    denominator = float(incoming @ vector)
    assert denominator > 0
    assert abs(float(accepted @ vector) / denominator - (0.7 + 0.3 * float(raw @ vector) / denominator)) < 0.1


def run(model, tokenizer, root, smoke=False, num_samples=None):
    from data.branches import read_cases
    cases, skipped, causal = read_cases(tokenizer, smoke, num_samples)
    preflight(model, cases[0])
    write_json(root / 'cases.json', cases)
    write_json(root / 'skipped.json', skipped)
    write_json(root / 'causal_ids.json', [c['id'] for c in causal])
    causal_ids = {c['id'] for c in causal}
    order = causal + [c for c in cases if c['id'] not in causal_ids]
    for case in order:
        path = root / 'probes' / f"{case['index']}.json"
        if not path.exists():
            write_json(path, probe_case(model, case))
        if case['id'] in causal_ids:
            path = root / 'interventions' / f"{case['index']}.json"
            if not path.exists():
                write_json(path, intervene_case(model, tokenizer, case))
        print(f"Actual prefix: {case['id']} complete", flush=True)
