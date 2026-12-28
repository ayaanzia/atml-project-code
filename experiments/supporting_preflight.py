"""Real-model observer/freeze/early-state and cached-generation parity gates."""
import torch
import numpy as np
from models.ouro import set_depth, run_forward
from models.generation import arm_forward
from data.prompts import task_config, task_prompt
from configs.experiments import generation_arms
from experiments.clean import trace_forward, readout


def compare_arrays(a, b):
    import numpy as np
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or not np.isfinite(a).all() or (not np.isfinite(b).all()):
        return {'finite': False, 'max_abs': None, 'rms': None, 'relative_rms': None}
    delta = a - b
    return {
        'finite': True,
        'max_abs': float(np.max(np.abs(delta))),
        'rms': float(np.sqrt(np.mean(delta ** 2))),
        'relative_rms': float(np.sqrt(np.mean(delta ** 2)) / max(np.sqrt(np.mean(a ** 2)), 1e-08)),
    }


def comparison_ok(x, abs_tol=0.25, rel_tol=0.01):
    return x['finite'] and x['max_abs'] <= abs_tol and (x['relative_rms'] <= rel_tol)


@torch.inference_mode()
def quick_preflight(model, tok, case, question):
    ids = torch.tensor([case['ids']], device=next(model.parameters()).device)
    set_depth(model, 8)
    plain = run_forward(model, ids, None, 0, 8, use_cache=False)
    native, _, att, z = trace_forward(model, case, 1.0, profile=True)
    assert torch.equal(plain.logits, z), 'Observation changed vanilla logits'
    damp, _, _, _ = trace_forward(model, case, 0.3)
    freeze, _, _, fz = trace_forward(model, case, 0.0)
    assert all((torch.equal(a, b) for a, b in zip(native[:5], damp[:5])))
    assert all((torch.equal(a, b) for a, b in zip(native[:5], freeze[:5])))
    assert not torch.equal(native[5], damp[5])
    assert all((torch.equal(freeze[4], x) for x in freeze[5:]))
    set_depth(model, 4)
    d4 = run_forward(model, ids, None, 0, 4, use_cache=False)
    assert torch.equal(d4.logits, fz), 'Freeze differs from d4'
    rival = readout(model, native[-1], case)['rival_token']
    ctrl = next((k for k in case['candidate_ids'] if k not in {rival, case['gold']}))
    _, _, edited, _ = trace_forward(
        model,
        case,
        1.0,
        mode='suppress_rival',
        rival=f'obj_{rival}',
        control=f'obj_{ctrl}',
    )
    assert edited.active == 4 * 24
    pos = case['probe_pos']
    v = torch.ones_like(native[4][0, pos].float())
    kicked, _, _, _ = trace_forward(
        model,
        case,
        1.0,
        kick=(pos, v / v.norm() * 0.005 * native[4][0, pos].float().norm()),
    )
    assert float((kicked[4][0, pos].float() - native[4][0, pos].float()).norm()) > 0
    p = tok(
        task_prompt(task_config(), question['question'], 3),
        return_tensors='pt',
        add_special_tokens=False,
    ).input_ids.to(ids.device)
    tests = []
    for arm in [a for a in generation_arms() if a['name'] in {'native_d4', 'native_d8', 'damp_030_d8', 'damp_000_d8'}]:
        set_depth(model, arm['depth'])
        c = arm_forward(model, p, None, 0, arm, use_cache=True)
        n = c.logits[:, -1].argmax(-1, keepdim=True)
        c = arm_forward(model, n, c.past_key_values, p.shape[1], arm, use_cache=True)
        u = arm_forward(model, torch.cat([p, n], dim=1), None, 0, arm, use_cache=False)
        x, y = (c.logits[0, -1].float().cpu().numpy(), u.logits[0, -1].float().cpu().numpy())
        stats = compare_arrays(x, y)
        assert comparison_ok(stats, 0.25, 0.01) and x.argmax() == y.argmax(), (arm, stats)
        tests.append(dict(arm=arm['name'], **stats))
    return dict(
        observer_exact=True,
        early_loops_exact=True,
        freeze_exact=True,
        causal_hook_calls=edited.active,
        nonzero_kick=True,
        cache_checks=tests,
    )
