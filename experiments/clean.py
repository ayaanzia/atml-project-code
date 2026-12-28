"""Shared supporting-study fixed-prefix forwards and readouts."""
import contextlib
import torch
from models.ouro import set_depth, run_forward
from models.trajectory import Boundary, cosine
from utils.attention import Attention, ATTN_METRICS


@torch.inference_mode()
def readout(model, state, case, full=False, rival=None):
    z = model.lm_head(state[0, case['probe_pos']:case['probe_pos'] + 1]).float()[0]
    gold = case['gold']
    alternative = z.clone()
    alternative[gold] = -torch.inf
    if rival is None:
        rival = max(
            (k for k in case['candidate_ids'] if k != gold),
            key=lambda k: float(z[k]),
        ) if case['candidate_ids'] else int(alternative.argmax())
    answer = dict(
        probe_gold_logit=float(z[gold]),
        probe_rival_logit=float(z[rival]),
        margin=float(z[gold] - z[rival]),
        best_other_margin=float(z[gold] - alternative.max()),
        top_token=int(z.argmax()),
        open_correct=bool(int(z.argmax()) == gold),
        gold_nll=float(-z.log_softmax(-1)[gold]),
        rival_token=int(rival),
    )
    if case['candidate_ids']:
        ids = case['candidate_ids']
        answer['candidate_correct'] = bool(ids[int(z[ids].argmax())] == gold)
    if full:

        def quality(pos, target):
            logits = model.lm_head(state[0, pos]).float()
            truth = torch.tensor(target, device=logits.device)
            losses = -logits.log_softmax(-1).gather(1, truth[:, None]).flatten()
            return (float(losses.mean()), float((logits.argmax(-1) == truth).float().mean()))
        answer['sample_nll'], answer['sample_token_accuracy'] = quality(case['eval_positions'], case['eval_targets'])
        answer['final_nll'], answer['final_token_accuracy'] = quality(case['final_positions'], case['final_targets'])
    return answer


@torch.inference_mode()
def trace_forward(
    model,
    case,
    alpha,
    *,
    profile=False,
    kick=None,
    mode=None,
    rival=None,
    control=None,
    metrics=True,
):
    device = next(model.parameters()).device
    ids = torch.tensor([case['ids']], device=device)
    set_depth(model, 8)
    hook = Boundary(model, alpha, kick, collect=metrics)
    att = Attention(case, mode, rival, control, profile) if profile or mode else None
    with hook, att if att else contextlib.nullcontext():
        result = run_forward(model, ids, None, 0, 8, use_cache=False)
    assert len(hook.states) == 9
    if att:
        att.verify(24, 8)
    if metrics:
        assert torch.equal(model.lm_head(hook.states[-1][:, -1:]), result.logits), 'Final boundary readout mismatch'
    return (hook.states, hook.rows, att, result.logits)


def summarize_attention(att, case, rival):
    if att is None or not att.profile:
        return []
    data = att.data()
    names = list(ATTN_METRICS) + list(case['groups'])
    query_name = 'final' if case['dataset'] == 'semantic' else 'final_numeric'
    qi = att.query_names.index(query_name)
    result = []
    for i, row in enumerate(data):
        metrics = {name: float(row[:, j, :, qi].mean()) if not (name == 'tv_d4' and i < 3) else None for j, name in enumerate(names)}
        metrics.update(loop=i + 1, query=query_name)
        if case['dataset'] == 'semantic':
            metrics['rival_object'] = metrics[f'obj_{rival}']
        result.append(metrics)
    return result


def direction_vectors(model, case, base_states, rival, seed):
    pos = case['probe_pos']
    anchor = base_states[4][0, pos].float()
    w = model.lm_head.weight
    harmful = w[rival].float() - w[case['gold']].float()
    harmful = harmful / harmful.norm().clamp_min(1e-12)
    generator = torch.Generator(device=anchor.device).manual_seed(seed)
    native_update = base_states[5][0, pos].float() - anchor
    vectors = {'error_plus': harmful, 'error_minus': -harmful}
    if float(native_update.norm()) > 1e-12:
        vectors['native_update'] = native_update / native_update.norm()
    for i in range(2):
        v = torch.randn(anchor.shape, device=anchor.device, generator=generator)
        vectors[f'random_{i}'] = v / v.norm().clamp_min(1e-12)
    return vectors


def gain_rows(model, case, base, kicked, rival):
    pos = case['probe_pos']
    initial = kicked[4][0, pos].float() - base[4][0, pos].float()
    denom = float(initial.norm())
    assert denom > 1e-12, 'Perturbation vanished in FP16'
    rows = []
    prev = initial
    for loop in range(4, 9):
        local = kicked[loop][0, pos].float() - base[loop][0, pos].float()
        full = kicked[loop].float() - base[loop].float()
        rows.append(dict(
            loop=loop,
            gain_local=float(local.norm()) / denom,
            gain_full=float(full.norm()) / denom,
            consecutive_alignment=cosine(local, prev) if loop > 4 else None,
            initial_alignment=cosine(local, initial),
            margin_base=readout(model, base[loop], case, rival=rival)['margin'],
            margin_kicked=readout(model, kicked[loop], case, rival=rival)['margin'],
        ))
        prev = local
    return rows
