"""Clean attention drift and common-dose-rule rival/control sentence interventions.

Rows are normalized in FP32 for statistics. TV is averaged across all heads
and all 24 layers at the designated readout query. The causal edit affects
only that query; this differs from the paired map replacement in A/B.
The arms share a feasible-dose rule, but realized doses can diverge with their trajectories.
"""
import sys
import inspect
import contextlib
import threading
import torch
import numpy as np
TLS = threading.local()
ATTN_METRICS = ('entropy', 'max_weight', 'sink_mass', 'tv_d4', 'tv_previous')


def install_attention(model):
    """Call the official eager implementation first; observer returns its exact output."""
    remote = sys.modules[type(model.model.layers[0].self_attn).__module__]
    original = remote.eager_attention_forward
    assert {
        'module',
        'query',
        'key',
        'value',
        'attention_mask',
        'scaling',
        'dropout',
    } <= set(inspect.signature(original).parameters)
    repeat = remote.repeat_kv

    def dispatch(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        output, weights = original(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            **kwargs,
        )
        monitor = getattr(TLS, 'attention', None)
        if monitor is None:
            return (output, weights)
        return monitor.process(module, output, weights, value, repeat)
    remote.eager_attention_forward = dispatch
    return (remote, original)


class Attention:

    def __init__(self, case, mode=None, rival=None, control=None, profile=True):
        self.case, self.mode = (case, mode)
        self.rival, self.control, self.profile = (rival, control, profile)
        self.key_names = list(case['groups'])
        self.query_names = list(case['queries'])
        self.calls = 0
        self.active = 0
        self.anchor, self.previous = ({}, {})
        self.stats, self.doses = ([], [])
        self.positions = list(case['queries'].values())
        self.edit_pos = case['probe_pos']

    def __enter__(self):
        assert getattr(TLS, 'attention', None) is None
        TLS.attention = self
        return self

    def __exit__(self, *exc):
        TLS.attention = None

    def process(self, module, out, p, value, repeat):
        layer = module.layer_idx
        layers = module.config.num_hidden_layers
        loop = self.calls // layers + 1
        assert layer == self.calls % layers and p.shape[0] == 1
        assert p.shape[-2:] == (len(self.case['ids']), len(self.case['ids']))
        self.calls += 1
        device = p.device
        pos = torch.tensor(self.positions, device=device)
        rows = p[0].index_select(1, pos).float()
        rows = rows / rows.sum(-1, keepdim=True).clamp_min(1e-20)
        if loop == 4:
            self.anchor[layer] = rows.clone()
        if self.mode and loop >= 5:
            ri = self.positions.index(self.edit_pos)
            old = rows[:, ri].clone()
            ref = self.anchor[layer][:, ri]
            rm = torch.zeros(old.shape[-1], dtype=torch.bool, device=device)
            cm = rm.clone()
            rm[self.case['groups'][self.rival]] = True
            cm[self.case['groups'][self.control]] = True
            rival_mass = old[:, rm].sum(-1, keepdim=True)
            ctrl_mass = old[:, cm].sum(-1, keepdim=True)
            ref_mass = ref[:, rm].sum(-1, keepdim=True)
            dose = 0.75 * (rival_mass - ref_mass).clamp_min(0.0)
            dose = torch.minimum(dose, 0.9 * torch.minimum(rival_mass, ctrl_mass))
            mask = rm if self.mode == 'suppress_rival' else cm
            mass = old[:, mask].sum(-1, keepdim=True)
            dose = torch.where((mass < 1 - 1e-06) & (mass > 1e-20), dose, torch.zeros_like(dose))
            new = torch.where(
                mask,
                old * (1 - dose / mass.clamp_min(1e-20)),
                old * (1 + dose / (1 - mass).clamp_min(1e-20)),
            )
            assert bool(torch.isfinite(new).all()) and float((new.sum(-1) - 1).abs().max()) < 0.0001
            if bool((dose > 0).any()):
                actual = new.to(p.dtype)
                p[0, :, self.edit_pos, :] = actual
                vv = repeat(value, module.num_key_value_groups)
                z = torch.matmul(p[0, :, self.edit_pos:self.edit_pos + 1], vv[0]).transpose(0, 1)
                out[0, self.edit_pos:self.edit_pos + 1] = z
                rows[:, ri] = actual.float() / actual.float().sum(-1, keepdim=True).clamp_min(1e-20)
            self.doses.append(dict(
                loop=loop,
                layer=layer,
                mean_dose=float(dose.mean()),
                modified_heads=int((dose > 0).sum()),
            ))
            self.active += 1
        if self.profile:
            previous = self.previous.get(layer)
            anchor = self.anchor.get(layer)
            entropy = -(rows * rows.clamp_min(1e-30).log()).sum(-1)
            denominator = (pos.float() + 1).clamp_min(2).log()[None]
            entropy = entropy / denominator
            zero = torch.zeros_like(entropy)
            vals = [
                entropy,
                rows.max(-1).values,
                rows[..., 0],
                (rows - anchor).abs().sum(-1) * 0.5 if anchor is not None else zero,
                (rows - previous).abs().sum(-1) * 0.5 if previous is not None else zero,
            ]
            for name in self.key_names:
                indices = self.case['groups'][name]
                vals.append(rows[..., indices].sum(-1) if indices else zero)
            self.stats.append(torch.stack(vals).detach())
        self.previous[layer] = rows.detach()
        return (out, p)

    def verify(self, layers, depth):
        assert self.calls == layers * depth
        if self.mode:
            assert self.active == layers * max(0, depth - 4)

    def data(self):
        if not self.profile:
            return None
        return torch.stack(self.stats).cpu().numpy().astype(np.float32).reshape(
            -1,
            24,
            len(ATTN_METRICS) + len(self.key_names),
            self.stats[0].shape[1],
            len(self.positions),
        )


@contextlib.contextmanager
def attention_session(model):
    remote, original = install_attention(model)
    try:
        yield
    finally:
        remote.eager_attention_forward = original
        TLS.attention = None
