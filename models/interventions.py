"""Privileged clean Q/K/V/map controls in loops 5-8; map keeps disturbed values."""
import contextlib
import sys
import threading
TLS = threading.local()


def install_probe(model):
    """Wrap official eager attention; maps are clean but values remain disturbed."""
    remote = sys.modules[type(model.model.layers[0].self_attn).__module__]
    original = remote.eager_attention_forward

    def dispatch(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        probe = getattr(TLS, 'probe', None)
        arm = ''
        if probe is not None:
            assert probe.calls == 24 * probe.completed_loops + module.layer_idx
            probe.calls += 1
            if probe.completed_loops >= 4:
                arm = probe.arm

        def same(x):
            return x[:1].expand_as(x).contiguous()
        if arm == 'Q':
            query = same(query)
        if arm == 'K':
            key = same(key)
        if arm == 'V':
            value = same(value)
        output, probabilities = original(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            **kw,
        )
        if arm in ('map', 'mid_map'):
            probabilities = same(probabilities)
            output = (probabilities @ remote.repeat_kv(value, module.num_key_value_groups)).transpose(1, 2).contiguous()
        return (output, probabilities)
    remote.eager_attention_forward = dispatch
    return (remote, original)


@contextlib.contextmanager
def attention_interventions(model):
    remote, original = install_probe(model)
    try:
        yield
    finally:
        remote.eager_attention_forward = original
        TLS.probe = None
