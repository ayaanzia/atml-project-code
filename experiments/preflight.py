"""Numerical gates on the real model before any paired sweep."""
import torch
import numpy as np
from models.ouro import run_forward
from experiments.paired import measure


@torch.inference_mode()
def preflight(model, job, config):
    ids = torch.tensor([job['ids']] * 2, device=next(model.parameters()).device)
    ref = run_forward(model, ids).logits

    def probe(arm, alpha=1.0):
        return measure(model, job, config.seeds[0], config.sizes[0], alpha, arm, config)
    null = probe('null')
    assert not null[0][:, 0].any() and torch.equal(null[-1], ref)
    x, y = (probe('base'), probe('base', 0.3))
    assert x[3] == y[3] and torch.equal(x[-1][0], ref[0])
    assert np.isclose(x[0][1, 5], y[0][1, 5], rtol=1e-05)
    assert np.allclose(y[0][1:, 0], y[0][1:, 12], rtol=0.015)
    full = probe('mlp100')
    assert not full[1][:, 3].any()
    assert probe('map')[3] == x[3]
    f = probe('final')
    assert not f[0][:, 3:5].any()
    print(
        'Passed null, clean logits, matched kicks, raw proposal, mixing, MLP, map and causality checks',
        flush=True,
    )
