"""Paired perturbation scales, prefix-keyed RNG and site controls."""
import math
import torch
from utils.perturbations import inject, location
JOB = dict(job_id='controlled_prefix', ids=list(range(8)), groups={'question_numbers': [2, 3]})


def state():
    clean = torch.arange(1, 65, dtype=torch.float32).reshape(8, 8) / 10
    return torch.stack([clean, clean]).half()


def test_distributed_requested_relative_norm():
    h = state().float()
    changed, realized, _ = inject(h, JOB, 42, 0.01, 'base', -1, h)
    torch.testing.assert_close(
        realized.norm(dim=-1),
        h[0].norm(dim=-1) * 0.01,
        rtol=0.0001,
        atol=1e-06,
    )
    assert torch.equal(changed[0], h[0])


def test_matched_sites_have_equal_requested_energy():
    h = state().float()
    for arm in ['first', 'middle', 'final']:
        site = location(JOB, 42, arm)
        _, realized, _ = inject(h, JOB, 42, 0.02, arm, site, h)
        torch.testing.assert_close(
            realized.norm(),
            0.02 * h[0].norm() / math.sqrt(8),
            rtol=0.0001,
            atol=1e-06,
        )
        assert (realized.norm(dim=-1) > 0).sum() == 1


def test_local_uses_own_final_norm():
    h = state().float()
    _, d, _ = inject(h, JOB, 42, 0.01, 'local', 7, h)
    torch.testing.assert_close(d.norm(), 0.01 * h[0, -1].norm(), rtol=0.0001, atol=1e-06)


def test_seed_pairing_and_actual_fp16_denominator():
    h = state()
    _, d, sig = inject(h, JOB, 42, 0.01, 'base', -1, h)
    _, other, sig2 = inject(h, JOB, 42, 0.01, 'base', -1, h)
    assert torch.equal(d, other) and sig == sig2
    assert d.norm() > 0
    _, new, sig3 = inject(h, JOB, 43, 0.01, 'base', -1, h)
    assert sig3 != sig and (not torch.equal(d, new))


def test_negative_control_and_null():
    h = state().float()
    _, a, _ = inject(h, JOB, 42, 0.01, 'base', -1, h)
    _, b, _ = inject(h, JOB, 42, 0.01, 'negative', -1, h)
    torch.testing.assert_close(a, -b, atol=1e-06, rtol=0.0001)
    changed, zero, _ = inject(h, JOB, 42, 0.01, 'null', -1, h)
    assert not zero.any() and torch.equal(changed, h)


def test_update_direction_is_h4_minus_h3():
    h = state().float()
    previous = h.clone()
    previous[:, :, 0] -= 1
    _, delta, _ = inject(h, JOB, 42, 0.01, 'update', -1, previous)
    assert (delta[:, 0] > 0).all() and (not delta[:, 1:].any())
