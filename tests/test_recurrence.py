"""Boundary arithmetic, early-loop preservation, freeze and raw-state geometry."""
import torch
from models.recurrence import accept_lerp, accept_update
from models.trajectory import Boundary


def test_native_returns_unchanged_proposal():
    old = torch.tensor([-65504.0, 1.0], dtype=torch.float16)
    new = torch.tensor([65504.0, -1.0], dtype=torch.float16)
    assert accept_lerp(old, new, 1.0) is new
    assert accept_update(old, new, 1.0) is new


def test_two_recorded_mixing_equations():
    old = torch.tensor([[1.0, 2.0]], dtype=torch.float16)
    new = torch.tensor([[3.0, -2.0]], dtype=torch.float16)
    expected = torch.tensor([[1.6, 0.8]], dtype=torch.float16)
    assert torch.equal(accept_lerp(old, new, 0.3), expected)
    assert torch.equal(accept_update(old, new, 0.3), expected)
    assert torch.equal(accept_lerp(old, new, 0.0), old)


def test_boundary_preserves_four_loops_and_freezes():
    hook = Boundary(None, 0.0)
    embedding = torch.ones(1, 3, 4, dtype=torch.float16)
    hook.embed(None, None, embedding)
    for loop in range(1, 9):
        proposal = torch.full_like(embedding, loop + 1)
        changed = hook.norm(None, None, proposal)
        if loop <= 4:
            assert changed is None
            assert torch.equal(hook.states[-1], proposal)
        else:
            assert torch.equal(changed, hook.states[4])
            assert hook.rows[-1]['accepted_norm'] == 0
    assert hook.rows[-1]['raw_norm'] > 0


def test_mixing_disturbance_identity_before_rounding():
    previous = torch.tensor([[1.0, 2.0], [1.1, 2.1]])
    proposal = torch.tensor([[3.0, 4.0], [3.4, 3.8]])
    new = accept_lerp(previous, proposal, 0.3)
    old_diff = previous[1] - previous[0]
    raw_diff = proposal[1] - proposal[0]
    torch.testing.assert_close(new[1] - new[0], 0.7 * old_diff + 0.3 * raw_diff)
