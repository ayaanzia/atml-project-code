"""Hook integration, causality, clean branch invariance and MLP clamping."""
import numpy as np
import torch
from configs.experiments import ProbeConfig
from experiments.paired import measure
from models.ouro import run_forward
from models.interventions import attention_interventions
from toy_ouro import ToyOuro, job


def test_clean_branch_matches_unhooked_model_and_dispatcher_is_restored():
    import toy_ouro
    torch.set_num_threads(1)
    model = ToyOuro()
    case = job()
    original = toy_ouro.eager_attention_forward
    expected = run_forward(model, torch.tensor([case['ids']] * 2)).logits
    with attention_interventions(model):
        *_, logits = measure(model, case, 42, 0.01, 1.0, 'base', ProbeConfig('A'))
        assert torch.equal(logits[0], expected[0])
    assert toy_ouro.eager_attention_forward is original


def test_final_site_has_no_upstream_or_downstream_response():
    torch.set_num_threads(1)
    model = ToyOuro()
    with attention_interventions(model):
        states, layers, tokens, _, site, _ = measure(model, job(), 42, 0.02, 0.3, 'final', ProbeConfig('B'))
    assert site == 4 and (not states[:, 3:5].any())
    assert not tokens[:, :4].any()
    assert states[0, 0] > 0


def test_full_mlp_replacement_removes_recorded_response():
    torch.set_num_threads(1)
    model = ToyOuro()
    with attention_interventions(model):
        _, layers, _, _, _, _ = measure(model, job(), 42, 0.02, 1.0, 'mlp100', ProbeConfig('A'))
    assert layers.shape == (96, 9) and (not layers[:, 3].any())


def test_kicks_are_identical_across_policies_and_map_control():
    torch.set_num_threads(1)
    model = ToyOuro()
    config = ProbeConfig('A')
    with attention_interventions(model):
        results = [measure(model, job(), 42, 0.01, alpha, arm, config) for alpha, arm in [(1.0, 'base'), (0.3, 'base'), (1.0, 'map')]]
    assert len({r[3] for r in results}) == 1
    np.testing.assert_allclose(results[0][0][1, 5], results[1][0][1, 5], rtol=1e-05)
