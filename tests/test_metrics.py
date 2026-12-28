"""Controlled-tensor checks for norms, angular distance and paired averaging."""
import numpy as np
import pandas as pd
import torch
from utils.metrics import cosine, angular, diff, frac, dot
from analysis.statistics import questions, continuous_pair, paired_row


def test_norm_and_projection_distinguish_rotation():
    initial = torch.tensor([1.0, 0.0])
    rotated = torch.tensor([0.0, 2.0])
    assert frac(rotated.norm(), initial.norm()) == 2
    assert cosine(rotated, initial) == 0
    assert frac(dot(rotated, initial), dot(initial, initial)) == 0


def test_angular_is_token_unit_chord():
    states = torch.tensor([[[1.0, 0.0], [0.0, 2.0]], [[2.0, 0.0], [0.0, 4.0]]])
    assert angular(states) == 0
    assert diff(states).norm() > 0
    states[1] = -states[0]
    torch.testing.assert_close(angular(states), torch.tensor(2.0))


def test_seeds_then_replays_then_questions():
    frame = pd.DataFrame(dict(
        dataset=['gsm8k'] * 5,
        id=['a'] * 4 + ['b'],
        job=['a2', 'a2', 'a4', 'a4', 'b2'],
        gain=[0, 2, 4, 6, 10],
    ))
    result = questions(frame, [], ['gain']).set_index('id').gain
    assert result['a'] == 3 and result['b'] == 10
    assert result.mean() == 6.5


def test_paired_bootstrap_collapses_repeated_rows():
    a = pd.DataFrame(dict(id=['a', 'a', 'b'], gain=[1.0, 3.0, 5.0]))
    b = pd.DataFrame(dict(id=['a', 'b', 'b'], gain=[4.0, 6.0, 8.0]))
    result = continuous_pair(a, b, 'gain')
    assert result['n'] == 2 and result['delta'] == 2
    assert result['ci_low'] == result['ci_high'] == 2


def test_binary_pairs_preserve_fixes_and_breaks():
    a = pd.DataFrame(dict(id=list('abcd'), correct=[1, 1, 0, 0]))
    b = pd.DataFrame(dict(id=list('abcd'), correct=[1, 0, 1, 1]))
    row = paired_row(a, b, 'correct', 'base', 'arm', 'test')
    assert row['fixes'] == 2 and row['breaks'] == 1 and (row['delta'] == 0.25)
    assert row['mcnemar_p'] == 1.0
