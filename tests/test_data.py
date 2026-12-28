"""Immutable input schema, exact question IDs, prompt construction and exclusions."""
import json
from collections import Counter
from data.gsm8k import replay_bank, development_bank, INPUTS
from data.replay import pilot_ids, span
from data.prompts import task_config, task_prompt
from data.branches import first_divergence
from utils.scoring import score


def test_cohort_sizes_and_replay_schema():
    oracle = replay_bank()
    semantic = json.loads((INPUTS / 'synthetic_receivers.json').read_text())
    assert len(oracle) == 30 and len(semantic) == 48
    assert len({q['id'] for q in oracle + semantic}) == 78
    assert oracle[0]['index'] == 1634
    assert all((set(q['responses']) == {'2', '4'} for q in oracle))
    assert all((set(q['worlds']) == {'receiver'} for q in semantic))
    assert Counter((q['template'] for q in semantic)) == dict(box=16, bag=16, basket=16)
    assert len(pilot_ids()) == 4


def test_prompts_match_exact_immutable_replays():
    cfg = task_config()
    for q in replay_bank():
        expected = task_prompt(cfg, q['question'], 3)
        for response in q['responses'].values():
            assert response['prompt'] == expected
            assert response['prompt_tokens'] > 0 and response['token_ids']


def test_no_measured_correctness_in_input_banks():

    def check(value):
        if isinstance(value, dict):
            assert not set(value).intersection({
                'correct',
                'archived_native',
                'gain',
                'robust_correct',
                'signed_gain',
                'states',
            })
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
    for path in INPUTS.glob('*.json'):
        check(json.loads(path.read_text()))


def test_branch_tokens_and_development_cohort():
    bank = development_bank()
    branches = json.loads((INPUTS / 'branch_replays.json').read_text())
    assert len(bank) == len(branches) == 50
    assert Counter((q['cohort'] for q in bank)) == dict(original30=30, new20=20)
    assert {r['index'] for r in branches} == {q['index'] for q in bank}
    assert sum((first_divergence(r['d4'], r['d8']) is None for r in branches)) == 1


def test_original_percentage_scoring_is_not_silently_fixed():
    cfg = task_config()
    assert score(cfg, 'The answer is 25%.', '25', 'native_d8')['robust_correct'] is False
    assert score(cfg, 'The answer is 25.', '25', 'native_d8')['robust_correct'] is True


def test_offsets_and_strict_prefix_divergence():
    assert span([(0, 1), (1, 4), (4, 4), (4, 8)], 2, 6) == [1, 3]
    assert first_divergence([1, 2], [1, 3]) == 1
    assert first_divergence([1], [1, 2]) is None
