"""Exact public GSM8K questions and historical depth-2/depth-4 continuations.

The continuations are immutable experimental inputs, not regenerated answers.
The A/B cohort is the 30-question train-development oracle cohort (seed 20261226).
The supporting generation study reuses a separate 50-question development cohort.
"""
import json
from pathlib import Path
INPUTS = Path(__file__).resolve().parent / 'inputs'


def replay_bank():
    return json.loads((INPUTS / 'gsm8k_replays.json').read_text())


def development_bank():
    return json.loads((INPUTS / 'gsm8k_development.json').read_text())


def verify_public_dataset():
    """Retrieve public train split and fail if any selected text or target changed."""
    from datasets import load_dataset
    dataset = load_dataset('openai/gsm8k', 'main', split='train')
    assert len(dataset) == 7473
    for q in replay_bank() + development_bank():
        row = dataset[q['index']]
        assert row['question'] == q['question'], q['id']
        assert row['answer'].split('####')[-1].strip() == q['target'], q['id']
        if 'answer' in q:
            assert row['answer'] == q['answer']
    return dataset._fingerprint
