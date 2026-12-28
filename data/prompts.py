"""Pinned lm-evaluation-harness task snapshot (MIT; see LICENSES)."""
from pathlib import Path
import yaml


def task_prompt(cfg, question, shots=3):
    from jinja2 import Environment, StrictUndefined
    env = Environment(undefined=StrictUndefined)
    src = env.from_string(cfg['doc_to_text'])
    tgt = env.from_string(cfg['doc_to_target'])
    sep = cfg.get('target_delimiter', ' ')
    delim = cfg.get('fewshot_delimiter', '\n\n')
    parts = [src.render(**ex) + sep + tgt.render(**ex) for ex in cfg['fewshot_config']['samples'][:shots]]
    return delim.join(parts + [src.render(question=question)])


def task_config():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs' / 'gsm8k-cot.yaml').read_text())
