"""Eleven-arm, 50-question development generation sweep from the full damping study."""
import random
from configs.experiments import generation_arms
from data.gsm8k import development_bank
from data.prompts import task_config, task_prompt
from models.generation import decode_arm
from utils.scoring import score, percent_score, robust_extract, numeric
from utils.io import write_json, read_json


def run(model, tokenizer, root, num_samples=None, runtime=None):
    cfg = task_config()
    bank = random.Random(61023).sample(development_bank(), 50)
    if num_samples is not None:
        bank = bank[:num_samples]
    for question in bank:
        for arm in random.Random(912 + question['index']).sample(generation_arms(), 11):
            path = root / 'behavior' / 'records' / f"{question['index']:04d}_{arm['name']}.json"
            if path.exists():
                rec = read_json(path)
                assert rec['id'] == question['id'] and rec['condition'] == arm['name']
                continue
            prompt = task_prompt(cfg, question['question'], 3)
            rec = decode_arm(model, tokenizer, prompt, arm, stops=cfg['generation_kwargs']['until'])
            rec.update(
                id=question['id'],
                index=question['index'],
                cohort=question['cohort'],
                condition=arm['name'],
                alpha=arm['alpha'],
                target=question['target'],
                prompt=prompt,
            )
            rec.update(
                gpu_name=(runtime or {}).get('hardware', 'unknown'),
                runtime_id=(runtime or {}).get('model_implementation_sha256', 'unknown'),
                torch_version=(runtime or {}).get('torch', 'unknown'),
            )
            rec.update(score(cfg, rec['text'], question['target'], arm['name']))
            rec['percent_answer'], rec['percent_correct'] = percent_score(rec['text'], question['target'], robust_extract, numeric)
            rec['loop_token_cost'] = arm['depth'] * (len(rec['prompt_ids']) + rec['tokens'] - 1)
            write_json(path, rec)
            print(f"Generation: {question['id']} {arm['name']} complete", flush=True)
