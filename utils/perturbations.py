"""Prefix-keyed random directions, matched impulses and realized FP16 kicks.

Distributed: epsilon times each token norm. Matched sites: epsilon times the
sequence norm / sqrt(sequence length). `local` uses the final token's own norm.
The update direction uses H4-H3 and only the first configured seed.
"""
import math
import hashlib
import torch
import torch.nn.functional as F
from utils.io import sha
from utils.metrics import diff


def location(job, seed, arm):
    """Choose the original token index for each site arm, including hash-keyed random sites."""
    length = len(job['ids'])
    pool = job['groups'].get('task_evidence') or job['groups'].get('question_numbers') or job['groups'].get('question')
    assert pool
    return {
        'first': 0,
        'early': length // 4,
        'middle': length // 2,
        'mid_map': length // 2,
        'evidence': pool[len(pool) // 2],
        'random_site': int(sha(['site', seed, job['job_id']])[:8], 16) % length,
        'final': length - 1,
        'local': length - 1,
    }.get(arm, -1)


def inject(states, job, seed, eps, arm, site, previous):
    """Construct the exact per-token direction and return the realized post-cast kick."""
    clean = states[0].float()
    generator = torch.Generator(device=states.device).manual_seed(int(sha([seed, job['job_id']])[:8], 16))
    noise = torch.randn(clean.shape, generator=generator, device=states.device)
    if arm == 'update':
        noise = clean - previous[0].float()
    delta = F.normalize(noise, dim=-1) * clean.norm(dim=-1, keepdim=True) * eps
    if arm == 'negative':
        delta = -delta
    if site >= 0:
        impulse = delta[site].clone()
        if arm != 'local':
            impulse = F.normalize(impulse, dim=0) * eps * clean.norm() / math.sqrt(len(clean))
        delta.zero_()
        delta[site] = impulse
    if arm == 'null':
        delta.zero_()
    states = states.clone()
    states[1] = (clean + delta).to(states.dtype)
    realized = diff(states)
    signature = hashlib.sha256(realized.cpu().numpy().tobytes()).hexdigest()
    return (states, realized, signature)
