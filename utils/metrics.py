"""A/B finite-distance metrics. All distances use disturbed minus clean in FP32.

Gain divides by the actual FP16 loop-4 injection, not its requested magnitude.
Signed projections use the incoming disturbance, never a fitted eigenvector.
"""
import math
import torch.nn.functional as F


def diff(states):
    return states[1].float() - states[0].float()


def frac(states, denominator):
    return states / denominator.clamp_min(1e-20)


def dot(states, denominator):
    return (states * denominator).sum()


def cosine(states, denominator):
    return frac(dot(states, denominator), states.norm() * denominator.norm())


def angular(states):
    return diff(F.normalize(states.float(), dim=-1)).norm() / math.sqrt(states.shape[1])
