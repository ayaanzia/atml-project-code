"""RQ1: original B grid, including direction, token sites, map and RMSNorm controls."""
from configs.experiments import ProbeConfig, RQ1_ARMS


def configuration(seeds=(42, 43, 44), sizes=(0.01, 0.02), arms=None):
    return ProbeConfig('B', tuple(seeds), tuple(sizes), arms=tuple(arms or RQ1_ARMS))
