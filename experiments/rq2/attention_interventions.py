"""RQ2: original A grid with Q/K/V/map controls and graded MLP replacement."""
from configs.experiments import ProbeConfig, RQ2_ARMS


def configuration(seeds=(42, 43, 44), sizes=(0.01, 0.02), arms=None):
    return ProbeConfig('A', tuple(seeds), tuple(sizes), arms=tuple(arms or RQ2_ARMS))
