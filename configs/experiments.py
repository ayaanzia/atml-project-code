"""Executed grids. Repeated seeds, replay prefixes and sizes are not independent questions."""
from dataclasses import dataclass
RQ1_ARMS = (
    'base',
    'negative',
    'first',
    'early',
    'middle',
    'evidence',
    'random_site',
    'final',
    'local',
    'mid_map',
    'update',
)
RQ2_ARMS = ('base', 'Q', 'K', 'V', 'map', 'mlp10', 'mlp25', 'mlp50', 'mlp75', 'mlp100')
ALPHAS_MATH = (1.0, 0.3, 0.1, 0.25, 0.5, 0.75, 0.0)
ALPHAS_SEM = (1.0, 0.3, 0.1)


@dataclass(frozen=True)
class ProbeConfig:
    part: str
    seeds: tuple = (42, 43, 44)
    sizes: tuple = (0.01, 0.02)
    alphas: tuple = (1.0, 0.3)
    arms: tuple = ()

    def branches(self, seed):
        arms = self.arms or (RQ2_ARMS if self.part == 'A' else RQ1_ARMS)
        return tuple((arm for arm in arms if arm != 'update' or seed == self.seeds[0]))

    def trace_layers(self, arm, seed, eps):
        return arm in ('base', 'mlp100') or (self.part == 'A' and seed == self.seeds[0] and (eps == self.sizes[0]))


def generation_arms():
    arms = [dict(
        name=f'native_d{d}',
        depth=d,
        alpha=1.0,
        kind='native',
        loops=[],
    ) for d in (4, 5, 6, 7, 8)]
    arms += [dict(
        name=f'damp_{round(a * 100):03d}_d8',
        depth=8,
        alpha=a,
        kind='damping',
        loops=[5, 6, 7, 8],
    ) for a in (0.75, 0.5, 0.25, 0.3, 0.1, 0.0)]
    return arms
