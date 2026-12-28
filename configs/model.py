"""Checkpoint and arithmetic settings used by the executed experiments."""
from dataclasses import dataclass
MODEL = 'ByteDance/Ouro-1.4B'
REVISION = '574fa66cb8bf5abdc979642d01cf2b79b16bfab1'
TRANSFORMERS_VERSION = '4.57.6'
LAYERS = 24
DEPTH = 8


@dataclass(frozen=True)
class ModelConfig:
    model: str = MODEL
    revision: str = REVISION
    device: str = 'cuda:0'
