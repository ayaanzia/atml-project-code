"""Small causal shared-stack fixture; no pretrained weights or model dependency.

It exercises the same hook boundaries and attention dispatcher interface without
claiming numerical equivalence to the pretrained transformer.
"""
from types import SimpleNamespace
import torch
from torch import nn


def repeat_kv(value, groups):
    assert groups == 1
    return value


def eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling,
    dropout=0.0,
    **kwargs,
):
    score = query @ key.transpose(-1, -2) * scaling + attention_mask
    p = torch.softmax(score.float(), dim=-1).to(value.dtype)
    return ((p @ value).transpose(1, 2).contiguous(), p)


class Attention(nn.Module):

    def __init__(self, index):
        super().__init__()
        self.layer_idx = index
        self.num_key_value_groups = 1
        self.config = SimpleNamespace(num_hidden_layers=24)

    def forward(self, hidden):
        q = hidden.unsqueeze(1)
        n = hidden.shape[1]
        mask = torch.zeros(n, n, dtype=hidden.dtype, device=hidden.device)
        mask.masked_fill_(
            torch.ones(n, n, dtype=torch.bool, device=hidden.device).triu(1),
            -torch.inf,
        )
        out, _ = eager_attention_forward(self, q, q, q, mask, 0.25)
        return out.squeeze(2) * 0.01


class Layer(nn.Module):

    def __init__(self, index):
        super().__init__()
        self.self_attn = Attention(index)
        self.input_layernorm_2 = nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(8, 8, bias=False), nn.Tanh())
        self.post_attention_layernorm_2 = nn.Identity()

    def forward(self, hidden):
        hidden = hidden + self.input_layernorm_2(self.self_attn(hidden))
        return hidden + self.post_attention_layernorm_2(self.mlp(hidden)) * 0.01


class Stack(nn.Module):

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 8)
        self.layers = nn.ModuleList([Layer(i) for i in range(24)])
        self.norm = nn.RMSNorm(8)
        self.total_ut_steps = 8
        self.config = SimpleNamespace(total_ut_steps=8)


class ToyOuro(nn.Module):

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(123)
            self.model = Stack()
            self.lm_head = nn.Linear(8, 32, bias=False)
        self.config = SimpleNamespace(total_ut_steps=8, num_hidden_layers=24, eos_token_id=31)
        self.half().eval().requires_grad_(False)

    def forward(self, input_ids, **kwargs):
        hidden = self.model.embed_tokens(input_ids)
        for _ in range(self.model.total_ut_steps):
            for layer in self.model.layers:
                hidden = layer(hidden)
            hidden = self.model.norm(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden[:, -1:]))


def job():
    return dict(
        id='controlled',
        job_id='controlled',
        dataset='semantic',
        ids=[1, 2, 3, 4, 5],
        queries={'anchor': 2, 'final': 4},
        target=7,
        groups={'task_evidence': [1, 2]},
    )
