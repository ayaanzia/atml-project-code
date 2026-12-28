"""Greedy cached generation with fresh per-forward damping state and per-depth KV."""
import time
import torch
from models.ouro import set_depth, run_forward, cache_check
from models.recurrence import accept_update


class DampingHook:

    def __init__(self, model, arm):
        self.model, self.arm = (model, arm)
        self.previous = None
        self.count = 0

    def embed(self, module, args, output):
        assert self.previous is None
        self.previous = output

    def norm(self, module, args, proposal):
        self.count += 1
        active = self.count in self.arm['loops']
        if active:
            previous = self.previous.float()
            proposal = (previous + self.arm['alpha'] * (proposal.float() - previous)).to(proposal.dtype)
        self.previous = proposal
        return proposal if active else None

    def __enter__(self):
        self.handles = [
            self.model.model.embed_tokens.register_forward_hook(self.embed),
            self.model.model.norm.register_forward_hook(self.norm),
        ]
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


def arm_forward(model, ids, cache, past, arm, use_cache=True):
    with DampingHook(model, arm) as hook:
        result = run_forward(model, ids, cache, past, arm['depth'], use_cache)
    assert hook.count == arm['depth']
    if use_cache:
        cache_check(
            result.past_key_values,
            arm['depth'],
            model.config.num_hidden_layers,
            past + ids.shape[1],
        )
    return result


@torch.inference_mode()
def decode_arm(model, tokenizer, prompt, arm, stops=(), max_tokens=512):
    device = next(model.parameters()).device
    set_depth(model, arm['depth'])
    encoded = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    full = encoded
    cache = None
    past = 0
    generated = []
    eos = model.config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.monotonic()
    reason = 'limit'
    for i in range(max_tokens):
        ids = full if i == 0 else full[:, -1:]
        result = arm_forward(model, ids, cache, past, arm)
        cache = result.past_key_values
        past = full.shape[1]
        logits = result.logits[0, -1].float()
        assert torch.isfinite(logits).all()
        token = int(logits.argmax())
        generated.append(token)
        text = tokenizer.decode(
            generated,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if token in eos:
            reason = 'eos'
            break
        if any((stop in text for stop in stops)):
            reason = 'stop'
            break
        full = torch.cat((full, torch.tensor([[token]], device=device)), dim=1)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.monotonic() - start
    text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    for stop in stops:
        text = text.split(stop, 1)[0]
    return dict(
        prompt_ids=encoded[0].cpu().tolist(),
        token_ids=generated,
        text=text,
        stop_reason=reason,
        tokens=len(generated),
        seconds=seconds,
        depth=arm['depth'],
    )
