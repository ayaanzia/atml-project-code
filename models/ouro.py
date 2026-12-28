"""Load pinned official custom code; one frozen FP16 replica per selected device."""
import inspect
import hashlib
import torch
from configs.model import ModelConfig, TRANSFORMERS_VERSION, LAYERS


def set_depth(model, depth):
    model.model.total_ut_steps = depth
    model.config.total_ut_steps = depth
    model.model.config.total_ut_steps = depth
    assert model.model.total_ut_steps == model.config.total_ut_steps == depth


def run_forward(model, ids, cache=None, past=0, depth=8, use_cache=False):
    import torch
    device = ids.device
    pos = torch.arange(past, past + ids.shape[1], device=device)
    kwargs = dict(
        input_ids=ids,
        attention_mask=torch.ones(
            (ids.size(0), past + ids.shape[1]),
            dtype=torch.long,
            device=device,
        ),
        cache_position=pos,
        position_ids=pos.unsqueeze(0).expand(ids.size(0), -1),
        past_key_values=cache,
        use_cache=use_cache,
        exit_at_step=depth - 1,
        logits_to_keep=1,
        return_dict=True,
    )
    result = model(**kwargs)
    if use_cache:
        cache_check(
            result.past_key_values,
            depth,
            model.config.num_hidden_layers,
            past + ids.shape[1],
        )
    return result


def cache_check(cache, depth, layers, expected):
    assert len(cache.key_cache) == len(cache.value_cache) == depth * layers
    assert all((k is not None and v is not None and (k.shape[2] == v.shape[2] == expected) for k, v in zip(cache.key_cache, cache.value_cache)))


def load_model(config=ModelConfig()):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f'Install transformers=={TRANSFORMERS_VERSION}; found {transformers.__version__}')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(
        config.model,
        revision=config.revision,
        trust_remote_code=True,
        use_fast=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model,
        revision=config.revision,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        attn_implementation='eager',
        low_cpu_mem_usage=True,
    )
    model = model.eval().requires_grad_(False).to(config.device)
    assert tokenizer.is_fast and len(model.model.layers) == LAYERS
    assert model.config._attn_implementation == 'eager'
    set_depth(model, 8)
    return (model, tokenizer)


def runtime_info(model):
    """Record package and remote implementation identity for every fresh run."""
    import importlib.metadata
    remote_path = inspect.getfile(type(model))
    return dict(
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(next(model.parameters()).device) if next(model.parameters()).is_cuda else 'CPU',
        versions={p: importlib.metadata.version(p) for p in ('transformers', 'numpy', 'pandas', 'accelerate')},
        model_implementation_sha256=hashlib.sha256(open(remote_path, 'rb').read()).hexdigest(),
    )
