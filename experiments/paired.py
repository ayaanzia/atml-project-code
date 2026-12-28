"""Clean/disturbed rows in one uncached eight-loop forward.

Hooks observe branch writes after branch RMSNorm and before residual addition.
The H4 row of proposal/incoming metrics is diagnostic only: it precedes the kick.
"""
import numpy as np
import torch
from models.ouro import run_forward
from models.recurrence import accept_lerp
from models.interventions import TLS
from utils.perturbations import location, inject
from utils.metrics import diff, frac, dot, cosine, angular
SCOLS = 'distance final_distance site_distance upstream downstream proposal incoming step_cos initial_cos signed_step raw_cos raw_signed predicted mix_residual clean_norm movement pre_distance pre_clean_norm post_clean_norm pre_angle post_angle clean_nll kick_nll clean_margin kick_margin'.split()
LCOLS = 'incoming outgoing att_response mlp_response att_signed mlp_signed cos relative angular'.split()


class Probe:
    """Track two rows through eight recurrent passes; inject exactly once at H4."""

    def __init__(self, model, job, seed, eps, alpha, arm, config):
        self.model, self.job, self.seed, self.eps, self.alpha, self.arm = (model, job, seed, eps, alpha, arm)
        self.site = location(job, seed, arm)
        self.completed_loops = self.calls = self.mlp_calls = 0
        self.states = []
        self.layers = []
        self.tokens = []
        self.strength = int(arm[3:]) / 100 if arm.startswith('mlp') else 0.0
        self.trace = config.trace_layers(arm, seed, eps)
        self.record = config.part == 'B' and self.site >= 0
        self.readout_positions = sorted(set(job['queries'].values())) if job['dataset'] == 'gsm8k' else [-1]
        targets = [job['targets'][i - job['P'] + 1] for i in self.readout_positions] if job['dataset'] == 'gsm8k' else [job['target']]
        self.targets = torch.tensor(targets, device=next(model.parameters()).device)[None, :, None].expand(2, -1, 1)

    def mlp(self, mod, args, out):
        """Remove the requested fraction before the MLP branch RMSNorm."""
        self.mlp_calls += 1
        if self.completed_loops >= 4 and self.strength:
            incoming_difference = out.clone()
            incoming_difference[1] = out[0] if self.strength == 1 else torch.lerp(out[1].float(), out[0].float(), self.strength).to(out.dtype)
            return incoming_difference

    def enter(self, mod, args, kw):
        if self.completed_loops >= 4:
            self.layer_input = args[0] if args else kw['hidden_states']

    def after_attention(self, mod, args, out):
        if self.completed_loops >= 4:
            self.attention_write = out

    def after_mlp(self, mod, args, out):
        if self.completed_loops >= 4:
            self.mlp_write = out

    def leave(self, mod, args, out):
        if self.completed_loops < 4:
            return
        y = out if torch.is_tensor(out) else out[0]
        incoming_difference, outgoing_difference, attention_write, mlp_write = (
            diff(self.layer_input),
            diff(y),
            diff(self.attention_write),
            diff(self.mlp_write),
        )
        self.layers.append(torch.stack([
            incoming_difference.norm(),
            outgoing_difference.norm(),
            attention_write.norm(),
            mlp_write.norm(),
            frac(
                dot(attention_write, incoming_difference),
                dot(incoming_difference, incoming_difference),
            ),
            frac(
                dot(mlp_write, incoming_difference),
                dot(incoming_difference, incoming_difference),
            ),
            cosine(incoming_difference, outgoing_difference),
            frac(outgoing_difference.norm(), y[0].float().norm()),
            angular(y),
        ]))
        self.layer_input = self.attention_write = self.mlp_write = None

    def inject(self, accepted):
        """Apply the paired kick and retain its realized FP16 difference and hash."""
        accepted, self.initial_difference, self.signature = inject(
            accepted,
            self.job,
            self.seed,
            self.eps,
            self.arm,
            self.site,
            self.previous,
        )
        self.initial = self.initial_difference.norm()
        return accepted

    def norm(self, mod, args, out):
        """Accept the normalized proposal, then compute raw and accepted disturbance metrics."""
        self.completed_loops += 1
        assert self.calls == 24 * self.completed_loops
        if self.completed_loops < 4:
            self.previous = out
            return out
        raw = diff(out)
        if self.completed_loops == 4:
            assert torch.equal(out[0], out[1])
            accepted = self.inject(out)
        elif self.alpha == 1:
            accepted = out
        else:
            accepted = accept_lerp(self.previous, out, self.alpha)
        disturbance = diff(accepted)
        last = diff(self.previous)
        tok = disturbance.norm(dim=-1)
        if self.record:
            self.tokens.append(tok)
        site = self.site
        source_distance = tok[site] if site >= 0 else tok.new_zeros(())
        downstream_distance = tok[site + 1:].norm() if site >= 0 else tok.new_zeros(())
        upstream_distance = tok[:site].norm() if site >= 0 else tok.new_zeros(())
        incoming_difference = args[0]
        pre_norm_difference = diff(incoming_difference)
        raw_projection = frac(dot(raw, last), dot(last, last))
        predicted = (1 - self.alpha) * last + self.alpha * raw
        scores = self.model.lm_head(accepted[:, self.readout_positions, :]).float()
        gold = scores.gather(-1, self.targets).squeeze(-1)
        loss = (scores.logsumexp(-1) - gold).mean(-1)
        scores.scatter_(-1, self.targets, -torch.inf)
        margin = (gold - scores.amax(-1)).mean(-1)
        # H4 diagnostics precede the injection; interpret proposal metrics only for loops 5-8.
        self.states.append(torch.stack([
            disturbance.norm(),
            tok[-1],
            source_distance,
            upstream_distance,
            downstream_distance,
            raw.norm(),
            last.norm(),
            cosine(disturbance, last),
            cosine(disturbance, self.initial_difference),
            frac(dot(disturbance, last), dot(last, last)),
            cosine(raw, last),
            raw_projection,
            predicted.norm(),
            (disturbance - predicted).norm(),
            accepted[0].float().norm(),
            (accepted[0].float() - self.previous[0].float()).norm(),
            pre_norm_difference.norm(),
            incoming_difference[0].float().norm(),
            out[0].float().norm(),
            angular(incoming_difference),
            angular(out),
            loss[0],
            loss[1],
            margin[0],
            margin[1],
        ]))
        self.previous = accepted
        return accepted


@torch.inference_mode()
def measure(model, job, seed, eps, alpha, arm, config):
    """Execute one uncached paired forward; always remove hooks, including on failure."""
    probe = Probe(model, job, seed, eps, alpha, arm, config)
    ids = torch.tensor([job['ids']] * 2, device=next(model.parameters()).device)
    hooks = []
    try:
        TLS.probe = probe
        for layer in model.model.layers:
            hooks.append(layer.mlp.register_forward_hook(probe.mlp))
            if probe.trace:
                hooks.extend([
                    layer.register_forward_pre_hook(probe.enter, with_kwargs=True),
                    layer.input_layernorm_2.register_forward_hook(probe.after_attention),
                    layer.post_attention_layernorm_2.register_forward_hook(probe.after_mlp),
                    layer.register_forward_hook(probe.leave),
                ])
        hooks.append(model.model.norm.register_forward_hook(probe.norm))
        logits = run_forward(model, ids).logits
    finally:
        TLS.probe = None
        for hook in hooks:
            hook.remove()
    assert probe.completed_loops == 8 and probe.calls == probe.mlp_calls == 192 and torch.isfinite(logits).all()
    states_array = torch.stack(probe.states).cpu().numpy()
    assert np.isfinite(states_array).all() and (states_array[0, 0] > 0 or arm == 'null')
    layer_array = torch.stack(probe.layers).cpu().numpy() if probe.trace else None
    if layer_array is not None:
        assert layer_array.shape == (96, len(LCOLS)) and np.isfinite(layer_array).all()
    token_array = torch.stack(probe.tokens).cpu().numpy() if probe.record else None
    if token_array is not None:
        assert not token_array[:, :probe.site].any(), 'A causal prefix changed upstream'
    return (states_array, layer_array, token_array, probe.signature, probe.site, logits)
