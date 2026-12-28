"""Supporting clean-state geometry; raw-update EMA uses beta=.9, late loops only.

Distinct from the paired A/B tensor metrics: states include the embedding and
all eight boundaries; mixing uses previous + alpha * (proposal - previous).
"""
import torch


def cosine(a, b):
    denom = a.norm() * b.norm()
    return float(a.flatten() @ b.flatten() / denom) if float(denom) > 1e-12 else None


class Boundary:
    """Store accepted FP16 states, raw proposal metrics, and late EMA statistics."""

    def __init__(self, model, alpha, kick=None, collect=True):
        self.model, self.alpha, self.kick = (model, alpha, kick)
        self.collect = collect
        self.states, self.rows = ([], [])
        self.prev_raw = self.prev_accepted = self.ema = self.energy = None
        self.late_count = 0
        self.handles = []

    def embed(self, module, args, out):
        assert not self.states
        self.states.append(out.detach())

    def norm(self, module, args, out):
        loop = len(self.states)
        incoming = self.states[-1]
        if not self.collect:
            edited = loop > 4 and self.alpha != 1.0
            accepted = (incoming.float() + self.alpha * (out.float() - incoming.float())).to(out.dtype) if edited else out
            if loop == 4 and self.kick is not None:
                pos, delta = self.kick
                accepted = accepted.clone()
                accepted[0, pos] = (accepted[0, pos].float() + delta).to(out.dtype)
                edited = True
            self.states.append(accepted.detach())
            return accepted if edited else None
        raw = out.float() - incoming.float()
        edited = loop > 4 and self.alpha != 1.0
        accepted = (incoming.float() + self.alpha * raw).to(out.dtype) if edited else out
        if loop == 4 and self.kick is not None:
            pos, delta = self.kick
            accepted = accepted.clone()
            accepted[0, pos] = (accepted[0, pos].float() + delta).to(out.dtype)
            edited = True
        actual = accepted.float() - incoming.float()
        raw_norm = float(raw.norm())
        row = dict(
            loop=loop,
            state_norm=float(accepted.float().norm()),
            raw_norm=raw_norm,
            accepted_norm=float(actual.norm()),
            relative_raw=raw_norm / max(float(incoming.float().norm()), 1e-12),
            raw_cosine=cosine(raw, self.prev_raw) if self.prev_raw is not None else None,
            accepted_cosine=cosine(actual, self.prev_accepted) if self.prev_accepted is not None else None,
            raw_growth=raw_norm / max(float(self.prev_raw.norm()), 1e-12) if self.prev_raw is not None else None,
            distance_d4=None,
            persistence=None,
            fluctuation=None,
            persistence_fraction=None,
        )
        if loop > 4:
            self.late_count += 1
            self.ema = raw.clone() if self.ema is None else 0.9 * self.ema + raw
            mean_square = raw.square().mean()
            self.energy = mean_square if self.energy is None else 0.9 * self.energy + mean_square
            weight = (1 - 0.9 ** self.late_count) / (1 - 0.9)
            persistence = float((self.ema / weight).square().mean())
            total = float(self.energy / weight)
            fluctuation = max(0.0, total - persistence)
            row.update(
                distance_d4=float((accepted.float() - self.states[4].float()).norm()) / max(float(self.states[4].float().norm()), 1e-12),
                persistence=persistence,
                fluctuation=fluctuation,
                persistence_fraction=persistence / max(total, 1e-20),
            )
        elif loop == 4:
            row['distance_d4'] = 0.0
        self.rows.append(row)
        self.prev_raw, self.prev_accepted = (raw, actual)
        self.states.append(accepted.detach())
        return accepted if edited else None

    def __enter__(self):
        self.handles = [
            self.model.model.embed_tokens.register_forward_hook(self.embed),
            self.model.model.norm.register_forward_hook(self.norm),
        ]
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
