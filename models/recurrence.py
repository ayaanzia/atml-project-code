"""Two recorded FP32 mixing formulas; preserve their distinct rounding behavior."""
import torch


def accept_lerp(previous, proposal, alpha):
    """A/B worker formula after final RMSNorm. Alpha=1 returns native unchanged."""
    if alpha == 1:
        return proposal
    return torch.lerp(previous.float(), proposal.float(), alpha).to(proposal.dtype)


def accept_update(previous, proposal, alpha):
    """Supporting study formula after final RMSNorm, with explicit raw subtraction."""
    if alpha == 1:
        return proposal
    return (previous.float() + alpha * (proposal.float() - previous.float())).to(proposal.dtype)
