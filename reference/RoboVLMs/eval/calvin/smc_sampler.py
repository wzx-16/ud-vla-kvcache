"""Self-rewarding SMC particle bookkeeping for masked-diffusion decoding.

This module implements the particle-weight arithmetic from Luo et al.,
"Self-Rewarding Sequential Monte Carlo for Masked Diffusion Language Models"
(arXiv:2602.01849).  Each particle is one denoising trajectory; its
incremental importance weight is the joint model confidence of the tokens it
committed during the step (paper Eq. 13), weights accumulate in log space
along the trajectory, and ancestors are multinomially resampled when the
effective sample size (paper Eq. 14) collapses.

It deliberately contains no model or environment dependencies so the
transitions can be unit-tested on CPU and called on action-token tensors
directly.
"""

from typing import Optional

import torch


def smc_commit_log_prob(
    committed_mask: torch.Tensor,
    candidate_probs: torch.Tensor,
    eps: float = 1e-20,
) -> torch.Tensor:
    """Incremental log-weight: sum of log confidence over committed tokens.

    ``committed_mask`` marks positions unmasked during this step (the set
    S_t in paper Eq. 13) and ``candidate_probs`` holds the model probability
    of the token each position now carries.  Returns a ``[batch]`` fp32
    tensor of per-particle log increments.
    """

    if not isinstance(committed_mask, torch.Tensor) or committed_mask.dtype != torch.bool:
        raise TypeError("committed_mask must be a bool torch.Tensor")
    if not isinstance(candidate_probs, torch.Tensor) or not candidate_probs.is_floating_point():
        raise TypeError("candidate_probs must be a floating-point torch.Tensor")
    if committed_mask.shape != candidate_probs.shape:
        raise ValueError(
            "committed_mask shape {} does not match candidate_probs shape {}".format(
                tuple(committed_mask.shape), tuple(candidate_probs.shape)
            )
        )
    if committed_mask.ndim != 2:
        raise ValueError("inputs must be [batch, positions] tensors")
    log_probs = torch.log(candidate_probs.float().clamp_min(eps))
    increments = torch.where(
        committed_mask, log_probs, torch.zeros_like(log_probs)
    )
    return increments.sum(dim=-1)


def smc_normalized_weights(log_weights: torch.Tensor) -> torch.Tensor:
    """Normalized particle weights in fp64; uniform fallback when degenerate.

    NaN entries are treated as impossible trajectories (-inf).  If every
    entry is non-finite, or the numerics underflow, the uniform distribution
    is returned so sampling never crashes mid-evaluation.
    """

    if not isinstance(log_weights, torch.Tensor) or log_weights.ndim != 1:
        raise ValueError("log_weights must be a 1-D [particles] torch.Tensor")
    if log_weights.numel() == 0:
        raise ValueError("log_weights must be non-empty")
    lw = log_weights.detach().to(torch.float64)
    lw = torch.where(
        torch.isnan(lw), torch.full_like(lw, float("-inf")), lw
    )
    if not torch.isfinite(lw).any():
        return torch.full_like(lw, 1.0 / lw.numel())
    weights = torch.exp(lw - lw.max())
    total = weights.sum()
    if not bool(torch.isfinite(total)) or total.item() <= 0.0:
        return torch.full_like(lw, 1.0 / lw.numel())
    return weights / total


def smc_effective_sample_size(log_weights: torch.Tensor) -> float:
    """ESS = 1 / sum_i w_i^2 over the normalized weights (paper Eq. 14)."""

    weights = smc_normalized_weights(log_weights)
    denom = weights.pow(2).sum().clamp_min(torch.finfo(torch.float64).tiny)
    return float(1.0 / denom)


def smc_resample_indices(
    log_weights: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Multinomial ancestor indices drawn from the normalized weights."""

    weights = smc_normalized_weights(log_weights).to(torch.float32)
    return torch.multinomial(
        weights, weights.numel(), replacement=True, generator=generator
    )
