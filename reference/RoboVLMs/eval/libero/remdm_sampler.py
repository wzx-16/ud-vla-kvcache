"""Pure-PyTorch transitions for ReMasking Discrete Diffusion Models.

This module implements the two-branch ReMDM posterior from Wang et al.,
"Remasking Discrete Diffusion Models with Inference-Time Scaling" (Eq. 6),
and the validity bound and schedules described around Eq. 7.  It deliberately
contains no LIBERO or model-wrapper dependencies so it can be tested on CPU and
called on action-token tensors directly.

The caller samples one mask-free clean candidate per position from the model's
zero-mask distribution.  At positions that are already unmasked, the clean
candidate is canonicalized to the current token, matching the carry-over
parameterization used by masked diffusion models.  The ReMDM posterior then
reduces to one Bernoulli draw between that clean token and ``mask_token_id``.
"""

from typing import NamedTuple, Optional, Sequence, Union

import math

import torch


ScalarOrTensor = Union[float, torch.Tensor]


class ReMDMCoefficients(NamedTuple):
    """Per-position probabilities defining a ReMDM transition.

    ``sigma`` is the remasking probability for a currently decoded token.
    ``clean_if_unmasked`` and ``clean_if_masked`` are the clean-token mixture
    coefficients in the two branches of the ReMDM posterior (paper Eq. 6).
    """

    sigma: torch.Tensor
    clean_if_unmasked: torch.Tensor
    clean_if_masked: torch.Tensor


class ReMDMStepOutput(NamedTuple):
    """Result of one action-only ReMDM transition."""

    transition_ids: torch.Tensor
    clean_ids: torch.Tensor
    confidence: Optional[torch.Tensor]
    num_remasked: Union[int, torch.Tensor]
    num_unmasked: Union[int, torch.Tensor]

    @property
    def next_ids(self) -> torch.Tensor:
        """Alias for ``transition_ids`` for iterative sampler call sites."""

        return self.transition_ids


_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}
_STRATEGIES = {"cap", "rescale", "confidence"}


def _validate_ids(current_ids: torch.Tensor, mask_token_id: int) -> None:
    if not isinstance(current_ids, torch.Tensor):
        raise TypeError("current_ids must be a torch.Tensor")
    if current_ids.ndim != 2:
        raise ValueError(
            "current_ids must be an action-only [batch, action_tokens] tensor"
        )
    if current_ids.dtype not in _INTEGER_DTYPES:
        raise TypeError("current_ids must have an integer dtype")
    if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int):
        raise TypeError("mask_token_id must be an integer")


def _coefficient_dtype(*values: object) -> torch.dtype:
    # fp32 avoids unstable low-precision schedule arithmetic during bf16/fp16
    # model inference, while retaining fp64 when explicitly requested.
    for value in values:
        if isinstance(value, torch.Tensor) and value.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _broadcast_probability(
    value: ScalarOrTensor,
    name: str,
    reference: torch.Tensor,
    dtype: torch.dtype,
    validate_values: bool,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor) and not value.is_floating_point():
        raise TypeError("{} must be floating point".format(name))
    try:
        tensor = torch.as_tensor(value, device=reference.device, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise TypeError("{} must be a float or torch.Tensor".format(name)) from exc
    try:
        tensor, _ = torch.broadcast_tensors(
            tensor, torch.empty(reference.shape, device=reference.device, dtype=dtype)
        )
    except RuntimeError as exc:
        raise ValueError(
            "{} is not broadcastable to current_ids shape {}".format(
                name, tuple(reference.shape)
            )
        ) from exc
    if validate_values:
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError("{} must contain only finite values".format(name))
        if bool(((tensor < 0) | (tensor > 1)).any().item()):
            raise ValueError("{} must be in [0, 1]".format(name))
    return tensor


def _validate_eta(eta: float) -> float:
    if isinstance(eta, bool) or not isinstance(eta, (int, float)):
        raise TypeError("eta must be a scalar float")
    eta = float(eta)
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    return eta


def _canonical_confidence(
    confidence: torch.Tensor,
    current_ids: torch.Tensor,
    mask_token_id: int,
    dtype: torch.dtype,
    validate_values: bool,
) -> torch.Tensor:
    if not isinstance(confidence, torch.Tensor):
        raise TypeError("confidence must be a torch.Tensor")
    if confidence.shape != current_ids.shape:
        raise ValueError("confidence must have the same shape as current_ids")
    if confidence.device != current_ids.device:
        raise ValueError("confidence must be on the same device as current_ids")
    if not confidence.is_floating_point():
        raise TypeError("confidence must have a floating-point dtype")

    masked = current_ids.eq(mask_token_id)
    active_confidence = confidence[~masked]
    if validate_values and active_confidence.numel() > 0:
        if not bool(torch.isfinite(active_confidence).all().item()):
            raise ValueError("confidence must be finite at unmasked positions")
        if bool(
            ((active_confidence < 0) | (active_confidence > 1)).any().item()
        ):
            raise ValueError(
                "confidence must be a sampled-token probability in [0, 1]"
            )

    # The paper's confidence state psi is the sampled-token probability at the
    # most recent mask -> token event.  +inf makes masked positions contribute
    # exactly zero to exp(-psi), including when every position is masked.
    canonical = confidence.to(dtype=dtype).clone()
    canonical.masked_fill_(masked, float("inf"))
    return canonical


def remdm_coefficients(
    current_ids: torch.Tensor,
    *,
    mask_token_id: int,
    alpha_t: ScalarOrTensor,
    alpha_s: ScalarOrTensor,
    strategy: str,
    eta: float = 1.0,
    confidence: Optional[torch.Tensor] = None,
    validate_tensor_values: bool = True,
) -> ReMDMCoefficients:
    """Compute exact ReMDM posterior coefficients for action-token positions.

    Args:
        current_ids: Integer tensor shaped ``[batch, action_tokens]`` holding
            :math:`z_t`.
        mask_token_id: ID of the absorbing mask token.
        alpha_t: Clean-data probability at the current (noisier) time.  A
            scalar or tensor broadcastable to ``current_ids``.
        alpha_s: Clean-data probability at the next (less noisy) time.  It
            must be broadcastable and satisfy ``alpha_s >= alpha_t``.
        strategy: One of ``"cap"``, ``"rescale"``, or ``"confidence"``.
        eta: Cap or rescale value in ``[0, 1]``.  The standalone confidence
            strategy uses the full schedule bound and does not rescale it.
        confidence: Positive sampled-token probabilities stored at the most
            recent mask-to-token event.  Required by ``"confidence"``;
            values at masked positions are ignored and treated as ``+inf``.
        validate_tensor_values: Check tensor values for finite/range/schedule
            invariants. Evaluation code may disable these synchronizing checks
            after validating its invariant scalar configuration.

    Returns:
        Per-position ``sigma`` and the two clean-token coefficients from the
        posterior in Eq. 6 of the ReMDM paper.

    Notes:
        The paper bounds sigma by ``min(1, (1-alpha_s)/alpha_t)``.  At
        ``alpha_t == 0`` its continuous safe extension is one.  At the terminal
        boundary ``alpha_s == 1`` it is set to zero so a final transition can
        never leave a mask behind.  The otherwise unreachable degenerate case
        ``alpha_t == alpha_s == 1`` likewise uses a clean coefficient of one.
    """

    _validate_ids(current_ids, mask_token_id)
    if strategy not in _STRATEGIES:
        raise ValueError(
            "strategy must be one of {}".format(", ".join(sorted(_STRATEGIES)))
        )
    eta = _validate_eta(eta)

    dtype = _coefficient_dtype(alpha_t, alpha_s, confidence)
    alpha_t_tensor = _broadcast_probability(
        alpha_t, "alpha_t", current_ids, dtype, validate_tensor_values
    )
    alpha_s_tensor = _broadcast_probability(
        alpha_s, "alpha_s", current_ids, dtype, validate_tensor_values
    )
    if validate_tensor_values and bool(
        (alpha_s_tensor < alpha_t_tensor).any().item()
    ):
        raise ValueError("alpha_s must be greater than or equal to alpha_t")

    positive_alpha_t = alpha_t_tensor > 0
    safe_alpha_t = torch.where(
        positive_alpha_t, alpha_t_tensor, torch.ones_like(alpha_t_tensor)
    )
    ratio = (1.0 - alpha_s_tensor) / safe_alpha_t
    sigma_max = torch.where(
        positive_alpha_t,
        torch.clamp(ratio, min=0.0, max=1.0),
        torch.ones_like(ratio),
    )
    # alpha_t=0, alpha_s=1 is algebraically underdetermined but the terminal
    # distribution is clean.  This boundary choice enforces that invariant.
    sigma_max = torch.where(
        alpha_s_tensor == 1, torch.zeros_like(sigma_max), sigma_max
    )

    if strategy == "cap":
        sigma = torch.minimum(sigma_max, torch.full_like(sigma_max, eta))
    elif strategy == "rescale":
        sigma = sigma_max * eta
    else:
        if confidence is None:
            raise ValueError("confidence is required for strategy='confidence'")
        canonical_confidence = _canonical_confidence(
            confidence,
            current_ids,
            mask_token_id,
            dtype,
            validate_tensor_values,
        )
        active = current_ids.ne(mask_token_id)
        unnormalized = torch.where(
            active, torch.exp(-canonical_confidence), torch.zeros_like(sigma_max)
        )
        normalizer = unnormalized.sum(dim=-1, keepdim=True)
        confidence_weight = torch.where(
            normalizer > 0,
            unnormalized / normalizer.clamp_min(torch.finfo(dtype).tiny),
            torch.zeros_like(unnormalized),
        )
        sigma = sigma_max * confidence_weight

    clean_if_unmasked = 1.0 - sigma
    denominator = 1.0 - alpha_t_tensor
    numerator = alpha_s_tensor - (1.0 - sigma) * alpha_t_tensor
    clean_if_masked = torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(torch.finfo(dtype).tiny),
        torch.ones_like(numerator),
    )

    # Rounding at valid schedule boundaries can produce tiny excursions.  The
    # clamp is numerical only; validation and sigma_max enforce the equations.
    clean_if_unmasked = clean_if_unmasked.clamp_(0.0, 1.0)
    clean_if_masked = clean_if_masked.clamp_(0.0, 1.0)
    return ReMDMCoefficients(sigma, clean_if_unmasked, clean_if_masked)


def remdm_step(
    current_ids: torch.Tensor,
    clean_candidate_ids: torch.Tensor,
    clean_candidate_probs: torch.Tensor,
    *,
    mask_token_id: int,
    alpha_t: ScalarOrTensor,
    alpha_s: ScalarOrTensor,
    strategy: str,
    eta: float = 1.0,
    confidence: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    validate_tensor_values: bool = True,
    synchronize_statistics: bool = True,
) -> ReMDMStepOutput:
    """Sample one exact ReMDM transition on an action-only token tensor.

    ``clean_candidate_ids`` and ``clean_candidate_probs`` should come from one
    categorical sample of the model's clean distribution after assigning zero
    probability to the mask token.  Only candidates at currently masked
    positions are consumed.  At unmasked positions, the current IDs are used as
    the effective clean candidates to guarantee carry-over semantics.

    Confidence is a persistent state tensor.  When supplied, a mask-to-token
    transition stores that candidate's probability, a token-to-mask transition
    resets it to ``+inf``, and all other positions retain their prior value.
    This state is mandatory for ``strategy="confidence"`` and may optionally be
    tracked while using the other schedules.

    Args are otherwise identical to :func:`remdm_coefficients`.  ``generator``
    is forwarded to :func:`torch.rand`, enabling deterministic CPU or CUDA
    sampling without mutating a caller-managed generator other than advancing
    its state. Setting validate_tensor_values to False skips validation
    reductions that synchronize CUDA in a trusted evaluation hot path.
    Setting synchronize_statistics to False returns scalar count tensors so
    the caller can accumulate them on-device and synchronize once per rollout.
    """

    _validate_ids(current_ids, mask_token_id)
    if not isinstance(clean_candidate_ids, torch.Tensor):
        raise TypeError("clean_candidate_ids must be a torch.Tensor")
    if clean_candidate_ids.shape != current_ids.shape:
        raise ValueError(
            "clean_candidate_ids must have the same shape as current_ids"
        )
    if clean_candidate_ids.device != current_ids.device:
        raise ValueError(
            "clean_candidate_ids must be on the same device as current_ids"
        )
    if clean_candidate_ids.dtype != current_ids.dtype:
        raise TypeError(
            "clean_candidate_ids must have the same integer dtype as current_ids"
        )
    if not isinstance(clean_candidate_probs, torch.Tensor):
        raise TypeError("clean_candidate_probs must be a torch.Tensor")
    if clean_candidate_probs.shape != current_ids.shape:
        raise ValueError(
            "clean_candidate_probs must have the same shape as current_ids"
        )
    if clean_candidate_probs.device != current_ids.device:
        raise ValueError(
            "clean_candidate_probs must be on the same device as current_ids"
        )
    if not clean_candidate_probs.is_floating_point():
        raise TypeError("clean_candidate_probs must have a floating-point dtype")
    if validate_tensor_values:
        if not bool(torch.isfinite(clean_candidate_probs).all().item()):
            raise ValueError(
                "clean_candidate_probs must contain only finite values"
            )
        if bool(
            (
                (clean_candidate_probs < 0) | (clean_candidate_probs > 1)
            ).any().item()
        ):
            raise ValueError("clean_candidate_probs must be in [0, 1]")
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator or None")

    currently_masked = current_ids.eq(mask_token_id)
    if validate_tensor_values and bool(
        clean_candidate_ids.eq(mask_token_id).any().item()
    ):
        raise ValueError(
            "clean_candidate_ids must obey zero-mask semantics"
        )
    effective_clean_ids = torch.where(
        currently_masked, clean_candidate_ids, current_ids
    )

    coefficients = remdm_coefficients(
        current_ids,
        mask_token_id=mask_token_id,
        alpha_t=alpha_t,
        alpha_s=alpha_s,
        strategy=strategy,
        eta=eta,
        confidence=confidence,
        validate_tensor_values=validate_tensor_values,
    )
    clean_probability = torch.where(
        currently_masked,
        coefficients.clean_if_masked,
        coefficients.clean_if_unmasked,
    )
    uniform = torch.rand(
        current_ids.shape,
        dtype=clean_probability.dtype,
        device=current_ids.device,
        generator=generator,
    )
    choose_clean = uniform < clean_probability
    transition_ids = torch.where(
        choose_clean,
        effective_clean_ids,
        torch.full_like(current_ids, mask_token_id),
    )

    remasked = current_ids.ne(mask_token_id) & transition_ids.eq(mask_token_id)
    unmasked = currently_masked & transition_ids.ne(mask_token_id)

    next_confidence: Optional[torch.Tensor]
    if confidence is None:
        next_confidence = None
    else:
        # Preserve the caller's confidence dtype while canonicalizing all
        # currently/next masked positions to the documented +inf sentinel.
        if validate_tensor_values:
            _canonical_confidence(
                confidence,
                current_ids,
                mask_token_id,
                _coefficient_dtype(confidence),
                validate_tensor_values,
            )
        next_confidence = confidence.clone()
        next_confidence.masked_fill_(currently_masked, float("inf"))
        next_confidence[unmasked] = clean_candidate_probs[unmasked].to(
            dtype=next_confidence.dtype
        )
        next_confidence[remasked] = float("inf")

    num_remasked = remasked.sum()
    num_unmasked = unmasked.sum()
    if synchronize_statistics:
        num_remasked = int(num_remasked.item())
        num_unmasked = int(num_unmasked.item())

    return ReMDMStepOutput(
        transition_ids=transition_ids,
        clean_ids=effective_clean_ids,
        confidence=next_confidence,
        num_remasked=num_remasked,
        num_unmasked=num_unmasked,
    )


def loop_remask_positions(
    current_ids: torch.Tensor,
    committed_probs: torch.Tensor,
    *,
    mask_token_id: int,
    eoa_token_id: int,
    k: int,
) -> torch.Tensor:
    """Select up to ``k`` committed positions to remask, lowest confidence first.

    Implements the MaskGIT-style ReMDM loop (paper Appendix D.4, used there
    for LLaDA): instead of the ancestral per-position Bernoulli remask, a
    fixed number of the lowest-confidence committed tokens are remasked each
    step and the caller's reveal schedule re-decodes them later.

    The first ``eoa_token_id`` occurrence and every position at or after it
    are frozen (never selected).  The evaluation loop hides the post-EOA tail
    from the model input while keeping it committed in the sampler state, so
    remasking there would desynchronize the transition state from the state
    the denoiser conditioned on.

    Args:
        current_ids: Integer ``[batch, action_tokens]`` state before the step.
        committed_probs: The model's current probability of the token held at
            each position.  Values at masked positions are ignored.
        mask_token_id: ID of the absorbing mask token.
        eoa_token_id: ID of the end-of-action token delimiting the chunk.
        k: Maximum number of positions to remask per row.

    Returns:
        Boolean tensor shaped like ``current_ids`` marking positions to
        remask.  Rows with fewer than ``k`` eligible positions select all of
        them; rows with none select nothing.
    """

    _validate_ids(current_ids, mask_token_id)
    if isinstance(eoa_token_id, bool) or not isinstance(eoa_token_id, int):
        raise TypeError("eoa_token_id must be an integer")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if k < 0:
        raise ValueError("k must be non-negative")
    if not isinstance(committed_probs, torch.Tensor):
        raise TypeError("committed_probs must be a torch.Tensor")
    if committed_probs.shape != current_ids.shape:
        raise ValueError(
            "committed_probs must have the same shape as current_ids"
        )
    if committed_probs.device != current_ids.device:
        raise ValueError(
            "committed_probs must be on the same device as current_ids"
        )
    if not committed_probs.is_floating_point():
        raise TypeError("committed_probs must have a floating-point dtype")

    remask = torch.zeros_like(current_ids, dtype=torch.bool)
    seq_len = current_ids.shape[1]
    if k == 0 or seq_len == 0:
        return remask

    positions = torch.arange(seq_len, device=current_ids.device)
    position_grid = positions.unsqueeze(0).expand(current_ids.shape[0], -1)
    is_eoa = current_ids.eq(eoa_token_id)
    # First-EOA index per row via a masked min; rows without EOA freeze
    # nothing (sentinel seq_len keeps every position eligible).
    first_eoa = torch.where(
        is_eoa, position_grid, torch.full_like(position_grid, seq_len)
    ).min(dim=1).values
    frozen = position_grid >= first_eoa.unsqueeze(1)

    eligible = current_ids.ne(mask_token_id) & ~frozen
    confidence = torch.where(
        eligible,
        committed_probs.float(),
        torch.full_like(committed_probs, float("inf"), dtype=torch.float32),
    )
    values, indices = confidence.topk(min(k, seq_len), dim=1, largest=False)
    remask.scatter_(1, indices, torch.isfinite(values))
    return remask


def deferred_eoa_positions(
    sampled_ids: torch.Tensor,
    *,
    eoa_token_id: int,
    phase2_step: Optional[int],
    defer_until_step: int,
) -> torch.Tensor:
    """Mark EOA candidates that must remain masked before a phase-2 gate.

    ``defer_until_step == 0`` disables deferral.  Otherwise EOA candidates are
    held masked while ``phase2_step < defer_until_step`` and are eligible for
    normal confidence-ordered commitment starting at ``defer_until_step``.
    The caller gives the returned mask strict priority inside its ordinary
    mask quota.  This keeps deferred EOA candidates hidden without adding
    masks beyond the configured reveal schedule.
    """

    if not isinstance(sampled_ids, torch.Tensor):
        raise TypeError("sampled_ids must be a torch.Tensor")
    if sampled_ids.dtype not in _INTEGER_DTYPES:
        raise TypeError("sampled_ids must have an integer dtype")
    if isinstance(eoa_token_id, bool) or not isinstance(eoa_token_id, int):
        raise TypeError("eoa_token_id must be an integer")
    if isinstance(defer_until_step, bool) or not isinstance(
        defer_until_step, int
    ):
        raise TypeError("defer_until_step must be an integer")
    if defer_until_step < 0:
        raise ValueError("defer_until_step must be non-negative")
    if phase2_step is not None:
        if isinstance(phase2_step, bool) or not isinstance(phase2_step, int):
            raise TypeError("phase2_step must be an integer or None")
        if phase2_step < 0:
            raise ValueError("phase2_step must be non-negative")

    if (
        defer_until_step == 0
        or phase2_step is None
        or phase2_step >= defer_until_step
    ):
        return torch.zeros_like(sampled_ids, dtype=torch.bool)
    return sampled_ids.eq(eoa_token_id)


def quota_preserving_forced_mask(
    confidence: torch.Tensor,
    mask_len: torch.Tensor,
    forced_mask: torch.Tensor,
) -> torch.Tensor:
    """Select an exact mask quota while ranking forced positions first.

    Positions marked by ``forced_mask`` are placed below every ordinary
    position in the confidence ranking.  Forced positions use earliest-token
    order while ordinary positions retain confidence order.  When the forced
    count exceeds a row's quota, the earliest forced positions consume the
    quota and the remaining forced positions cannot be retained without
    schedule debt.

    Args:
        confidence: Floating-point ``[batch, tokens]`` reveal confidence;
            lower values are masked first.
        mask_len: Integer-valued scalar, ``[1, 1]``, ``[batch]``, or
            ``[batch, 1]`` number of positions to mask per row.
        forced_mask: Boolean tensor shaped like ``confidence``.

    Returns:
        Boolean tensor shaped like ``confidence`` with exactly ``mask_len``
        masked positions in every row.
    """

    if not isinstance(confidence, torch.Tensor):
        raise TypeError("confidence must be a torch.Tensor")
    if confidence.ndim != 2:
        raise ValueError("confidence must have shape [batch, tokens]")
    if not confidence.is_floating_point():
        raise TypeError("confidence must have a floating-point dtype")
    if not isinstance(forced_mask, torch.Tensor):
        raise TypeError("forced_mask must be a torch.Tensor")
    if forced_mask.dtype != torch.bool:
        raise TypeError("forced_mask must have boolean dtype")
    if forced_mask.shape != confidence.shape:
        raise ValueError("forced_mask must have the same shape as confidence")
    if forced_mask.device != confidence.device:
        raise ValueError("forced_mask must be on the same device as confidence")
    if not isinstance(mask_len, torch.Tensor):
        raise TypeError("mask_len must be a torch.Tensor")
    if mask_len.device != confidence.device:
        raise ValueError("mask_len must be on the same device as confidence")
    # The production caller constructs and clamps mask_len on-device.  Keep
    # the stronger value checks for CPU/direct use, but avoid synchronizing a
    # CUDA stream merely to turn validation tensors into Python booleans.
    validate_mask_values = mask_len.device.type == "cpu"
    if mask_len.is_floating_point() and validate_mask_values:
        if not bool(torch.isfinite(mask_len).all().item()):
            raise ValueError("mask_len must be finite")
        if not bool(mask_len.eq(mask_len.floor()).all().item()):
            raise ValueError("mask_len must contain integer values")

    batch_size, token_count = confidence.shape
    lengths = mask_len.reshape(-1)
    if lengths.numel() == 1:
        lengths = lengths.expand(batch_size)
    elif lengths.numel() != batch_size:
        raise ValueError("mask_len must be scalar or provide one value per row")
    lengths = lengths.to(dtype=torch.long)
    if validate_mask_values and bool(
        ((lengths < 0) | (lengths > token_count)).any().item()
    ):
        raise ValueError("mask_len values must be in [0, token_count]")

    if token_count == 0:
        return torch.zeros_like(forced_mask)

    # Convert confidence into unique within-row ranks, then prepend a binary
    # group priority.  Forced ranks [0, L) use token order so an infeasible
    # quota protects the earliest possible boundary; ordinary ranks [L, 2L)
    # preserve confidence order.  This avoids finite sentinels and tie bugs.
    confidence_order = torch.argsort(confidence, dim=-1)
    confidence_rank = torch.empty_like(confidence_order)
    ordinal = torch.arange(token_count, device=confidence.device).expand(
        batch_size, -1
    )
    confidence_rank.scatter_(1, confidence_order, ordinal)
    priority_rank = torch.where(
        forced_mask,
        ordinal,
        confidence_rank + token_count,
    )
    priority_order = torch.argsort(priority_rank, dim=-1)

    selected_in_order = ordinal < lengths.unsqueeze(1)
    masking = torch.zeros_like(forced_mask)
    masking.scatter_(1, priority_order, selected_in_order)
    return masking


def drop_remask_positions(
    current_ids: torch.Tensor,
    current_logprob: torch.Tensor,
    commit_ref: torch.Tensor,
    *,
    mask_token_id: int,
    eoa_token_id: int,
    k: int,
    delta: float,
) -> torch.Tensor:
    """Select up to ``k`` committed positions whose confidence dropped > ``delta``.

    Regret-based variant of :func:`loop_remask_positions`: positions are
    ranked by the drop between their commit-time log-probability
    (``commit_ref``; ``-inf`` marks positions without a ledger entry, e.g.
    tokens committed this very step) and the model's current
    log-probability, instead of by absolute confidence.  Only drops strictly
    greater than ``delta`` are selected, so steps without regret remask
    nothing and freshly committed low-confidence tokens are protected.  The
    first EOA occurrence and every position at or after it stay frozen,
    mirroring the loop criterion.
    """

    _validate_ids(current_ids, mask_token_id)
    if isinstance(eoa_token_id, bool) or not isinstance(eoa_token_id, int):
        raise TypeError("eoa_token_id must be an integer")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if k < 0:
        raise ValueError("k must be non-negative")
    if not isinstance(delta, (int, float)) or isinstance(delta, bool):
        raise TypeError("delta must be a number")
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and non-negative")
    for name, t in (("current_logprob", current_logprob), ("commit_ref", commit_ref)):
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            raise TypeError(f"{name} must be a floating-point torch.Tensor")
        if t.shape != current_ids.shape:
            raise ValueError(f"{name} must have the same shape as current_ids")
        if t.device != current_ids.device:
            raise ValueError(f"{name} must be on the same device as current_ids")

    remask = torch.zeros_like(current_ids, dtype=torch.bool)
    seq_len = current_ids.shape[1]
    if k == 0 or seq_len == 0:
        return remask

    positions = torch.arange(seq_len, device=current_ids.device)
    position_grid = positions.unsqueeze(0).expand(current_ids.shape[0], -1)
    is_eoa = current_ids.eq(eoa_token_id)
    first_eoa = torch.where(
        is_eoa, position_grid, torch.full_like(position_grid, seq_len)
    ).min(dim=1).values
    frozen = position_grid >= first_eoa.unsqueeze(1)

    eligible = current_ids.ne(mask_token_id) & ~frozen
    drop = torch.where(
        eligible,
        commit_ref.float() - current_logprob.float(),
        torch.full_like(current_logprob, float("-inf"), dtype=torch.float32),
    )
    values, indices = drop.topk(min(k, seq_len), dim=1, largest=True)
    remask.scatter_(1, indices, values > delta)
    return remask


def _committed_unfrozen(
    current_ids: torch.Tensor, mask_token_id: int, eoa_token_id: int
) -> torch.Tensor:
    """Committed positions strictly before the row's first EOA (EOA itself frozen)."""
    seq_len = current_ids.shape[1]
    positions = torch.arange(seq_len, device=current_ids.device)
    position_grid = positions.unsqueeze(0).expand(current_ids.shape[0], -1)
    is_eoa = current_ids.eq(eoa_token_id)
    first_eoa = torch.where(
        is_eoa, position_grid, torch.full_like(position_grid, seq_len)
    ).min(dim=1).values
    frozen = position_grid >= first_eoa.unsqueeze(1)
    return current_ids.ne(mask_token_id) & ~frozen


def _check_age_inputs(
    current_ids: torch.Tensor,
    commit_age: Optional[torch.Tensor],
    min_age: int,
) -> None:
    if isinstance(min_age, bool) or not isinstance(min_age, int):
        raise TypeError("min_age must be an integer")
    if min_age < 0:
        raise ValueError("min_age must be non-negative")
    if commit_age is not None:
        if not isinstance(commit_age, torch.Tensor) or commit_age.dtype not in _INTEGER_DTYPES:
            raise TypeError("commit_age must be an integer torch.Tensor")
        if commit_age.shape != current_ids.shape:
            raise ValueError("commit_age must have the same shape as current_ids")
        if commit_age.device != current_ids.device:
            raise ValueError("commit_age must be on the same device as current_ids")


def challenger_remask_positions(
    current_ids: torch.Tensor,
    held_logprob: torch.Tensor,
    best_logprob: torch.Tensor,
    *,
    mask_token_id: int,
    eoa_token_id: int,
    k: int,
    margin: float,
    commit_age: Optional[torch.Tensor] = None,
    min_age: int = 0,
) -> torch.Tensor:
    """Select up to ``k`` committed positions the model would now decide differently.

    A position is a candidate when the current best alternative beats the
    held token by more than ``margin`` nats: ``best_logprob - held_logprob >
    margin`` (the held token being the argmax gives 0 and is never selected).
    Unlike :func:`drop_remask_positions`, which measures a token against its
    own commit-time probability, this measures it against the field, so a
    token that was committed at moderate confidence and has since been
    overtaken is caught even if its own probability barely moved.  Because
    commits are multinomial samples, non-argmax tokens can be challenged the
    step after they land; ``min_age`` (steps since the position's last
    commit, from ``commit_age``) restricts selection to tokens that have had
    time to gather context.  The first EOA and its suffix stay frozen.
    """

    _validate_ids(current_ids, mask_token_id)
    if isinstance(eoa_token_id, bool) or not isinstance(eoa_token_id, int):
        raise TypeError("eoa_token_id must be an integer")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if k < 0:
        raise ValueError("k must be non-negative")
    if not isinstance(margin, (int, float)) or isinstance(margin, bool):
        raise TypeError("margin must be a number")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and non-negative")
    for name, t in (("held_logprob", held_logprob), ("best_logprob", best_logprob)):
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            raise TypeError(f"{name} must be a floating-point torch.Tensor")
        if t.shape != current_ids.shape:
            raise ValueError(f"{name} must have the same shape as current_ids")
        if t.device != current_ids.device:
            raise ValueError(f"{name} must be on the same device as current_ids")
    _check_age_inputs(current_ids, commit_age, min_age)

    remask = torch.zeros_like(current_ids, dtype=torch.bool)
    seq_len = current_ids.shape[1]
    if k == 0 or seq_len == 0:
        return remask

    eligible = _committed_unfrozen(current_ids, mask_token_id, eoa_token_id)
    if commit_age is not None and min_age > 0:
        eligible = eligible & (commit_age >= min_age)
    gap = torch.where(
        eligible,
        best_logprob.float() - held_logprob.float(),
        torch.full_like(held_logprob, float("-inf"), dtype=torch.float32),
    )
    values, indices = gap.topk(min(k, seq_len), dim=1, largest=True)
    remask.scatter_(1, indices, values > margin)
    return remask


def aged_lowconf_remask_positions(
    current_ids: torch.Tensor,
    committed_probs: torch.Tensor,
    commit_age: torch.Tensor,
    *,
    mask_token_id: int,
    eoa_token_id: int,
    k: int,
    min_age: int,
    exclude: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Lowest-confidence remask restricted to tokens committed >= ``min_age`` steps ago.

    Same ranking as :func:`loop_remask_positions` but with the age gate that
    gives freshly (re-)committed tokens a few steps of context before they can
    be remasked again, which is what keeps the criterion from re-remasking the
    same flat positions every step.  ``exclude`` removes positions already
    chosen by another criterion so the budgets do not overlap.  The first EOA
    and its suffix stay frozen.
    """

    _validate_ids(current_ids, mask_token_id)
    if isinstance(eoa_token_id, bool) or not isinstance(eoa_token_id, int):
        raise TypeError("eoa_token_id must be an integer")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if k < 0:
        raise ValueError("k must be non-negative")
    if not isinstance(committed_probs, torch.Tensor) or not committed_probs.is_floating_point():
        raise TypeError("committed_probs must be a floating-point torch.Tensor")
    if committed_probs.shape != current_ids.shape:
        raise ValueError("committed_probs must have the same shape as current_ids")
    if committed_probs.device != current_ids.device:
        raise ValueError("committed_probs must be on the same device as current_ids")
    if commit_age is None:
        raise TypeError("commit_age is required")
    _check_age_inputs(current_ids, commit_age, min_age)
    if exclude is not None:
        if not isinstance(exclude, torch.Tensor) or exclude.dtype != torch.bool:
            raise TypeError("exclude must be a boolean torch.Tensor")
        if exclude.shape != current_ids.shape:
            raise ValueError("exclude must have the same shape as current_ids")

    remask = torch.zeros_like(current_ids, dtype=torch.bool)
    seq_len = current_ids.shape[1]
    if k == 0 or seq_len == 0:
        return remask

    eligible = _committed_unfrozen(current_ids, mask_token_id, eoa_token_id)
    eligible = eligible & (commit_age >= min_age)
    if exclude is not None:
        eligible = eligible & ~exclude
    confidence = torch.where(
        eligible,
        committed_probs.float(),
        torch.full_like(committed_probs, float("inf"), dtype=torch.float32),
    )
    values, indices = confidence.topk(min(k, seq_len), dim=1, largest=False)
    remask.scatter_(1, indices, torch.isfinite(values))
    return remask


def band_confidence_bias(
    seq_len: int,
    boundaries: Sequence[int],
    bonus: float,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Per-position additive log-confidence bias for a coarse-to-fine reveal order.

    Positions are split into bands at ``boundaries`` (e.g. ``(14, 35)`` gives
    bands ``[0,14)``, ``[14,35)``, ``[35,seq_len)``); band ``j`` receives
    ``bonus * (n_bands - 1 - j)``, so the reveal ranking prefers lower bands
    and keeps confidence order inside a band.  With ``bonus`` above the
    log-probability spread the order is effectively band-sequential; smaller
    values give a soft preference.  Returned as ``[1, seq_len]`` float32.
    """

    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError("seq_len must be a positive integer")
    if not isinstance(bonus, (int, float)) or isinstance(bonus, bool):
        raise TypeError("bonus must be a number")
    if not math.isfinite(bonus) or bonus < 0:
        raise ValueError("bonus must be finite and non-negative")
    bounds = [int(b) for b in boundaries]
    if any(isinstance(b, bool) for b in boundaries):
        raise TypeError("boundaries must be integers")
    if bounds != sorted(bounds) or len(set(bounds)) != len(bounds):
        raise ValueError("boundaries must be strictly increasing")
    if any(not 0 < b < seq_len for b in bounds):
        raise ValueError("boundaries must lie strictly inside (0, seq_len)")
    n_bands = len(bounds) + 1
    band = torch.zeros(seq_len, dtype=torch.long, device=device)
    for b in bounds:
        band[b:] += 1
    bias = (n_bands - 1 - band).to(torch.float32) * float(bonus)
    return bias.unsqueeze(0)


__all__ = [
    "ReMDMCoefficients",
    "ReMDMStepOutput",
    "aged_lowconf_remask_positions",
    "band_confidence_bias",
    "challenger_remask_positions",
    "deferred_eoa_positions",
    "drop_remask_positions",
    "loop_remask_positions",
    "quota_preserving_forced_mask",
    "remdm_coefficients",
    "remdm_step",
]
