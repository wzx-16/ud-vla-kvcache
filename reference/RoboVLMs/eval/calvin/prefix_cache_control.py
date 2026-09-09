"""Scoped full-prefix caching with the bridge baseline's FP32 sampler arithmetic.

The observed images attend bidirectionally within their block. Their final EOI
must be included when prefilling earlier observed rows. The existing full-prefix
denoiser uses the saved final-prefix logit for its first generated token; this
control additionally preserves FP32 restriction, temperature and sampling.
No sampler, schedule, random draw or model weight is changed by this module.
"""

from functools import wraps


CACHE_MODE = "full_prefix"
SAMPLING_PRECISION = "float32"
_INSTALL_MARKER = "_full_prefix_cache_control"


def validate_evaluator_args(args):
    """Reject configurations that would bypass or confound the isolated arm."""
    if not getattr(args, "dis_i2a_2phase_decoupled", False):
        raise ValueError("full-prefix control requires --dis_i2a_2phase_decoupled")
    conflicts = [name for name in ("evla_i2ia", "evla_i2aia", "dis_i2a", "dis_i2a_2stage")
                 if getattr(args, name, False)]
    if conflicts:
        raise ValueError("full-prefix control cannot use other policy modes: " + ", ".join(conflicts))
    if getattr(args, "smc_particles", 1) != 1 or getattr(args, "smc_shared_image", False):
        raise ValueError("full-prefix control requires one particle and no shared-image SMC")
    if any(getattr(args, name, False) for name in
           ("use_dllm_cache", "use_dllm_cache_phase1", "use_dllm_cache_phase2")):
        raise ValueError("full-prefix control does not support dLLM feature caching")
    if getattr(args, "disable_kv_cache", False):
        raise ValueError("full-prefix control requires prefix KV caching")
    return args


def install_full_prefix_cache(wrapper):
    """Redirect the bridge prefill and return a guarded restoration callback.

    ``restore.stats`` exposes observation-only counters for experiment metadata.
    Missing full-prefix output is an error, because silently falling back would
    mislabel this ablation. Existing global helpers are restored by identity;
    another hook cannot be overwritten accidentally during installation/cleanup.
    """
    if hasattr(wrapper, _INSTALL_MARKER):
        raise RuntimeError("full-prefix cache control is already installed")
    original_prepare = wrapper.prepare_denoise_kv_cache
    full_prepare = wrapper.prepare_denoise_kv_cache_full
    original_forward = wrapper.forward
    if not all(callable(fn) for fn in (original_prepare, full_prepare, original_forward)):
        raise TypeError("wrapper cache and forward helpers must be callable")
    stats = {"cache_mode": CACHE_MODE, "sampling_precision": SAMPLING_PRECISION,
             "prefill_calls": 0, "successful_prefills": 0, "forward_calls": 0}
    marker = object()

    @wraps(original_prepare)
    def prepare_complete_prefix(*args, **kwargs):
        stats["prefill_calls"] += 1
        cache = full_prepare(*args, **kwargs)
        required = {"past_key_values", "cached_prefix_input_ids", "prefix_next_logits"}
        if not isinstance(cache, dict) or not required.issubset(cache) or any(cache[k] is None for k in required):
            raise RuntimeError("full-prefix prefill failed; refusing an uncached fallback")
        if "bridge_input_ids" in cache:
            raise RuntimeError("full-prefix prefill unexpectedly returned a bridge layout")
        stats["successful_prefills"] += 1
        return cache

    @wraps(original_forward)
    def forward_float32(*args, **kwargs):
        logits = original_forward(*args, **kwargs)
        stats["forward_calls"] += 1
        return logits.float()

    wrapper.prepare_denoise_kv_cache = prepare_complete_prefix
    wrapper.forward = forward_float32
    setattr(wrapper, _INSTALL_MARKER, marker)
    restored = False

    def restore():
        nonlocal restored
        if restored:
            raise RuntimeError("full-prefix cache control has already been restored")
        if (getattr(wrapper, _INSTALL_MARKER, None) is not marker or
                wrapper.prepare_denoise_kv_cache is not prepare_complete_prefix or
                wrapper.prepare_denoise_kv_cache_full is not full_prepare or
                wrapper.forward is not forward_float32):
            raise RuntimeError("cache/forward helpers changed before restoration; refusing to overwrite another hook")
        wrapper.prepare_denoise_kv_cache = original_prepare
        wrapper.forward = original_forward
        delattr(wrapper, _INSTALL_MARKER)
        restored = True

    restore.stats = stats
    return restore
