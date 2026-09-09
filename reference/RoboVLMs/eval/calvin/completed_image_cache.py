"""Optional forward adapter for a completed CALVIN image and changing actions.

This is throughput preparation, not a sampler or a token-equivalence claim.
Call ``reset()`` at every new policy chunk. Calls eligible for caching must use
the same model, immutable legacy prefix KV, and explicit logical prefix IDs.
The adapter validates a floating additive 4D mask, then caches only queries that cannot
attend the 70-row [BOA, action] block. BOA is recomputed with every action pass.

The returned raw logit layout/dtype matches a full forward so callers can keep
their original sampling shape and random draws. BF16 kernels with different
query lengths may produce different numerical results; verify GPU rollout
equivalence separately before treating this as an exact sampler optimization.
"""

import torch


class CompletedImageForwardCache:
    """Single-policy forward adapter; performs no global hook installation.

    Example::

        adapter.reset()  # start of each policy.step()
        logits = adapter.forward(
            input_ids, attention_mask=full_suffix_mask,
            past_key_values=prefix_kv, cached_prefix_input_ids=prefix_ids,
            cache_allowed=True,
        )

    Ineligible calls use a full forward and clear any saved state. Prefix KV
    must remain immutable between calls. Prefix identity/shape and prefix IDs
    are checked; mutation of inference-tensor KV storage in place cannot be
    detected reliably and is outside this interface's supported contract.
    """

    ACTION_ROWS = 70
    GENERATED_ROWS = 817
    MASK_ID = 151848
    BOA_ID = 151844

    def __init__(self, model):
        self.model = model
        self._state = None
        self.stats = {"full_forwards": 0, "action_forwards": 0,
                      "full_query_tokens": 0, "action_query_tokens": 0,
                      "captures": 0, "invalidations": 0, "explicit_resets": 0}
        self.last_event = None

    def reset(self):
        self._state = None
        self.stats["explicit_resets"] += 1
        self.last_event = {"event": "reset", "reason": "new_chunk_or_caller_reset"}

    @staticmethod
    def _prefix_signature(past_key_values):
        # The released model consumes legacy tuples by constructing a fresh
        # DynamicCache, so forwarding does not mutate this tuple or its tensors.
        if not isinstance(past_key_values, tuple) or not past_key_values:
            return None
        signature = []
        length = None
        for layer in past_key_values:
            if not isinstance(layer, tuple) or len(layer) != 2:
                return None
            for tensor in layer:
                if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4 or tensor.shape[0] != 1:
                    return None
                if length is None:
                    length = tensor.shape[-2]
                if tensor.shape[-2] != length:
                    return None
                # A version counter detects ordinary tensor writes. Inference
                # tensors deliberately lack one; their immutability is required.
                try:
                    version = tensor._version
                except RuntimeError:
                    version = None
                signature.append((id(tensor), tensor.data_ptr(), tuple(tensor.shape),
                                  tensor.dtype, tensor.device, version))
        return (id(past_key_values), tuple(signature), length)

    def _eligibility(self, inputs, mask, prefix, prefix_ids, position_ids, cache_allowed):
        if not cache_allowed:
            return "caller_disabled", None
        if self.model.training:
            return "model_is_training", None
        if inputs.ndim != 2 or inputs.shape[0] != 1 or inputs.shape[1] not in (817, 818):
            return "unsupported_input_layout", None
        frozen = inputs.shape[1] - self.ACTION_ROWS
        if inputs[0, frozen].item() != self.BOA_ID:
            return "unexpected_boa_boundary", None
        generated_start = inputs.shape[1] - self.GENERATED_ROWS
        if bool((inputs[:, generated_start:frozen] == self.MASK_ID).any()):
            return "image_is_incomplete", None
        signature = self._prefix_signature(prefix)
        if signature is None:
            return "unsupported_prefix_cache", None
        if (not isinstance(prefix_ids, torch.Tensor) or prefix_ids.ndim != 2 or
                tuple(prefix_ids.shape) != (1, signature[-1]) or prefix_ids.device != inputs.device):
            return "invalid_logical_prefix", None
        if (not isinstance(mask, torch.Tensor) or mask.ndim != 4 or
                mask.shape[0] != 1 or mask.shape[-2] != inputs.shape[1] or
                mask.shape[-1] != signature[-1] + inputs.shape[1] or mask.device != inputs.device):
            return "explicit_full_attention_mask_required", None
        cross = mask[..., :frozen, signature[-1] + frozen:]
        if mask.is_floating_point():
            # Only hard -inf establishes independence. Finite negative scores
            # are not accepted as a mathematical attention exclusion proof.
            forbidden = bool(torch.isneginf(cross).all())
        else:
            # Boolean masks have backend-dependent semantics. In particular,
            # Emu3 eager attention adds a supplied 4D mask directly to scores;
            # False would be zero bias, not exclusion. Preserve full forwarding
            # for these masks rather than claiming cached-row independence.
            return "unsupported_attention_mask_dtype", None
        if not forbidden:
            return "frozen_queries_can_attend_actions", None
        if position_ids is not None and (
                not isinstance(position_ids, torch.Tensor) or
                position_ids.shape != inputs.shape or position_ids.device != inputs.device):
            return "unsupported_position_ids", None
        return None, signature

    @staticmethod
    def _same_optional_tensor(previous, current):
        if previous is None or current is None:
            return previous is current
        return (previous.shape == current.shape and previous.dtype == current.dtype and
                previous.device == current.device and torch.equal(previous, current))

    def _change_reason(self, inputs, mask, prefix_ids, positions, signature):
        previous = self._state
        if previous is None:
            return "first_completed_image"
        if previous["prefix_signature"] != signature:
            return "prefix_cache_changed"
        if not self._same_optional_tensor(previous["prefix_ids"], prefix_ids):
            return "prefix_tokens_changed"
        frozen = inputs.shape[1] - self.ACTION_ROWS
        if previous["input_length"] != inputs.shape[1]:
            return "input_layout_changed"
        if not self._same_optional_tensor(previous["frozen_inputs"], inputs[:, :frozen]):
            return "frozen_image_or_bridge_changed"
        if not self._same_optional_tensor(previous["attention_mask"], mask):
            return "attention_mask_changed"
        if not self._same_optional_tensor(previous["position_ids"], positions):
            return "position_ids_changed"
        return None

    def _call_model(self, inputs, mask, prefix, positions):
        return self.model(input_ids=inputs, attention_mask=mask,
                          past_key_values=prefix, position_ids=positions, use_cache=True)

    @torch.inference_mode()
    def forward(self, input_ids, *, attention_mask, past_key_values,
                cached_prefix_input_ids, cache_allowed=False, position_ids=None):
        """Return complete raw logits; cache only explicitly allowed safe calls.

        At image completion call H, the model still receives the previous
        incomplete image. The first eligible full input is normally call H+1;
        that call is captured, and call H+2 can use the 70-query action path.
        The caller must supply the same EOA/suffix masking as a full forward.
        """
        reason, signature = self._eligibility(
            input_ids, attention_mask, past_key_values, cached_prefix_input_ids,
            position_ids, cache_allowed)
        changed = None if reason else self._change_reason(
            input_ids, attention_mask, cached_prefix_input_ids, position_ids, signature)
        if reason or changed:
            if self._state is not None:
                self.stats["invalidations"] += 1
            self._state = None
            output = self._call_model(input_ids, attention_mask, past_key_values, position_ids)
            logits = output["logits"]
            self.stats["full_forwards"] += 1
            self.stats["full_query_tokens"] += input_ids.shape[1]
            self.last_event = {"event": "bypass" if reason else "capture", "reason": reason or changed,
                               "query_tokens": input_ids.shape[1]}
            if reason:
                return logits
            frozen = input_ids.shape[1] - self.ACTION_ROWS
            extended = output.get("past_key_values")
            extended_signature = self._prefix_signature(extended)
            if (extended_signature is None or
                    extended_signature[-1] != signature[-1] + input_ids.shape[1] or
                    len(extended) != len(past_key_values)):
                self.last_event.update(event="bypass", reason="model_returned_unsupported_extended_cache")
                return logits
            if logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
                raise ValueError("model raw logits do not match the original input rows")
            # Clone: the caller may mutate returned logits while restricting
            # vocabularies; views would also retain the full action cache storage.
            trimmed = tuple(tuple(tensor[..., :-self.ACTION_ROWS, :].detach().clone()
                                  for tensor in layer) for layer in extended)
            self._state = {
                # Keep the original tuple alive so Python/storage identities
                # cannot be recycled while the signature remains cached.
                "prefix_reference": past_key_values,
                "prefix_signature": signature, "prefix_ids": cached_prefix_input_ids.detach().clone(),
                "frozen_inputs": input_ids[:, :frozen].detach().clone(),
                "attention_mask": attention_mask.detach().clone(),
                "position_ids": None if position_ids is None else position_ids.detach().clone(),
                "input_length": input_ids.shape[1], "past_key_values": trimmed,
                "frozen_logits": logits[:, :frozen].detach().clone(),
            }
            self.stats["captures"] += 1
            return logits

        state = self._state
        active_positions = None if position_ids is None else position_ids[:, -self.ACTION_ROWS:]
        output = self._call_model(input_ids[:, -self.ACTION_ROWS:],
                                  attention_mask[..., -self.ACTION_ROWS:, :],
                                  state["past_key_values"], active_positions)
        active_logits = output["logits"]
        if (active_logits.ndim != 3 or active_logits.shape[:2] != (1, self.ACTION_ROWS) or
                active_logits.dtype != state["frozen_logits"].dtype or
                active_logits.shape[-1] != state["frozen_logits"].shape[-1]):
            raise ValueError("action-only forward changed the raw logit shape or dtype")
        self.stats["action_forwards"] += 1
        self.stats["action_query_tokens"] += self.ACTION_ROWS
        self.last_event = {"event": "hit", "reason": "unchanged_completed_image_context",
                           "query_tokens": self.ACTION_ROWS}
        return torch.cat([state["frozen_logits"], active_logits], dim=1)
