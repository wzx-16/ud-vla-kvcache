"""Opt-in final-call repair of malformed FAST bytes for the CALVIN joint sampler.

One group-masked forward proposes fixed-position FAST replacements, ranked by
the sum of conditional log probabilities from that SAME masked context. This
is a proposal score, not a joint likelihood or task verifier. A bounded beam
is checked against the complete tokenizer decoder. EOA, image tokens, valid
original streams and unsupported large error spans are never edited.
"""

from dataclasses import asdict, dataclass
import inspect
import json
import math
from pathlib import Path
import time

import torch

from fast_repair import FastUnicodeInspector


@dataclass(frozen=True)
class FastRepairConfig:
    mode: str = "observe"
    context_tokens: int = 1
    max_positions: int = 4
    top_k: int = 16
    beam_width: int = 256
    require_exact_length: bool = False

    def __post_init__(self):
        if self.mode not in ("observe", "apply"):
            raise ValueError("mode must be observe or apply")
        for name, lower, upper in (("context_tokens", 0, 2), ("max_positions", 1, 8),
                                   ("top_k", 1, 64), ("beam_width", 1, 4096)):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
        if type(self.require_exact_length) is not bool:
            raise ValueError("require_exact_length must be bool")


def ranked_valid_replacement(inspector, original_ids, positions, choices, *,
                             beam_width=256, expected_coefficients=None):
    """CPU bounded beam over (FAST ID, logprob) choices at fixed positions.

    A valid original is an unconditional no-op. Every complete beam candidate
    is validated; a high-scoring invalid candidate cannot displace a valid one
    after the beam has been built. Beam pruning can still miss valid solutions.
    """
    original_ids = tuple(original_ids)
    report = inspector.inspect(original_ids)
    if report.utf8_valid:
        return {"candidate_ids": None, "reason": "original_utf8_valid", "checked": 0}
    positions = tuple(positions)
    if len(positions) != len(choices) or len(set(positions)) != len(positions):
        raise ValueError("one choice row is required per distinct edit position")
    if any(type(p) is not int or not 0 <= p < len(original_ids) for p in positions):
        raise ValueError("edit position outside the original FAST stream")
    if type(beam_width) is not int or beam_width < 1:
        raise ValueError("beam_width must be positive")
    if not set(report.invalid_token_positions).issubset(positions):
        return {"candidate_ids": None, "reason": "incomplete_error_coverage", "checked": 0}
    beam = [(0.0, ())]
    for row in choices:
        if len({token for token, _ in row}) != len(row):
            raise ValueError("duplicate candidate IDs in a choice row")
        if any(type(token) is not int or not math.isfinite(score) for token, score in row):
            raise ValueError("choices require integer IDs and finite log probabilities")
        expanded = [(score + lp, tokens + (token,))
                    for score, tokens in beam for token, lp in row]
        beam = sorted(expanded, key=lambda item: (-item[0], item[1]))[:beam_width]
    checked = 0
    for score, tokens in beam:
        candidate = list(original_ids)
        for position, token in zip(positions, tokens):
            candidate[position] = token
        checked += 1
        validation = inspector.validate_candidate(
            original_ids, candidate, expected_coefficients=expected_coefficients)
        if validation.accepted:
            return {"candidate_ids": candidate, "reason": "valid_candidate",
                    "checked": checked, "proposal_logprob_sum": score,
                    "candidate_coefficient_count": validation.candidate.coefficient_count}
    return {"candidate_ids": None, "reason": "no_valid_candidate_in_beam", "checked": checked}


class FinalFastRepair:
    """Single-policy, exact-cache CALVIN hook, installed only by explicit callers."""

    def __init__(self, policy, wrapper, config=FastRepairConfig(), log_path=None):
        self.policy, self.wrapper, self.config = policy, wrapper, config
        self.inspector = FastUnicodeInspector(policy.action_tokenizer)
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if (getattr(policy, "smc_particles", 1) != 1 or
                getattr(policy, "use_dllm_cache", False) or
                getattr(policy, "use_dllm_cache_phase1", False) or
                getattr(policy, "use_dllm_cache_phase2", False) or
                not getattr(policy, "use_kv_cache", True)):
            raise ValueError("FAST repair requires one particle, exact prefix cache and no dLLM cache")
        if policy.predict_action_frames != 10 or policy.action_dim != 7:
            raise ValueError("FAST repair is validated only for CALVIN 10x7 actions")
        self.records = []

    @torch.inference_mode()
    def repair(self, context, result):
        started = time.perf_counter()
        inputs, generated, temperatures, sampled = result
        if generated.shape != (1, 817) or sampled.shape != generated.shape:
            raise ValueError("FAST repair requires the CALVIN 817-token suffix")
        if inputs.shape[0] != 1 or not torch.equal(inputs[:, -817:], generated):
            raise ValueError("final input suffix does not match generated state")
        action_start, mask = 748, 151848
        if generated[0, action_start - 1].item() != self.policy.boa_token_id:
            raise ValueError("unexpected BOA position")
        endpoints = torch.where(sampled[0, action_start:] == self.policy.eoa_token_id)[0]
        endpoint = int(endpoints[0]) if len(endpoints) else 69
        actions = sampled[0, action_start:action_start + endpoint]
        if not torch.equal(actions, generated[0, action_start:action_start + endpoint]):
            raise ValueError("final sampled and committed action tokens disagree")
        last_id = self.policy.tokenizer.pad_token_id - 1
        original_ids = (last_id - actions).tolist()
        original = self.inspector.inspect(original_ids)
        record = dict(getattr(self.policy, "_episode_info", None) or {})
        record.update(chunk=int(self.policy.rollout_step_counter), config=asdict(self.config),
                      original_fast_ids=original_ids, original_utf8_valid=original.utf8_valid,
                      original_coefficient_count=original.coefficient_count,
                      invalid_positions=list(original.invalid_token_positions),
                      eoa_position=endpoint if len(endpoints) else None,
                      forward_count=0, forward_seconds=0.0, applied=False)
        output = result
        if original.utf8_valid:
            record["reason"] = "original_utf8_valid"
        else:
            positions = original.repair_positions(context_tokens=self.config.context_tokens,
                                                 include_following=True)
            record["positions"] = list(positions)
            if len(positions) > self.config.max_positions:
                record["reason"] = "edit_budget_exceeded"
            else:
                if (generated[0, :747] == mask).any():
                    raise ValueError("repair requires completed image tokens")
                probe = inputs.clone()
                suffix_start = inputs.shape[1] - 817
                # Keep the same EOA and hide all filler after it in the probe.
                if len(endpoints):
                    probe[:, suffix_start + action_start + endpoint + 1:] = mask
                position_tensor = torch.tensor(positions, device=inputs.device)
                probe[0, suffix_start + action_start + position_tensor] = mask
                cache = context["past_key_values"]
                if not isinstance(cache, tuple):
                    raise ValueError("repair requires the immutable legacy prefix-cache layout")
                attention = context["kv_attention_mask"]
                if attention is None:
                    attention = self.wrapper._cached_suffix_attention_mask(
                        context["model"], context["cached_prefix_input_ids"], probe)
                if inputs.is_cuda:
                    torch.cuda.synchronize(inputs.device)
                forward_start = time.perf_counter()
                logits = self.wrapper.forward(context["model"], probe, attention_mask=attention,
                                              past_key_values=cache, use_cache=True)
                # Shifted training targets: preceding query predicts each action slot.
                rows = logits.shape[1] - 70 + position_tensor
                vocabulary = torch.tensor(context["allowed_action_token_ids"], device=inputs.device)
                small = logits[0, rows, :].index_select(-1, vocabulary).float()
                del logits
                lp = small.log_softmax(-1)
                # Score with EOA in the normalization, but forbid inserting/moving it.
                clean = vocabulary != self.policy.eoa_token_id
                fast_vocabulary = last_id - vocabulary[clean]
                if (fast_vocabulary < 0).any() or (fast_vocabulary >= self.policy.action_tokenizer.vocab_size).any():
                    raise ValueError("repair candidate vocabulary contains a non-FAST token")
                clean_lp = lp[:, clean]
                # Stable sorting makes ties deterministic in vocabulary order.
                indices = torch.argsort(clean_lp, dim=-1, descending=True, stable=True)
                indices = indices[:, :min(self.config.top_k, clean_lp.shape[-1])]
                top_scores = clean_lp.gather(-1, indices).tolist()
                top_ids = fast_vocabulary[indices].tolist()
                if inputs.is_cuda:
                    torch.cuda.synchronize(inputs.device)
                record.update(forward_count=1, forward_seconds=time.perf_counter() - forward_start,
                              query_tokens=int(probe.shape[1]))
                expected = 70 if self.config.require_exact_length else None
                proposal = ranked_valid_replacement(
                    self.inspector, original_ids, positions,
                    [list(zip(ids, scores)) for ids, scores in zip(top_ids, top_scores)],
                    beam_width=self.config.beam_width, expected_coefficients=expected)
                record.update(proposal)
                if proposal["candidate_ids"] is not None:
                    replacements = last_id - torch.tensor(proposal["candidate_ids"], device=inputs.device)
                    revised_inputs, revised_generated, revised_sampled = inputs.clone(), generated.clone(), sampled.clone()
                    for tensor, start in ((revised_inputs, suffix_start), (revised_generated, 0), (revised_sampled, 0)):
                        tensor[0, start + action_start:start + action_start + endpoint] = replacements
                    record["changed_positions"] = [p for p in positions
                                                   if original_ids[p] != proposal["candidate_ids"][p]]
                    if self.config.mode == "apply":
                        output = revised_inputs, revised_generated, temperatures, revised_sampled
                        record["applied"] = True
        record["repair_seconds"] = time.perf_counter() - started
        # Keep only the last record in memory; rollout logs can contain many chunks.
        self.records[:] = [record]
        if self.log_path:
            with self.log_path.open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        return output, record

    def install(self):
        """Return a restoration callback; only one policy hook per process."""
        original = self.wrapper.denoise_2phase_decoupled
        if getattr(original, "_fast_repair_hook", False):
            raise RuntimeError("FAST repair hook is already installed")
        signature = inspect.signature(original)

        def hooked(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            context = bound.arguments
            result = original(*args, **kwargs)
            step = context["step_info"]
            if int(step["step"]) + 1 == int(step["total"]):
                result, _ = self.repair(context, result)
            return result

        hooked._fast_repair_hook = True
        self.wrapper.denoise_2phase_decoupled = hooked

        def restore():
            if self.wrapper.denoise_2phase_decoupled is not hooked:
                raise RuntimeError("denoiser hook changed before restoration")
            self.wrapper.denoise_2phase_decoupled = original

        return restore
