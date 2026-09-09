"""Observation-only diagnostics of complete FAST streams before padding/truncation."""

import json
from pathlib import Path

import numpy as np


def describe_fast_stream(processor, token_ids, time_horizon, action_dim):
    text = processor.bpe_tokenizer.decode(token_ids)
    count = len(text)
    expected = int(time_horizon) * int(action_dim)
    replacement_count = text.count("\ufffd")
    return {
        "compressed_tokens": len(token_ids),
        "coefficient_count": count,
        "expected_coefficients": expected,
        "replacement_characters": replacement_count,
        "exact_length": count == expected,
        "valid_structure": count == expected and replacement_count == 0,
        "padded_coefficients": max(0, expected - count),
        "truncated_coefficients": max(0, count - expected),
    }


def install_action_validity_logger(model, output_path):
    """Wrap only detokenization; the original output is returned unmodified."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processor = model.action_tokenizer
    original_decode = processor.decode

    def decode_and_log(tokens, *, time_horizon=None, action_dim=None):
        # Decode first, preserving every original side effect and error.
        actions = original_decode(tokens, time_horizon=time_horizon, action_dim=action_dim)
        horizon = time_horizon or processor.time_horizon
        dimensions = action_dim or processor.action_dim
        rows = tokens.detach().cpu().tolist() if hasattr(tokens, "detach") else tokens
        with output_path.open("a") as stream:
            for index, row in enumerate(rows):
                record = dict(getattr(model, "_episode_info", None) or {})
                record.update({"chunk": int(model.rollout_step_counter), "row": index})
                try:
                    record.update(describe_fast_stream(processor, row, horizon, dimensions))
                except Exception as exc:
                    record["diagnostic_error"] = f"{type(exc).__name__}: {exc}"
                action = np.asarray(actions[index])
                finite = bool(np.isfinite(action).all())
                record["finite_actions"] = finite
                record["raw_max_abs_action"] = float(np.abs(action).max()) if finite else None
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        return actions

    processor.decode = decode_and_log
