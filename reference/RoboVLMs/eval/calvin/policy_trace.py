"""Observation-only per-chunk input, FAST decode and returned-action tracing.

No model call, resampling or extra detokenization is performed. The decode
result is copied immediately, before policy code can mutate shared NumPy/Torch
storage while unnormalizing actions. Original return objects and exceptions
are preserved. Capture/write failures are counted, not raised inside step().
"""

from functools import wraps
import hashlib
import json
import math
from pathlib import Path

import numpy as np


_MARKER = "_policy_trace_installation"


def _plain(value):
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "detach"):
        return _plain(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    raise TypeError(f"unsupported trace metadata type {type(value).__name__}")


def array_record(value, *, include_values=False):
    """Hash logical C-order values plus dtype and shape, with an eager copy."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.array(value, copy=True, order="C")
    if array.dtype.hasobject:
        raise TypeError("object arrays cannot provide deterministic byte hashes")
    descriptor = {"dtype": str(array.dtype), "dtype_str": array.dtype.str, "shape": list(array.shape)}
    header = json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode("utf-8")
    result = dict(descriptor, sha256=hashlib.sha256(header + b"\0" + array.tobytes(order="C")).hexdigest())
    if np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_):
        result["finite"] = bool(np.isfinite(array).all())
    if include_values:
        result["values"] = _plain(array.tolist())
    return result


def observation_records(observation):
    records = []

    def visit(value, path):
        if isinstance(value, np.ndarray) or hasattr(value, "detach"):
            records.append(dict(path=path, **array_record(value)))
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(value[key], path + [str(key)])
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, path + [index])

    visit(observation, [])
    return records


def _write_jsonl(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def install_policy_trace(policy, output_path, *, repair_mode=None):
    """Install a step hook and lazily attach decode tracing at the first step.

    CALVIN installs its optional validity logger after policy construction.
    Lazy attachment wraps that logger too, while allowing guarded cleanup to
    restore the exact prior decode attribute. ``restore.stats`` reports trace
    failures; an evaluator may fail after the rollout if evidence is missing.
    """
    if hasattr(policy, _MARKER):
        raise RuntimeError("policy trace is already installed")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    processor = policy.action_tokenizer
    original_step = policy.step
    step_had_attribute = "step" in vars(policy)
    step_attribute = vars(policy).get("step")
    marker = object()
    stack = []
    decode_state = {}
    stats = {"step_calls": 0, "written_steps": 0, "decode_calls": 0,
             "capture_errors": 0, "write_errors": 0, "last_error": None}

    def capture_error(record, stage, exc):
        error = {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
        record.setdefault("trace_errors", []).append(error)
        stats["capture_errors"] += 1
        stats["last_error"] = error

    def attach_decode():
        if decode_state:
            if processor.decode is not decode_state["hook"]:
                raise RuntimeError("decode hook changed during traced rollout")
            return
        original_decode = processor.decode
        had_attribute = "decode" in vars(processor)
        original_attribute = vars(processor).get("decode")

        @wraps(original_decode)
        def traced_decode(tokens, *args, **kwargs):
            if not stack:
                return original_decode(tokens, *args, **kwargs)
            parent = stack[-1]
            row = {"decode_index": len(parent["decodes"])}
            parent["decodes"].append(row)
            stats["decode_calls"] += 1
            try:
                row["fast_token_ids"] = _plain(tokens)
                row["decode_kwargs"] = _plain(kwargs)
            except Exception as exc:
                capture_error(parent, "decode_inputs", exc)
            try:
                actions = original_decode(tokens, *args, **kwargs)
            except BaseException as exc:
                row.update(status="error", exception={"type": type(exc).__name__, "message": str(exc)})
                raise
            row["status"] = "returned"
            try:
                row["raw_actions"] = array_record(actions, include_values=True)
            except Exception as exc:
                capture_error(parent, "raw_decode_output", exc)
            return actions

        decode_state.update(original=original_decode, had_attribute=had_attribute,
                            original_attribute=original_attribute, hook=traced_decode)
        processor.decode = traced_decode

    @wraps(original_step)
    def traced_step(observation, goal, *args, **kwargs):
        stats["step_calls"] += 1
        record = {"trace_schema": 1, "repair_mode": repair_mode,
                  "trace_step_index": stats["step_calls"] - 1, "decodes": []}
        for name, function in (
                ("episode_before", lambda: _plain(getattr(policy, "_episode_info", None))),
                ("counter_before", lambda: int(policy.rollout_step_counter)),
                ("goal", lambda: _plain(goal)),
                ("observation_arrays", lambda: observation_records(observation))):
            try:
                record[name] = function()
            except Exception as exc:
                capture_error(record, name, exc)
        stack.append(record)
        try:
            try:
                attach_decode()
            except Exception as exc:
                capture_error(record, "attach_decode", exc)
            try:
                result = original_step(observation, goal, *args, **kwargs)
            except BaseException as exc:
                record.update(status="error", exception={"type": type(exc).__name__, "message": str(exc)})
                raise
            record["status"] = "returned"
            try:
                record["returned_actions"] = array_record(result, include_values=True)
                successful = [row for row in record["decodes"] if row.get("status") == "returned"]
                if successful:
                    # The current one-particle CALVIN policy decodes its executed
                    # chunk last; earlier calls can belong to particle diagnostics.
                    final = successful[-1]
                    record["final_decode_index"] = final["decode_index"]
                    record["final_fast_token_ids"] = final.get("fast_token_ids")
                record["counter_after"] = int(policy.rollout_step_counter)
            except Exception as exc:
                capture_error(record, "returned_policy_output", exc)
            return result
        finally:
            stack.pop()
            try:
                _write_jsonl(path, record)
                stats["written_steps"] += 1
            except Exception as exc:
                stats["write_errors"] += 1
                stats["last_error"] = {"stage": "write", "type": type(exc).__name__, "message": str(exc)}

    policy.step = traced_step
    setattr(policy, _MARKER, marker)
    restored = False

    def restore():
        nonlocal restored
        if restored:
            raise RuntimeError("policy trace has already been restored")
        if (getattr(policy, _MARKER, None) is not marker or policy.step is not traced_step or
                (decode_state and processor.decode is not decode_state["hook"])):
            raise RuntimeError("policy/decode hooks changed before trace restoration")
        if stack:
            raise RuntimeError("cannot restore trace during an active policy step")
        if decode_state:
            if decode_state["had_attribute"]:
                processor.decode = decode_state["original_attribute"]
            else:
                delattr(processor, "decode")
        if step_had_attribute:
            policy.step = step_attribute
        else:
            delattr(policy, "step")
        delattr(policy, _MARKER)
        restored = True

    restore.stats = stats
    return restore
