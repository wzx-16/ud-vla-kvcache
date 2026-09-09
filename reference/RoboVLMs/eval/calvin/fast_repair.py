"""Locate malformed UTF-8 in complete FAST BPE streams before proposing repair.

This module does not sample tokens, run a model, or change a stream. Instantiate
``FastUnicodeInspector(model.action_tokenizer)`` once, inspect FAST-vocabulary
IDs (excluding BOA/EOA and any hidden suffix), and mask positions from
``report.invalid_token_positions``. Validate every proposed complete stream with
``inspector.validate_candidate(original_ids, candidate_ids)`` before accepting it.
Positions are zero-based offsets in those FAST IDs, not global model-token IDs.

Coefficient-count constraints are opt-in: well-formed UTF-8 of any length is
left alone. UTF-8 validity does not establish correct coefficients or actions.
"""

from dataclasses import dataclass
import json
import operator
from typing import Tuple


class UnsupportedFastTokenizer(ValueError):
    """The tokenizer cannot provide trustworthy byte-to-token offsets."""


def _byte_alphabet_inverse():
    # GPT-2/ByteLevel's reversible byte alphabet. Bytes that are not printable
    # Latin-1 characters receive code points 256, 257, ... in byte order.
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapping = {chr(value): value for value in direct}
    excluded = set(range(256)) - set(direct)
    for index, value in enumerate(sorted(excluded)):
        mapping[chr(256 + index)] = value
    return mapping


def _nonnegative_integer(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


@dataclass(frozen=True)
class TokenByteSpan:
    """Half-open offsets of one compressed token in the reconstructed bytes."""

    token_position: int
    token_id: int
    byte_start: int
    byte_end: int


@dataclass(frozen=True)
class InvalidUtf8Span:
    """Bytes consumed as one UTF-8 decoding error, mapped to their BPE tokens.

    For ``invalid continuation byte``, the following non-continuation byte is
    not consumed by the error. ``following_token_position`` identifies its
    token when present; it can be included deliberately as repair context.
    """

    byte_start: int
    byte_end: int
    reason: str
    token_positions: Tuple[int, ...]
    following_token_position: object = None


@dataclass(frozen=True)
class FastStreamReport:
    token_ids: Tuple[int, ...]
    raw_bytes: bytes
    token_byte_spans: Tuple[TokenByteSpan, ...]
    decoded_text: str
    errors: Tuple[InvalidUtf8Span, ...]

    @property
    def utf8_valid(self):
        return not self.errors

    @property
    def coefficient_count(self):
        # Unicode scalar/code-point count after the same whole-stream decode
        # used by the action processor, including any replacement characters.
        return len(self.decoded_text)

    @property
    def replacement_characters(self):
        return self.decoded_text.count("\ufffd")

    @property
    def invalid_token_positions(self):
        return tuple(sorted({position for error in self.errors
                             for position in error.token_positions}))

    def repair_positions(self, *, context_tokens=0, include_following=False):
        """Optional token neighborhood, empty for every UTF-8-valid stream.

        A malformed code point can cross several BPE boundaries. The default
        contains every token contributing an invalid byte; neighbors are an
        explicit proposal choice and are never treated as proven errors.
        """
        radius = _nonnegative_integer(context_tokens, "context_tokens")
        positions = set(self.invalid_token_positions)
        if include_following:
            positions.update(error.following_token_position for error in self.errors
                             if error.following_token_position is not None)
        return tuple(sorted({neighbor for position in positions
                             for neighbor in range(max(0, position - radius),
                                                   min(len(self.token_ids), position + radius + 1))}))


@dataclass(frozen=True)
class RepairValidation:
    accepted: bool
    reasons: Tuple[str, ...]
    original: FastStreamReport
    candidate: FastStreamReport


class FastUnicodeInspector:
    """CPU inspector for an actual ByteLevel BPE FAST tokenizer/processor.

    Only the plain ByteLevel decoder with no added tokens is supported. The
    released CALVIN tokenizer satisfies this condition. Each reconstructed
    stream is checked against the tokenizer's own complete decode so an
    incompatible tokenizer or cleanup setting cannot silently corrupt offsets.
    """

    def __init__(self, processor_or_tokenizer):
        self.tokenizer = getattr(processor_or_tokenizer, "bpe_tokenizer",
                                 processor_or_tokenizer)
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise UnsupportedFastTokenizer("A fast tokenizer with backend_tokenizer is required")
        config = json.loads(backend.to_str())
        if (config.get("decoder") or {}).get("type") != "ByteLevel":
            raise UnsupportedFastTokenizer("Only the plain ByteLevel decoder is supported")
        if config.get("added_tokens"):
            raise UnsupportedFastTokenizer("Added-token decoding is not supported")
        model = config.get("model") or {}
        if model.get("type") != "BPE" or not isinstance(model.get("vocab"), dict):
            raise UnsupportedFastTokenizer("A BPE vocabulary is required")
        alphabet = _byte_alphabet_inverse()
        self._token_bytes = {}
        for token, token_id in model["vocab"].items():
            # Native ByteLevel falls back for the ENTIRE token when any
            # character is absent from the byte alphabet. CALVIN's initial
            # alphabet has 68 such raw-control-character vocabulary entries.
            if all(character in alphabet for character in token):
                value = bytes(alphabet[character] for character in token)
            else:
                value = token.encode("utf-8")
            self._token_bytes[token_id] = value

    def inspect(self, token_ids):
        """Decode the complete stream and map strict UTF-8 errors to tokens.

        Unknown IDs are rejected, including model-vocabulary IDs accidentally
        passed before converting to FAST IDs. Tensor inputs are copied to CPU;
        caller-owned lists/tensors and tokenizer dimensions are not changed.
        """
        if hasattr(token_ids, "detach"):
            token_ids = token_ids.detach().cpu().tolist()
        ids = tuple(_nonnegative_integer(value, "token ID") for value in token_ids)
        spans, pieces, offset = [], [], 0
        for position, token_id in enumerate(ids):
            if token_id not in self._token_bytes:
                raise ValueError(f"Unknown FAST token ID {token_id} at position {position}")
            piece = self._token_bytes[token_id]
            spans.append(TokenByteSpan(position, token_id, offset, offset + len(piece)))
            pieces.append(piece)
            offset += len(piece)
        raw = b"".join(pieces)
        decoded = raw.decode("utf-8", errors="replace")
        actual = self.tokenizer.decode(list(ids))
        if decoded != actual:
            raise UnsupportedFastTokenizer(
                "Reconstructed whole-stream bytes disagree with tokenizer.decode; "
                "byte offsets cannot be trusted"
            )
        errors, offset = [], 0
        while offset < len(raw):
            try:
                raw[offset:].decode("utf-8", errors="strict")
                break
            except UnicodeDecodeError as exc:
                start, end = offset + exc.start, offset + exc.end
                affected = tuple(span.token_position for span in spans
                                 if span.byte_start < end and span.byte_end > start)
                following = next((span.token_position for span in spans
                                  if span.byte_start <= end < span.byte_end), None)
                errors.append(InvalidUtf8Span(start, end, exc.reason, affected, following))
                offset = end
        return FastStreamReport(ids, raw, tuple(spans), decoded, tuple(errors))

    def validate_candidate(self, original_ids, candidate_ids, *,
                           preserve_coefficient_count=False, expected_coefficients=None):
        """Accept only whole-stream Unicode fixes; optional length constraints.

        Changed proposals for a UTF-8-valid original are rejected even when
        its coefficient count differs from the action horizon. For a malformed
        original, fixing the old location while moving an error elsewhere also
        fails. Length is measured after full decoding, never per-token sums.
        Candidate compressed-token count may change; callers controlling fixed
        masked positions must enforce their own allowed edit positions.
        """
        expected = (None if expected_coefficients is None else
                    _nonnegative_integer(expected_coefficients, "expected_coefficients"))
        original, candidate = self.inspect(original_ids), self.inspect(candidate_ids)
        reasons = []
        if original.utf8_valid and original.token_ids != candidate.token_ids:
            reasons.append("original_stream_is_utf8_valid")
        if not candidate.utf8_valid:
            reasons.append("candidate_has_invalid_utf8")
        if preserve_coefficient_count and candidate.coefficient_count != original.coefficient_count:
            reasons.append("coefficient_count_changed")
        if expected is not None and candidate.coefficient_count != expected:
            reasons.append("unexpected_coefficient_count")
        return RepairValidation(not reasons, tuple(reasons), original, candidate)
