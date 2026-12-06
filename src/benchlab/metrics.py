"""Answer extraction and scoring.

Extraction is where evaluation pipelines usually break: a model that knows the
answer but formats it differently is scored wrong, and the resulting number
looks like a capability difference. The extractors below are small, explicit
and tested against the formats models actually produce.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

_NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_BOXED_NUMBER = re.compile(r"(?i)\\boxed\{\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*}")
_EXPLICIT_CHOICE = re.compile(
    r"(?i)\b(?:final\s+answer|answer)\b\s*(?:is|:|=|-)?\s*[*_`\s]*[\(\[]?\s*([A-Za-z])[*_`\)\]\s]*(?=[.,;:]|\s|$)"
)
_ANSWER_SENTENCE_CHOICE = re.compile(r"(?i)\b(?:final\s+answer|answer)\b[\s\S]{0,60}?\b([A-Z])\b")
_BOXED_CHOICE = re.compile(r"(?i)\\boxed\{\s*([A-Za-z])\s*\}")
_OPTION_CHOICE = re.compile(r"(?i)\b(?:option|choice)\s*[\(\[]?\s*([A-Za-z])\b")
_LINE_CHOICE = re.compile(r"(?m)^\s*[\(\[]?([A-Za-z])[\)\]]?[.):]?\s*$")
_TRAILING_CHOICE = re.compile(r"\b([A-Za-z])\b")


def extract_mcq_choice(text: str, allowed: str = "ABCD") -> str | None:
    """Return the chosen letter, or ``None`` when the answer is ambiguous.

    Explicit formats win over a bare letter, because prose is full of capital
    letters that are not answers ("I", "A"). Only letters present in
    ``allowed`` are considered.
    """
    allowed = allowed.upper()
    if not allowed:
        return None

    def last_match(pattern: re.Pattern[str]) -> str | None:
        matches = [match.upper() for match in pattern.findall(text)]
        matches = [match for match in matches if match in allowed]
        return matches[-1] if matches else None

    boxed = last_match(_BOXED_CHOICE)
    if boxed:
        return boxed
    explicit = last_match(_EXPLICIT_CHOICE)
    if explicit:
        return explicit
    option = last_match(_OPTION_CHOICE)
    if option:
        return option
    sentence = last_match(_ANSWER_SENTENCE_CHOICE)
    if sentence:
        return sentence
    line = last_match(_LINE_CHOICE)
    if line:
        return line
    # Last resort: a standalone letter near the end, which is how many models
    # finish a multiple-choice answer without any label.
    tail = text[-80:]
    matches = [match.upper() for match in _TRAILING_CHOICE.findall(tail)]
    matches = [match for match in matches if match in allowed]
    return matches[-1] if matches else None


def extract_number(text: str) -> float | None:
    """Return the last number in ``text``, accepting thousands separators."""
    matches = _NUMBER.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def extract_final_number(text: str) -> float | None:
    """Return the answer a chain-of-thought response commits to.

    The conventions are tried in order of reliability: ``\\boxed{}``, the
    GSM8K ``####`` marker, then the last number anywhere in the response.
    """
    boxed = _BOXED_NUMBER.search(text)
    if boxed:
        return float(boxed.group(1).replace(",", ""))
    if "####" in text:
        tail = text.rsplit("####", 1)[1]
        first = _NUMBER.search(tail)
        if first:
            return float(first.group().replace(",", ""))
    return extract_number(text)


def normalize_text(text: str) -> str:
    """Lowercase, normalise Unicode and collapse whitespace and punctuation."""
    decomposed = unicodedata.normalize("NFKC", text).lower()
    cleaned = "".join(char if char.isalnum() or char.isspace() else " " for char in decomposed)
    return " ".join(cleaned.split())


def exact_match(prediction: str, reference: str) -> bool:
    return normalize_text(prediction) == normalize_text(reference)


def numeric_match(prediction: str, expected: float, *, tolerance: float = 1e-6) -> bool:
    value = extract_final_number(prediction)
    return value is not None and math.isclose(value, expected, rel_tol=1e-9, abs_tol=tolerance)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).lower())


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token overlap, computed as a multiset intersection."""
    predicted = Counter(_tokens(prediction))
    expected = Counter(_tokens(reference))
    overlap = sum((predicted & expected).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (2021).

    ``n`` samples were drawn, ``c`` of them passed, and the question is the
    probability that at least one of ``k`` samples passes. The closed-form
    estimator is used instead of sampling, so the value is exact and testable.
    """
    if n < 1:
        raise ValueError("n must be positive")
    if not 0 <= c <= n:
        raise ValueError("c must be between 0 and n")
    if k < 1:
        raise ValueError("k must be positive")
    if k > n:
        raise ValueError("k cannot exceed n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return sum(values) / len(values)


def percentile(values: Sequence[float], quantile: float) -> float:
    """Linear-interpolated percentile; ``quantile`` is in ``[0, 1]``."""
    if not values:
        raise ValueError("cannot take a percentile of an empty sequence")
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction
