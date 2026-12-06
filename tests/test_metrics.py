from __future__ import annotations

import math

import pytest

from benchlab.metrics import (
    exact_match,
    extract_final_number,
    extract_mcq_choice,
    extract_number,
    mean,
    numeric_match,
    pass_at_k,
    percentile,
    token_f1,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("B", "B"),
        ("b", "B"),
        ("Answer: C", "C"),
        ("The answer is (D).", "D"),
        ("Answer: **A**", "A"),
        ("\\boxed{C}", "C"),
        ("The correct option is (C).", "C"),
        ("Choice B is right.", "B"),
        ("B\nBecause the others are false.", "B"),
        ("I think A is tempting, but B.", "B"),
        ("Final answer: (b)", "B"),
        ("I do not know.", None),
        ("Answer: 42", None),
        ("", None),
    ],
)
def test_extract_mcq_choice(text: str, expected: str | None) -> None:
    assert extract_mcq_choice(text) == expected


def test_extract_mcq_choice_respects_allowed_letters() -> None:
    assert extract_mcq_choice("The answer is C", allowed="AB") is None
    assert extract_mcq_choice("Answer: B", allowed="AB") == "B"


def test_extract_mcq_choice_takes_the_last_explicit_answer() -> None:
    text = "Answer: A\nWait, the correct answer is C."
    assert extract_mcq_choice(text) == "C"


def test_extract_number_handles_thousands_and_signs() -> None:
    assert extract_number("It costs $1,234.50 today.") == pytest.approx(1234.5)
    assert extract_number("The temperature is -3.5 degrees.") == pytest.approx(-3.5)
    assert extract_number("no digits here") is None


def test_extract_final_number_prefers_boxed_then_marker() -> None:
    assert extract_final_number("work... \\boxed{7}") == pytest.approx(7)
    assert extract_final_number("work... #### 42\nThe end.") == pytest.approx(42)
    assert extract_final_number("work... #### 1,250") == pytest.approx(1250)
    assert extract_final_number("first 3 then 4") == pytest.approx(4)


def test_numeric_match_uses_the_committed_answer() -> None:
    assert numeric_match("so the answer is #### 12", 12)
    assert not numeric_match("so the answer is #### 13", 12)
    assert not numeric_match("no number", 12)


def test_exact_match_normalises_case_and_punctuation() -> None:
    assert exact_match("  Paris. ", "paris")
    assert exact_match("New   York", "new york")
    assert not exact_match("Paris", "London")


def test_token_f1_known_values() -> None:
    assert token_f1("the cat sat", "the cat sat") == pytest.approx(1.0)
    assert token_f1("cat", "dog") == 0.0
    # precision 1/2, recall 1/3 -> F1 0.4
    assert token_f1("cat dog", "cat sat on") == pytest.approx(0.4)
    assert token_f1("", "") == 0.0


def test_pass_at_k_matches_the_closed_form() -> None:
    assert pass_at_k(n=10, c=5, k=1) == pytest.approx(0.5)
    assert pass_at_k(n=10, c=0, k=1) == 0.0
    assert pass_at_k(n=10, c=10, k=5) == 1.0
    assert pass_at_k(n=10, c=1, k=10) == 1.0
    assert pass_at_k(n=200, c=1, k=1) == pytest.approx(0.005)
    assert pass_at_k(n=200, c=1, k=10) == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("n", "c", "k"),
    [(0, 0, 1), (10, 11, 1), (10, 5, 0), (10, 5, 11)],
)
def test_pass_at_k_rejects_impossible_arguments(n: int, c: int, k: int) -> None:
    with pytest.raises(ValueError):
        pass_at_k(n, c, k)


def test_mean_and_percentile_edges() -> None:
    assert mean([1, 2, 3]) == pytest.approx(2)
    assert percentile([5], 0.5) == 5
    assert percentile([0, 10], 0.5) == pytest.approx(5)
    assert percentile([0, 10], 0.25) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(ValueError):
        percentile([], 0.5)
    with pytest.raises(ValueError):
        percentile([1, 2], 1.5)
    assert math.isclose(percentile([0, 10], 1.0), 10)
