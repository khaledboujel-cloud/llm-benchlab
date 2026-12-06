from __future__ import annotations

import pytest

from benchlab.errors import ConfigError
from benchlab.models.pricing import Pricing


def test_pricing_computes_cost_per_million_tokens() -> None:
    pricing = Pricing.parse({"input_per_mtok": 3.0, "output_per_mtok": 15.0})
    assert pricing is not None
    assert pricing.cost(1_000_000, 1_000_000) == pytest.approx(18.0)
    assert pricing.cost(1_000, 2_000) == pytest.approx(0.003 + 0.03)
    assert pricing.cost(None, None) is None


def test_pricing_is_optional() -> None:
    assert Pricing.parse(None) is None


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"input_per_mtok": -1, "output_per_mtok": 1},
        {"input_per_mtok": "3", "output_per_mtok": 1},
        {"input_per_mtok": 3, "output_per_mtok": 1, "extra": 2},
        [1, 2],
    ],
)
def test_invalid_pricing_is_rejected(value: object) -> None:
    with pytest.raises(ConfigError):
        Pricing.parse(value)
