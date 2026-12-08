"""Prices and minimums by model id, however the id is spelled."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cachetap.analyze import rules_for
from cachetap.pricing import PRICES, Prices, anthropic_minimum, cost, lookup, normalize
from cachetap.usage import Usage


@pytest.mark.parametrize(
    ("model", "key"),
    [
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5"),
        ("claude-sonnet-4-6@20260101", "claude-sonnet-4-6"),
        ("claude-sonnet-4-6[1m]", "claude-sonnet-4-6"),
        ("anthropic/claude-opus-4-7", "claude-opus-4-7"),
        ("anthropic/claude-sonnet-4.5", "claude-sonnet-4-5"),
        ("openrouter/anthropic/claude-opus-4.1", "claude-opus-4-1"),
        ("vertex_ai/claude-opus-4-1@20250805", "claude-opus-4-1"),
        ("bedrock/us.anthropic.claude-3-5-haiku-20241022-v1:0", "claude-3-5-haiku"),
        ("openai/gpt-4.1", "gpt-4.1"),
        ("azure/gpt-4o-mini", "gpt-4o-mini"),
        ("claude-opus-4-20250514", "claude-opus-4"),
        ("claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("claude-sonnet-5", "claude-sonnet-5"),
        ("claude-3-5-haiku-latest", "claude-3-5-haiku"),
        ("gpt-4o-2024-08-06", "gpt-4o"),
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
        ("gpt-5-mini", "gpt-5-mini"),
    ],
)
def test_model_ids_resolve(model: str, key: str) -> None:
    assert lookup(PRICES, model) is PRICES[key]


@pytest.mark.parametrize("model", ["gpt-5-pro", "o3-mini", "claude-sonnet-5-6", "my-local-model"])
def test_unknown_models_have_no_price(model: str) -> None:
    assert lookup(PRICES, model) is None


def test_normalize() -> None:
    assert normalize("  US.Anthropic.Claude-Haiku-4-5@x[1m]") == "claude-haiku-4-5"


def test_cost_of_a_cached_request() -> None:
    usage = Usage(input=1000, cache_read=100_000, write_5m=10_000, write_1h=2_000, output=500)
    price = PRICES["claude-sonnet-4-6"]
    expected = (1000 * 3 + 100_000 * 0.30 + 10_000 * 3.75 + 2_000 * 6 + 500 * 15) / 1e6
    assert cost(price, usage) == pytest.approx(expected)


def test_tiers_fast_mode_and_unknown_models() -> None:
    prices = Prices()
    small = Usage(input=50_000, output=10)
    large = Usage(input=150_000, output=10)
    assert prices.cost("claude-haiku-5-5", small) == pytest.approx((50_000 * 0.10 + 10 * 0.50) / 1e6)
    assert prices.cost("claude-haiku-5-5", large) == pytest.approx((150_000 * 0.50 + 10 * 2.50) / 1e6)
    fast = prices.price("claude-opus-5-5", fast=True)
    assert fast is not None and (fast.input, fast.output) == (8, 40)
    assert prices.cost("nanoserve-local", small) is None


def test_prices_from_a_file(tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps({"my-model": {"input": 1, "output": 2}, "claude-haiku-5-5": {"input": 9, "output": 9}})
    )
    prices = Prices.load(path)
    mine = prices.price("my-model")
    assert mine is not None and (mine.cache_read, mine.write_5m, mine.write_1h) == (0.1, 1.25, 2)
    override = prices.price("claude-haiku-5-5", prompt_tokens=500_000)
    assert override is not None and override.input == 9  # a price you set is not re-tiered


def test_cache_minimums() -> None:
    assert anthropic_minimum("claude-sonnet-4-6") == (1024, True)
    assert anthropic_minimum("claude-haiku-4-5-20251001") == (4096, True)
    assert anthropic_minimum("claude-opus-5-5") == (512, True)
    assert anthropic_minimum("claude-opus-4-7") == (2048, True)
    assert anthropic_minimum("claude-future-9") == (1024, False)


@pytest.mark.parametrize(
    ("api", "upstream", "model", "rules"),
    [
        ("anthropic", "https://api.anthropic.com", "claude-sonnet-4-6", "anthropic"),
        ("anthropic", "https://api.anthropic.com", "whatever", "anthropic"),
        ("anthropic", "http://litellm.internal:4000", "anthropic/claude-sonnet-4-6", "anthropic"),
        ("anthropic", "https://api.deepseek.com/anthropic", "deepseek-chat", "auto"),
        ("openai-chat", "https://api.openai.com/v1", "my-finetune", "openai"),
        ("openai-chat", "https://me.openai.azure.com/openai", "gpt-4o", "openai"),
        ("openai-chat", "https://openrouter.ai/api/v1", "openai/gpt-4.1", "openai"),
        ("openai-responses", "http://gateway:8080/v1", "o4-mini", "openai"),
        ("openai-chat", "http://localhost:8000/v1", "gpt-oss-120b", "auto"),
        ("openai-chat", "http://localhost:8000/v1", "Qwen/Qwen3-8B", "auto"),
        ("openai-chat", "http://localhost:8000/v1", "o1-mini", "openai"),
        ("openai-chat", "http://localhost:8000/v1", "olmo-2", "auto"),
    ],
)
def test_which_rules_a_request_is_held_to(api: str, upstream: str, model: str, rules: str) -> None:
    assert rules_for(api, upstream, model).name == rules
    assert rules_for(api, upstream, model, "auto").name == "auto"
