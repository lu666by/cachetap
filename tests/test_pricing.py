"""Prices and minimums by model id, however the id is spelled."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cachetap.analyze import rules_for
from cachetap.pricing import PRICES, Prices, anthropic_minimum, base_name, cost, lookup, normalize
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


@pytest.mark.parametrize("model", ["gpt-5-pro", "o3-mini", "claude-sonnet-9-9", "my-local-model"])
def test_unknown_models_have_no_price(model: str) -> None:
    assert lookup(PRICES, model) is None


def test_normalize() -> None:
    assert normalize("  US.Anthropic.Claude-Haiku-4-5@x[1m]") == "claude-haiku-4-5"


def test_the_name_without_the_snapshot() -> None:
    assert base_name("openai/gpt-4o-2024-08-06") == "gpt-4o"
    assert base_name("claude-haiku-4-5-20251001") == "claude-haiku-4-5"
    assert base_name("us.anthropic.claude-sonnet-4-5-20250929-v1:0") == "claude-sonnet-4-5"
    assert base_name("gpt-5.6-sol") == "gpt-5.6-sol"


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
    fast = prices.price("claude-opus-5-5", mode="fast")
    assert fast is not None and (fast.input, fast.output) == (8, 40)
    assert prices.cost("nanoserve-local", small) is None


def test_what_openai_charges_for_cache_writes() -> None:
    usage = Usage(input=1000, cache_read=4000, write_30m=3000, write_12h=4000)
    paid = (1000 * 2 + 4000 * 0.10 + 3000 * 2.5 + 4000 * 5) / 1e6
    assert Prices().cost("gpt-6.1-sol", usage) == pytest.approx(paid)
    free = Usage(input=1000, cache_read=1024)  # before GPT-5.6, writes are not billed
    assert Prices().cost("gpt-5.4", free) == pytest.approx((1000 * 2.50 + 1024 * 0.25) / 1e6)


def test_ways_to_be_served() -> None:
    prices, usage = Prices(), Usage(input=1000, cache_read=5000, output=100)

    def factor(model: str, mode: str = "standard", us_only: bool = False) -> float:
        served, standard = prices.cost(model, usage, mode, us_only), prices.cost(model, usage)
        assert served is not None and standard is not None
        return round(served / standard, 3)

    assert factor("gpt-6.1-sol", "flex") == 0.5
    assert factor("gpt-6.1-sol", "fast") == 2
    assert factor("gpt-6.1-sol", "ultrafast") == 6
    assert factor("claude-opus-5-6", "fast") == 2
    assert factor("claude-opus-5-6", us_only=True) == 1.1


def test_long_prompts_cost_more() -> None:
    """Above 272,000 tokens OpenAI bills the whole request at the higher prices."""
    prices = Prices()
    long = prices.price("gpt-5.6-sol", prompt_tokens=300_000)
    assert long is not None and (long.input, long.output, long.cache_read) == (10, 45, 1)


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


def test_prices_load_normalizes_org_prefix_and_keeps_zero_prices(tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps(
            {
                "Qwen/Qwen2.5-7B": {
                    "input": 1.0,
                    "output": 2.0,
                    "cache_read": 0.0,
                    "write_5m": 0.0,
                    "write_1h": 0.0,
                }
            }
        )
    )
    prices = Prices.load(path)
    for model_id in ("Qwen/Qwen2.5-7B", "qwen2.5-7b"):
        p = prices.price(model_id)
        assert p is not None
        assert (p.input, p.output, p.cache_read, p.write_5m, p.write_1h) == (1.0, 2.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ("{", "is not a table of prices"),
        ("[1, 2]", "is not a table of prices"),
        ('{"m": 3}', "is not a table of prices"),
        ('{"m": {"input": "cheap", "output": 1}}', "is not a table of prices"),
        ('{"m": {"input": 3}}', "m has no 'output' price"),
    ],
)
def test_a_table_of_prices_with_a_mistake(tmp_path: Path, table: str, message: str) -> None:
    path = tmp_path / "prices.json"
    path.write_text(table)
    with pytest.raises(ValueError, match=message):
        Prices.load(path)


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
        ("openai-chat", "https://api.openai.com/v1", "gpt-5.6-sol", "openai-5.6"),
        ("openai-responses", "https://eu.api.openai.com/v1", "gpt-6.1-sol-2026-11-04", "openai-5.6"),
        ("openai-chat", "https://openrouter.ai/api/v1", "openai/gpt-6-luna", "openai-5.6"),
        ("openai-chat", "https://api.openai.com/v1", "gpt-5.5", "openai"),
    ],
)
def test_which_rules_a_request_is_held_to(api: str, upstream: str, model: str, rules: str) -> None:
    assert rules_for(api, upstream, model).name == rules
    assert rules_for(api, upstream, model, "auto").name == "auto"
