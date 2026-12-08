"""List prices and cache minimums by model, and what a request cost.

Prices are US dollars per million tokens, as published in December 2026.
Anthropic bills cache writes at 1.25x the input price for the 5-minute TTL
and 2x for the 1-hour TTL; OpenAI does not charge for writes.  Pass your own
table with ``--prices`` when you pay something else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from .usage import Usage

T = TypeVar("T")


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    write_5m: float
    write_1h: float

    def scaled(self, factor: float) -> Price:
        return Price(
            *(v * factor for v in (self.input, self.output, self.cache_read, self.write_5m, self.write_1h))
        )


def anthropic(input: float, output: float, read: float | None = None) -> Price:
    return Price(input, output, input * 0.1 if read is None else read, input * 1.25, input * 2)


def openai(input: float, output: float, cached: float) -> Price:
    return Price(input, output, cached, input, input)


PRICES: dict[str, Price] = {
    "claude-fable-5-2": anthropic(8, 40, 0.20),
    "claude-mythos-5-2": anthropic(8, 40, 0.20),
    "claude-fable-5-1": anthropic(10, 50, 0.25),
    "claude-mythos-5-1": anthropic(10, 50, 0.25),
    "claude-fable-5": anthropic(10, 50),
    "claude-mythos-5": anthropic(10, 50),
    "claude-opus-5-5": anthropic(4, 20, 0.20),
    "claude-opus-5": anthropic(5, 25),
    "claude-opus-4-8": anthropic(5, 25),
    "claude-opus-4-7": anthropic(5, 25),
    "claude-opus-4-6": anthropic(5, 25),
    "claude-opus-4-5": anthropic(5, 25),
    "claude-opus-4-1": anthropic(15, 75),
    "claude-opus-4": anthropic(15, 75),
    "claude-sonnet-5-5": anthropic(2, 10, 0.10),
    "claude-sonnet-5": anthropic(2, 10),
    "claude-sonnet-4-6": anthropic(3, 15),
    "claude-sonnet-4-5": anthropic(3, 15),
    "claude-sonnet-4": anthropic(3, 15),
    "claude-haiku-5-5": anthropic(0.10, 0.50),
    "claude-haiku-4-5": anthropic(1, 5),
    "claude-3-5-haiku": anthropic(0.80, 4),
    "gpt-5": openai(1.25, 10, 0.125),
    "gpt-5-mini": openai(0.25, 2, 0.025),
    "gpt-5-nano": openai(0.05, 0.40, 0.005),
    "gpt-4.1": openai(2, 8, 0.50),
    "gpt-4.1-mini": openai(0.40, 1.60, 0.10),
    "gpt-4.1-nano": openai(0.10, 0.40, 0.025),
    "gpt-4o": openai(2.50, 10, 1.25),
    "gpt-4o-mini": openai(0.15, 0.60, 0.075),
    "o3": openai(2, 8, 0.50),
    "o4-mini": openai(1.10, 4.40, 0.275),
}

# Prompts above the threshold are billed at the second price, the whole request.
TIERS: dict[str, tuple[int, Price]] = {
    "claude-haiku-5-5": (100_000, anthropic(0.50, 2.50)),
}

# speed: "fast"; cache prices are assumed to scale with the input price.
FAST: dict[str, float] = {
    "claude-opus-5-5": 2.0,
    "claude-fable-5-2": 2.0,
    "claude-mythos-5-2": 2.0,
}

# Shortest prefix a cache_control breakpoint will cache, in tokens.
ANTHROPIC_MINIMUM: dict[str, int] = {
    "claude-opus-5-5": 512,
    "claude-opus-5": 512,
    "claude-fable-5": 512,
    "claude-fable-5-1": 512,
    "claude-fable-5-2": 512,
    "claude-mythos-5": 512,
    "claude-mythos-5-1": 512,
    "claude-mythos-5-2": 512,
    "claude-sonnet-5-5": 512,
    "claude-haiku-5-5": 512,
    "claude-opus-4-8": 1024,
    "claude-sonnet-5": 1024,
    "claude-sonnet-4-6": 1024,
    "claude-sonnet-4-5": 1024,
    "claude-opus-4-1": 1024,
    "claude-opus-4": 1024,
    "claude-sonnet-4": 1024,
    "claude-opus-4-7": 2048,
    "claude-mythos-preview": 2048,
    "claude-3-5-haiku": 2048,
    "claude-opus-4-6": 4096,
    "claude-opus-4-5": 4096,
    "claude-haiku-4-5": 4096,
}
DEFAULT_ANTHROPIC_MINIMUM = 1024

_VENDOR = re.compile(r"^(?:(?:us|eu|apac|global|jp|au)\.)?(?:anthropic\.)?")
_SNAPSHOT = re.compile(r"^(?:-\d{8}|-\d{4}-\d{2}-\d{2}|-latest|-v\d+(?::\d+)?)*$")


def normalize(model: str) -> str:
    """The model's name without what gateways and clouds add to it.

    ``us.anthropic.claude-sonnet-4-6@20250929[1m]``, ``vertex_ai/claude-sonnet-4-6`` and
    OpenRouter's ``anthropic/claude-sonnet-4.6`` all become ``claude-sonnet-4-6``.
    """
    name = model.strip().lower()
    name = re.sub(r"\[.*?\]$", "", name)
    name = name.split("@", 1)[0].rsplit("/", 1)[-1]
    name = _VENDOR.sub("", name)
    if name.startswith("claude"):
        name = re.sub(r"(?<=\d)\.(?=\d)", "-", name)  # OpenRouter writes versions with dots
    return name


def lookup(table: Mapping[str, T], model: str) -> T | None:
    """The entry for ``model``: the longest key it starts with, followed only by a snapshot date."""
    name = normalize(model)
    best = None
    for key in table:
        if (
            name.startswith(key)
            and _SNAPSHOT.match(name[len(key) :])
            and (best is None or len(key) > len(best))
        ):
            best = key
    return table[best] if best is not None else None


def anthropic_minimum(model: str) -> tuple[int, bool]:
    """The cacheable minimum for ``model`` and whether it is known (not the default)."""
    known = lookup(ANTHROPIC_MINIMUM, model)
    return (known, True) if known is not None else (DEFAULT_ANTHROPIC_MINIMUM, False)


class Prices:
    def __init__(self, extra: Mapping[str, Price] | None = None) -> None:
        self.table = dict(PRICES)
        self.table.update(extra or {})

    @classmethod
    def load(cls, path: str | Path | None) -> Prices:
        if path is None:
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        extra = {}
        for model, spec in raw.items():
            spec = dict(spec)
            inp = float(spec["input"])
            extra[model.lower()] = Price(
                input=inp,
                output=float(spec["output"]),
                cache_read=float(spec.get("cache_read") or inp * 0.1),
                write_5m=float(spec.get("write_5m") or spec.get("cache_write") or inp * 1.25),
                write_1h=float(spec.get("write_1h") or inp * 2),
            )
        return cls(extra)

    def price(self, model: str, prompt_tokens: int = 0, fast: bool = False) -> Price | None:
        base = lookup(self.table, model)
        if base is None:
            return None
        tier = lookup(TIERS, model)
        if tier is not None and prompt_tokens > tier[0] and base == lookup(PRICES, model):
            base = tier[1]  # a price from --prices is taken as given
        factor = lookup(FAST, model) if fast else None
        return base.scaled(factor) if factor else base

    def cost(self, model: str, usage: Usage, fast: bool = False) -> float | None:
        price = self.price(model, usage.prompt, fast)
        if price is None:
            return None
        return cost(price, usage)


def cost(price: Price, usage: Usage) -> float:
    return (
        usage.input * price.input
        + usage.cache_read * price.cache_read
        + usage.write_5m * price.write_5m
        + usage.write_1h * price.write_1h
        + usage.output * price.output
    ) / 1e6
