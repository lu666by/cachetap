"""List prices and cache minimums by model, and what a request cost.

Prices are US dollars per million tokens, as published in December 2026.
Writing to the cache costs more than ordinary input: at Anthropic 1.25x for
the 5-minute TTL and 2x for the 1-hour TTL, at OpenAI 1.25x for 30 minutes and
2.5x for 12 hours on GPT-5.6 and later (earlier models write for free).  Pass
your own table with ``--prices`` when you pay something else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TypeVar

from .usage import WRITES, Usage

T = TypeVar("T")


@dataclass(frozen=True)
class Price:
    """One price for each count in ``Usage`` that is billed."""

    input: float
    output: float
    cache_read: float
    write_5m: float
    write_1h: float
    write_30m: float
    write_12h: float

    def scaled(self, factor: float) -> Price:
        return Price(*(getattr(self, f.name) * factor for f in fields(self)))


def anthropic(input: float, output: float, read: float | None = None) -> Price:
    short, long = input * 1.25, input * 2
    return Price(input, output, input * 0.1 if read is None else read, short, long, short, long)


def openai(input: float, output: float, cached: float | None = None) -> Price:
    """Models before GPT-5.6; without a cached price, cached tokens cost what others do."""
    return Price(input, output, input if cached is None else cached, input, input, input, input)


def gpt56(input: float, output: float, cached: float) -> Price:
    short, long = input * 1.25, input * 2.5
    return Price(input, output, cached, short, long, short, long)


PRICES: dict[str, Price] = {
    "claude-fable-5-2": anthropic(8, 40, 0.20),
    "claude-mythos-5-2": anthropic(8, 40, 0.20),
    "claude-fable-5-1": anthropic(10, 50, 0.25),
    "claude-mythos-5-1": anthropic(10, 50, 0.25),
    "claude-fable-5": anthropic(10, 50),
    "claude-mythos-5": anthropic(10, 50),
    "claude-opus-5-6": anthropic(4, 20, 0.20),
    "claude-opus-5-5": anthropic(4, 20, 0.20),
    "claude-opus-5": anthropic(5, 25),
    "claude-opus-4-8": anthropic(5, 25),
    "claude-opus-4-7": anthropic(5, 25),
    "claude-opus-4-6": anthropic(5, 25),
    "claude-opus-4-5": anthropic(5, 25),
    "claude-opus-4-1": anthropic(15, 75),
    "claude-opus-4": anthropic(15, 75),
    "claude-sonnet-5-6": anthropic(2, 10, 0.10),
    "claude-sonnet-5-5": anthropic(2, 10, 0.10),
    "claude-sonnet-5": anthropic(2, 10),
    "claude-sonnet-4-6": anthropic(3, 15),
    "claude-sonnet-4-5": anthropic(3, 15),
    "claude-sonnet-4": anthropic(3, 15),
    "claude-haiku-5-5": anthropic(0.10, 0.50),
    "claude-haiku-4-5": anthropic(1, 5),
    "claude-3-5-haiku": anthropic(0.80, 4),
    "gpt-6.3-astra": gpt56(8, 40, 0.40),
    "gpt-6.2-astra": gpt56(8, 40, 0.40),
    "gpt-6.2-sol": gpt56(2, 10, 0.10),
    "gpt-6.1-sol": gpt56(2, 10, 0.10),
    "gpt-6.1-terra": gpt56(1, 5, 0.05),
    "gpt-6-astra": gpt56(10, 50, 1),
    "gpt-6-sol": gpt56(2, 10, 0.20),
    "gpt-6-luna": gpt56(0.10, 0.50, 0.01),
    "gpt-5.6-sol": gpt56(5, 30, 0.50),
    "gpt-5.6-terra": gpt56(2, 12, 0.20),
    "gpt-5.6-luna": gpt56(0.20, 1.20, 0.02),
    "gpt-5.5": openai(5, 30, 0.50),
    "gpt-5.5-pro": openai(30, 180),
    "gpt-5.4": openai(2.50, 15, 0.25),
    "gpt-5.4-pro": openai(30, 180),
    "gpt-5.4-mini": openai(0.75, 4.50, 0.075),
    "gpt-5.4-nano": openai(0.20, 1.25, 0.02),
    "gpt-5.3-codex": openai(1.75, 14, 0.175),
    "gpt-5.2": openai(1.75, 14, 0.175),
    "gpt-5.2-pro": openai(21, 168),
    "gpt-5.1": openai(1.25, 10, 0.125),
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
    "chat-latest": openai(5, 30, 0.50),
}

_LONG_CONTEXT = [
    m
    for m in PRICES
    if m.startswith(("gpt-6", "gpt-5.6", "gpt-5.5", "gpt-5.4")) and m not in ("gpt-5.4-mini", "gpt-5.4-nano")
]

# Prompts above the threshold are billed at the second price, the whole request.
TIERS: dict[str, tuple[int, Price]] = {
    "claude-haiku-5-5": (100_000, anthropic(0.50, 2.50)),
    **{m: (272_000, replace(PRICES[m].scaled(2), output=PRICES[m].output * 1.5)) for m in _LONG_CONTEXT},
}

# Ways to be served, as multiples of the standard prices, cache prices included.
MODES: dict[str, dict[str, float]] = {
    "fast": {
        **{m: 2.0 for m in PRICES if m.startswith(("gpt-6", "gpt-5.6"))},
        "claude-opus-5-6": 2.0,
        "claude-opus-5-5": 2.0,
        "claude-opus-5": 2.0,
        "claude-fable-5-2": 2.0,
        "claude-mythos-5-2": 2.0,
        "gpt-5.5": 2.5,
        "gpt-5.4": 2.0,
        "gpt-5.4-mini": 2.0,
        "gpt-5.3-codex": 2.0,
        "gpt-5.2": 2.0,
        "gpt-5.1": 2.0,
        "gpt-4.1": 1.75,
        "gpt-4.1-mini": 1.75,
        "gpt-4o": 1.7,
        "gpt-4o-mini": 5 / 3,
    },
    "ultrafast": {"gpt-6.2-astra": 3.0, "gpt-6.2-sol": 3.0, "gpt-6-astra": 6.0, "gpt-6.1-sol": 6.0},
    "flex": {m: 0.5 for m in PRICES if m.startswith(("gpt-", "o3", "o4"))},
}
US_ONLY = 1.1  # inference_geo: "us", on every price

# Shortest prefix a cache_control breakpoint will cache, in tokens.
ANTHROPIC_MINIMUM: dict[str, int] = {
    "claude-opus-5-6": 512,
    "claude-opus-5-5": 512,
    "claude-opus-5": 512,
    "claude-fable-5": 512,
    "claude-fable-5-1": 512,
    "claude-fable-5-2": 512,
    "claude-mythos-5": 512,
    "claude-mythos-5-1": 512,
    "claude-mythos-5-2": 512,
    "claude-sonnet-5-6": 512,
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

# These keep the thinking of the turn in progress only; the API takes earlier thinking out of the prompt.
_STRIPS_THINKING: dict[str, bool] = {
    "claude-haiku-4-5": True,
    "claude-sonnet-4-5": True,
    "claude-opus-4-1": True,
    "claude-opus-4": True,
    "claude-sonnet-4": True,
}

# OpenAI models before GPT-5.6 that can keep cached prefixes for up to 24 hours, and do by default.
_LONG_RETENTION = re.compile(
    r"gpt-(?:5\.5(?:-pro)?|5\.4|5\.2|5\.1(?:-codex(?:-max|-mini)?|-chat-latest)?|5(?:-codex)?|4\.1)"
)

_VENDOR = re.compile(r"^(?:(?:us|eu|apac|global|jp|au)\.)?(?:anthropic\.)?")
_SNAPSHOT = re.compile(r"(?:-\d{8}|-\d{4}-\d{2}-\d{2}|-latest|-v\d+(?::\d+)?)*$")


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


def base_name(model: str) -> str:
    """``normalize`` without the snapshot: ``gpt-4o`` for ``openai/gpt-4o-2024-08-06``."""
    name = normalize(model)
    for start in range(1, len(name)):
        if name[start] == "-" and _SNAPSHOT.match(name, start):
            return name[:start]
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


def strips_thinking(model: str) -> bool:
    return lookup(_STRIPS_THINKING, model) is not None


def gpt_version(model: str) -> tuple[int, int]:
    """``(5, 6)`` for ``gpt-5.6-sol``, ``(0, 0)`` for models that are not GPTs."""
    match = re.match(r"gpt-(\d+)(?:\.(\d+))?", normalize(model))
    return (int(match.group(1)), int(match.group(2) or 0)) if match else (0, 0)


def long_retention(model: str) -> bool:
    name = normalize(model)
    match = _LONG_RETENTION.match(name)
    return match is not None and _SNAPSHOT.match(name, match.end()) is not None


class Prices:
    def __init__(self, extra: Mapping[str, Price] | None = None) -> None:
        self.table = dict(PRICES)
        self.table.update(extra or {})

    @classmethod
    def load(cls, path: str | Path | None) -> Prices:
        """Prices from a JSON file: ``{model: {"input": 3, "output": 15, "cache_read": 0.3, ...}}``.

        A cache price that is left out keeps its proportion to the input price: the one it has in the
        list above or, for a model that is not there, Anthropic's.
        """
        if path is None:
            return cls()
        extra = {}
        names = {f.name for f in fields(Price)}
        try:
            for model, spec in json.loads(Path(path).read_text(encoding="utf-8")).items():
                given = {
                    name: float(spec[name]) for name in (*names, "cache_write") if spec.get(name) is not None
                }
                listed = lookup(PRICES, model) or anthropic(1, 1)
                price = replace(
                    listed.scaled(given["input"] / listed.input),
                    input=given["input"],
                    output=given["output"],
                )
                if "cache_write" in given:
                    price = replace(price, write_5m=given["cache_write"], write_30m=given["cache_write"])
                extra[normalize(model)] = replace(price, **{k: v for k, v in given.items() if k in names})
        except KeyError as exc:
            raise ValueError(f"{path}: {model} has no {exc} price") from None
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} is not a table of prices: {exc}") from None
        return cls(extra)

    def price(
        self, model: str, prompt_tokens: int = 0, mode: str = "standard", us_only: bool = False
    ) -> Price | None:
        """The prices for a prompt of this length, served this way (see ``MODES``)."""
        base = lookup(self.table, model)
        if base is None:
            return None
        tier = lookup(TIERS, model)
        if tier is not None and prompt_tokens > tier[0] and base == lookup(PRICES, model):
            base = tier[1]  # a price from --prices is taken as given
        factor = lookup(MODES.get(mode, {}), model) or 1.0
        return base.scaled(factor * US_ONLY if us_only else factor)

    def cost(self, model: str, usage: Usage, mode: str = "standard", us_only: bool = False) -> float | None:
        price = self.price(model, usage.prompt, mode, us_only)
        return None if price is None else cost(price, usage)


def cost(price: Price, usage: Usage) -> float:
    return sum(getattr(usage, f.name) * getattr(price, f.name) for f in fields(Price)) / 1e6


def write_premium(price: Price, usage: Usage) -> float:
    """What writing to the cache added to the cost of the same tokens as ordinary input."""
    return sum(getattr(usage, w) * (getattr(price, w) - price.input) for w in WRITES) / 1e6
