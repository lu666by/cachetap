"""The providers' caching rules, as they document them.

Four kinds of cache are told apart.  Claude's writes only at ``cache_control``
breakpoints, and checks 20 blocks for an entry, from each of them back.
OpenAI's, from GPT-5.6 on, writes at breakpoints too, and places one itself at
the end of the latest message.  Before GPT-5.6 it caches any long enough
prefix.  So do the other servers cachetap knows of, without a minimum, in
blocks of 16 to 256 tokens: vLLM, SGLang, llama.cpp, DeepSeek.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .pricing import gpt_version, long_retention, normalize
from .prompt import Prompt

LOOKBACK = 20  # positions an Anthropic breakpoint checks for an entry, its own included

# How long an entry is sure to be kept, in seconds: from the request that writes it, and from each one
# that reads it. A provider may keep it longer, and OpenAI says so of all of its lifetimes.
LIFETIMES: dict[str, tuple[float, float]] = {
    "5m": (300, 300),  # cache_control
    "1h": (3600, 3600),
    "30m": (1800, 1800),  # prompt_cache_options
    "12h": (43200, 1800),
    "in_memory": (300, 300),  # prompt_cache_retention: "typically" 5 to 10 minutes, or about 30
    "24h": (1800, 1800),
    "": (math.inf, math.inf),  # until the space is needed
}


SPOKEN = {"5m": "5 minutes", "1h": "an hour", "30m": "30 minutes", "12h": "12 hours"}


@dataclass(frozen=True)
class Rules:
    name: str
    vendor: str  # whose rules they are; "" for plain prefix caching
    breakpoints: bool  # entries exist only where breakpoints put them
    minimum: int | None  # tokens; None: depends on the model
    step: int = 1  # reads come in multiples of this, above the minimum
    slack: int = 0  # tokens by which a read may fall short of the shared prefix
    longest: float = math.inf  # the longest lifetime a request can ask for, in seconds


ANTHROPIC = Rules("anthropic", "anthropic", True, None, longest=3600)
# OpenAI's breakpoints are its own here, at intervals of up to about this many tokens.
OPENAI = Rules("openai", "openai", False, 1024, step=128, slack=2048)
OPENAI_56 = Rules("openai-5.6", "openai", True, 1024, longest=43200)
AUTO = Rules("auto", "", False, 0, slack=256)
RULES = ("anthropic", "openai", "auto")  # what --rules can ask for


def rules_for(api: str, upstream: str, model: str = "", override: str | None = None) -> Rules:
    """The caching rules a request is held to.

    Claude's for the Messages API on api.anthropic.com, and for Claude models wherever they are
    served: a gateway such as LiteLLM or a company proxy forwards to the same cache. OpenAI's for
    api.openai.com and Azure OpenAI, and for OpenAI's own models behind a gateway. Plain prefix
    caching for the rest: vLLM, SGLang, llama.cpp, DeepSeek, open-weights models (gpt-oss
    included), and the Anthropic-compatible endpoints other vendors serve their models on.
    """
    host = (urlsplit(upstream).hostname or "").lower()
    name = normalize(model)
    if override:
        vendor = override
    elif api == "anthropic":
        claude = host == "anthropic.com" or host.endswith(".anthropic.com") or name.startswith("claude")
        vendor = "anthropic" if claude else "auto"
    elif (
        host == "api.openai.com"
        or host.endswith((".api.openai.com", ".openai.azure.com"))  # the first is a region's
        or (re.match(r"(?:gpt-|chatgpt-|o[134](?:-|$))", name) and not name.startswith("gpt-oss"))
    ):
        vendor = "openai"
    else:
        vendor = "auto"
    if vendor == "openai":
        return OPENAI_56 if gpt_version(model) >= (5, 6) else OPENAI
    return ANTHROPIC if vendor == "anthropic" else AUTO


def lifetime(rules: Rules, prompt: Prompt, model: str) -> str:
    """The lifetime of a prefix that is cached without a breakpoint, a key of ``LIFETIMES``."""
    if rules.vendor != "openai":
        return ""
    if prompt.retention in ("24h", "in_memory"):
        return prompt.retention
    return "24h" if long_retention(model) else "in_memory"


@dataclass(eq=False, slots=True)
class Entry:
    """A cached prefix."""

    rid: int  # the request that wrote it; -1 when cachetap did not see the writer
    seg: int  # its last segment, in the writer's prompt
    ttl: str  # a key of ``LIFETIMES``
    written: float
    key: str = ""  # the API key it was written with
    ready: float | None = None  # when it became readable
    tokens: int = 0  # its size, once a bill has told
    reads: int = 0
    uses: list[float] = field(default_factory=list)  # when the last requests that read it started

    @property
    def used(self) -> float:
        return self.uses[-1] if self.uses else self.written

    @property
    def expires(self) -> float:
        life, refresh = LIFETIMES[self.ttl]
        return max(self.written + life, self.used + refresh)

    def touch(self, t: float) -> None:
        self.uses.append(t)
        del self.uses[:-8]

    def untouch(self, t: float) -> None:
        """The request that started at ``t`` did not read it after all."""
        if t in self.uses:
            self.uses.remove(t)

    def state(self, t: float) -> str:
        if self.ready is None or self.ready > t:
            return "pending"
        return "ok" if t < self.expires else "expired"


def reach(rules: Rules, prompt: Prompt, seg: int, ttl: str, long: int = -1) -> str:
    """Whether the request's breakpoints let it read an entry that ends at ``seg``: "ok", or why not.

    ``long`` is where the longest prefix ends that it can read from an entry with a 12-hour lifetime.
    """
    if not rules.breakpoints:
        return "ok"
    after = [b for b in prompt.breakpoints if b >= seg]
    if not after:
        return "after_breakpoint"
    if rules.vendor == "anthropic" and all(
        prompt.positions[b] - prompt.positions[seg] >= LOOKBACK for b in after
    ):
        return "lookback"
    if prompt.boundaries is not None and seg not in prompt.boundaries:
        return "unmarked"
    # A breakpoint that asks for a longer lifetime writes the whole prefix again, this part included.
    if rules.vendor == "openai":  # unless that part has it already
        longer = ttl == "30m" and any(b > long and t == "12h" for b, t in prompt.breakpoints.items())
    else:
        longer = ttl == "5m" and any(b > seg and prompt.breakpoints[b] == "1h" for b in after)
    return "longer_ttl" if longer else "ok"
