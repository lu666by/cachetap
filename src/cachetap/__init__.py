"""cachetap: a local proxy that records LLM API traffic and explains every prompt-cache miss."""

from __future__ import annotations

__version__ = "0.1.0"

from .analyze import Analyzer, Finding
from .diff import Change, compare
from .prompt import Prompt, Segment, parse_prompt
from .proxy import Proxy
from .store import Record, Store
from .usage import Usage, parse_response

__all__ = [
    "Analyzer",
    "Change",
    "Finding",
    "Prompt",
    "Proxy",
    "Record",
    "Segment",
    "Store",
    "Usage",
    "__version__",
    "compare",
    "parse_prompt",
    "parse_response",
]
