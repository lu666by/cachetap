"""Keeps credentials out of the recording.

The headers of a request are not recorded. This is for the other places that can hold a key: its
address, the body (tokens for MCP servers, a gateway's ``api_key``) and answers that repeat it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qsl

from .store import key_id

SHOWN = ("api-version", "beta")  # the query parameters whose values are recorded
FIELDS = ("authorization", "authorization_token", "api_key")
_NAME = re.compile(r"(?:.*[_-])?(?:auth|authorization|key|password|secret|token)", re.IGNORECASE)
_LONG = 16  # shorter ones are placeholders like EMPTY, a word that the prompt can contain as well


def secrets(headers: Mapping[str, str], query: str = "") -> set[str]:
    """The credentials in the headers and the query of a request."""
    values = [v.split()[-1] for k, v in headers.items() if _NAME.fullmatch(k) and v.strip()]
    values += [v for k, v in parse_qsl(query) if k not in SHOWN]
    return {v for v in values if len(v) >= _LONG}


def scrub(raw: bytes, known: set[str]) -> bytes:
    """``raw`` without the credentials in ``known``."""
    for secret in known:
        raw = raw.replace(secret.encode("utf-8", "surrogatepass"), b"[key]")
    return raw


def body(payload: dict[str, Any], known: set[str]) -> dict[str, Any]:
    """A request with fingerprints for the credentials in its fields, which are added to ``known``.

    Without any, the same object comes back.
    """
    out = {}
    for name, value in payload.items():
        if name == "input" and isinstance(value, list):  # the history; tools can be added in it
            value = [_field("tools", v, known) if _adds_tools(v) else v for v in value]
        elif name not in ("messages", "system"):
            value = _field(name, value, known)
        out[name] = value
    return payload if out == payload else out


def _adds_tools(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "additional_tools"


def _field(name: str, value: Any, known: set[str], within: str = "") -> Any:
    if isinstance(value, str):
        if within == "headers":
            known |= secrets({name: value})
        elif name in FIELDS or (within, name) == ("domain_secrets", "value"):
            known |= secrets({"key": value})
        else:
            return value
        return f"[key {key_id(value)}]"
    if isinstance(value, list):
        return [_field("", v, known, name) for v in value]
    if isinstance(value, dict) and name not in ("input_schema", "parameters"):  # schemas hold no values
        return {k: _field(k, v, known, name or within) for k, v in value.items()}
    return value


def path(text: str) -> str:
    """The path of a request, with the values of its query left out."""
    bare, mark, query = text.partition("?")
    parts = (part.partition("=") for part in query.split("&"))
    return bare + mark + "&".join(k + eq + (v if not eq or k in SHOWN else "…") for k, eq, v in parts)


def urls(text: str) -> str:
    """``text`` without the ``user:password@`` of the addresses in it."""
    return re.sub(r"(?<=://)[^\s/?#'\"]*@", "", text)
