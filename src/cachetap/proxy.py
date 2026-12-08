"""A local reverse proxy that forwards LLM API traffic as-is and records it.

Point a client at it the way you would point it at the provider:
``ANTHROPIC_BASE_URL=http://127.0.0.1:8787`` and
``OPENAI_BASE_URL=http://127.0.0.1:8787/v1``.  Requests carrying an
``anthropic-version`` header (every Anthropic SDK sends one) or aimed at
``/v1/messages`` go to the Anthropic upstream; everything else goes to the
OpenAI upstream, whose base URL stands in for the client's ``/v1``.

Bodies are forwarded byte for byte and responses streamed back chunk by
chunk.  The one change cachetap makes, unless told not to, is to ask OpenAI
streams for usage (``stream_options.include_usage``) when the client did not,
and to drop that extra chunk before it reaches the client.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import sys
import time
import traceback
import zlib
from collections.abc import Callable
from typing import Any

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from multidict import CIMultiDict

from .analyze import Analyzer, Finding
from .store import Record, Store, key_id
from .usage import StreamTap

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}
ANTHROPIC = "https://api.anthropic.com"
OPENAI = "https://api.openai.com/v1"


def detect_api(path: str) -> str:
    path = path.split("?", 1)[0].rstrip("/")
    if path.endswith("/messages") and "/threads/" not in path:
        return "anthropic"
    if path.endswith("/chat/completions"):
        return "openai-chat"
    if path.endswith("/responses"):
        return "openai-responses"
    return "other"


def _decoded(body: bytes, encoding: str) -> bytes:
    try:
        if encoding == "gzip":
            return gzip.decompress(body)
        if encoding == "deflate":
            return zlib.decompress(body)
    except (OSError, zlib.error):
        pass
    return body


class Ticks:
    """Wall-clock time that never repeats or runs backwards.

    The analysis orders a recording's events by their timestamps, and the proxy takes each
    timestamp right before it hands the event to the live analyzer, so timestamps that never tie
    make the report replay exactly what the live lines saw. ``time.time()`` alone ties often: on
    Windows before Python 3.13 it moves in 15.6 ms steps.
    """

    def __init__(self, clock: Callable[[], float]) -> None:
        self.clock = clock
        self.last = 0.0

    def __call__(self) -> float:
        self.last = max(self.clock(), self.last + 1e-6)
        return self.last


class Proxy:
    def __init__(
        self,
        store: Store,
        analyzer: Analyzer | None = None,
        anthropic: str = ANTHROPIC,
        openai: str = OPENAI,
        inject_usage: bool = True,
        on_finding: Callable[[Record, Finding], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.analyzer = analyzer or Analyzer()
        self.anthropic = anthropic.rstrip("/")
        self.openai = openai.rstrip("/")
        self.inject_usage = inject_usage
        self.on_finding = on_finding
        self.clock = Ticks(clock)
        self.no_inject: set[str] = set()  # upstreams that refused stream_options
        self.session: ClientSession | None = None
        self.runner: web.AppRunner | None = None
        self.port = 0

    # -- lifecycle ----------------------------------------------------------

    async def start(self, host: str = "127.0.0.1", port: int = 8787) -> int:
        timeout = ClientTimeout(total=None, sock_connect=30, sock_read=None)
        self.session = ClientSession(timeout=timeout, auto_decompress=True)
        app = web.Application(client_max_size=1024**3)
        app.router.add_route("*", "/{tail:.*}", self.handle)
        self.runner = web.AppRunner(app, access_log=None, handle_signals=False)
        await self.runner.setup()
        site = web.TCPSite(self.runner, host, port)
        await site.start()
        self.port = int(self.runner.addresses[0][1])
        return self.port

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
        if self.session is not None:
            await self.session.close()

    # -- routing ------------------------------------------------------------

    def route(self, request: web.Request) -> tuple[str, str]:
        """``(upstream base, target URL)`` for a request."""
        path = request.raw_path
        bare = request.path
        to_anthropic = (
            "anthropic-version" in request.headers
            or bare == "/v1/messages"
            or bare.startswith("/v1/messages/")
        )
        if to_anthropic:
            base = self.anthropic
            if base.endswith("/v1") and path.startswith("/v1/"):
                path = path[3:]
        else:
            base = self.openai
            if path.startswith("/v1/") or path == "/v1" or path.startswith("/v1?"):
                path = path[3:]
        return base, base + path

    # -- the handler ----------------------------------------------------------

    async def handle(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        body = await request.read()
        base, url = self.route(request)
        api = detect_api(request.path)
        rec = Record(
            id=self.store.next_id(),
            started=0.0,  # set when the request leaves for the upstream
            method=request.method,
            path=request.path_qs,
            upstream=base,
            api=api,
            key=key_id(
                request.headers.get("x-api-key")
                or request.headers.get("authorization")
                or request.headers.get("api-key")
            ),
            request=_decoded(body, request.headers.get("content-encoding", "").lower()),
        )
        payload = None
        if api != "other":
            try:
                payload = json.loads(rec.request)
            except ValueError:
                payload = None
        if isinstance(payload, dict):
            rec.model = str(payload.get("model") or "")
            rec.stream = payload.get("stream") is True
        headers = CIMultiDict(
            (k, v)
            for k, v in request.headers.items()
            if k.lower() not in HOP_BY_HOP and k.lower() != "accept-encoding"
        )
        headers["Accept-Encoding"] = "gzip, deflate"
        data = body
        if (
            self.inject_usage
            and api == "openai-chat"
            and rec.stream
            and base not in self.no_inject
            and isinstance(payload, dict)
            and not (
                isinstance(payload.get("stream_options"), dict)
                and payload["stream_options"].get("include_usage")
            )
        ):
            patched = dict(payload)
            patched["stream_options"] = {**(payload.get("stream_options") or {}), "include_usage": True}
            data = json.dumps(patched, ensure_ascii=False).encode()
            headers.pop("Content-Encoding", None)
            rec.injected = True
        rec.started = self.clock()
        self._safely(self.analyzer.begin, rec)
        response: web.StreamResponse | None = None
        tap = StreamTap(api, streaming=rec.stream, strip_usage=rec.injected)
        try:
            for attempt in range(2):
                async with self.session.request(
                    request.method, url, headers=headers, data=data, allow_redirects=False
                ) as upstream:
                    if rec.injected and attempt == 0 and upstream.status in (400, 422):
                        early = await upstream.read()
                        if b"stream_options" in early or b"include_usage" in early:
                            self.no_inject.add(base)
                            data, rec.injected = body, False
                            tap = StreamTap(api, streaming=rec.stream, strip_usage=False)
                            continue
                        response = await self._begin_response(request, upstream, rec, tap)
                        await self._send(response, tap, early, rec)
                        break
                    response = await self._begin_response(request, upstream, rec, tap)
                    async for chunk in upstream.content.iter_any():
                        await self._send(response, tap, chunk, rec)
                    break
            if response is not None:
                rest = tap.flush()
                if rest:
                    await response.write(rest)
                await response.write_eof()
        except (ClientError, asyncio.TimeoutError, OSError) as exc:
            if isinstance(exc, ConnectionResetError) and response is not None:
                rec.error = rec.error or "the client disconnected"
            else:
                rec.error = f"upstream: {type(exc).__name__}: {exc}"
                if response is None:
                    response = web.json_response(
                        {"error": {"type": "cachetap_upstream_error", "message": rec.error}}, status=502
                    )
        finally:
            rec.finished = self.clock()
            rec.first_token = tap.first_token
            rec.response = bytes(tap.raw)
            self._record(rec)
        assert response is not None
        return response

    async def _begin_response(
        self, request: web.Request, upstream: Any, rec: Record, tap: StreamTap
    ) -> web.StreamResponse:
        rec.status = upstream.status
        rec.first_byte = self.clock()
        rec.content_type = upstream.headers.get("Content-Type", "")
        if "event-stream" in rec.content_type:
            rec.stream = True
            tap.streaming = True
            tap.strip_usage = rec.injected
        elif rec.stream:  # asked to stream, got a plain body (an error, usually)
            tap.streaming = False
            tap.strip_usage = False
        self._safely(self.analyzer.first_byte, rec)
        response = web.StreamResponse(status=upstream.status, reason=upstream.reason)
        for k, v in upstream.headers.items():
            if k.lower() not in HOP_BY_HOP and k.lower() != "content-encoding":
                response.headers.add(k, v)
        await response.prepare(request)
        return response

    async def _send(self, response: web.StreamResponse, tap: StreamTap, chunk: bytes, rec: Record) -> None:
        out = tap.feed(chunk, self.clock())
        if not out:
            return
        try:
            await response.write(out)
        except ConnectionResetError:
            rec.error = "the client disconnected"
            raise

    def _record(self, rec: Record) -> None:
        try:
            self.store.save(rec)
        except Exception:  # never take the proxy down over the recording
            traceback.print_exc(file=sys.stderr)
        finding = self._safely(self.analyzer.finish, rec)
        if finding is not None and self.on_finding is not None:
            self._safely(self.on_finding, rec, finding)

    @staticmethod
    def _safely(fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except Exception:
            print("cachetap: analysis failed; the request was still forwarded and recorded", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return None
