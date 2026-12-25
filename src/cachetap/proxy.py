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

Each side notices what happens to the other: when an upstream breaks off in
the middle of an answer, so does the answer to the client, and when a client
goes away, its request upstream is closed.  The recording comes second: it is
written on the side, and requests go out whether or not it can be written.
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import ipaddress
import json
import sqlite3
import sys
import time
import traceback
import zlib
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar, TCPConnector, web
from multidict import CIMultiDict
from yarl import URL

from . import redact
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
    "expect",  # answered here: the whole body has arrived before it is forwarded
}
ANTHROPIC = "https://api.anthropic.com"
OPENAI = "https://api.openai.com/v1"
CODEX = "https://chatgpt.com/backend-api/codex"  # where Codex sends its requests when it uses a ChatGPT plan
EARLIER = 50  # requests of the last day that a new proxy takes in from the recording
DAY = 24 * 3600.0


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
        if encoding in ("gzip", "x-gzip"):
            return gzip.decompress(body)
        if encoding == "deflate":
            return zlib.decompress(body)
    except (OSError, EOFError, zlib.error):
        pass
    return body


def _object(body: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(body)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def outgoing_proxy(url: str) -> str | None:
    """The proxy the environment (``HTTPS_PROXY``, ``ALL_PROXY``, ``NO_PROXY``) or, without one, the
    system settings name for ``url``, as Python's HTTP clients read them. Never one for this machine."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    with contextlib.suppress(ValueError):
        if ipaddress.ip_address(host).is_loopback:
            return None
    if host == "localhost" or host.endswith(".localhost") or proxy_bypass(host):
        return None
    proxies = getproxies()
    proxy = proxies.get(parts.scheme) or proxies.get("all")
    if not proxy:
        return None
    return proxy if "://" in proxy else f"http://{proxy}"


class ClientGone(Exception):
    """The client closed its connection before it had the whole answer."""


@contextlib.contextmanager
def _to_client() -> Iterator[None]:
    """Tell a broken connection to the client from a broken one to the upstream."""
    try:
        yield
    except ConnectionError as exc:
        raise ClientGone from exc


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
        self.analyzer = analyzer or Analyzer(live=True, load=store.body)
        self.anthropic = anthropic.rstrip("/")
        self.openai = openai.rstrip("/")
        self.inject_usage = inject_usage
        self.on_finding = on_finding
        self.clock = Ticks(clock)
        self.no_inject: set[str] = set()  # upstreams that refused stream_options
        self.recorded: set[int] = set()  # the requests this proxy wrote to the recording
        self.session: ClientSession | None = None
        self.runner: web.AppRunner | None = None
        self.port = 0
        self._saving: set[asyncio.Future[None]] = set()
        self._proxies: dict[str, tuple[float, str | None]] = {}  # upstream -> when looked up, its proxy
        self._stopping = False

    # -- lifecycle ----------------------------------------------------------

    async def start(self, host: str = "127.0.0.1", port: int = 8787) -> int:
        self._safely(self._catch_up)
        self.session = ClientSession(
            connector=TCPConnector(limit=0),  # the client decides how many requests run at once
            timeout=ClientTimeout(total=None, sock_connect=30, sock_read=None),
            cookie_jar=DummyCookieJar(),  # one client's cookies are not another's
            skip_auto_headers=("Accept", "Content-Type", "User-Agent"),
            auto_decompress=True,
        )
        app = web.Application(client_max_size=1024**3)
        app.router.add_route("*", "/{tail:.*}", self.handle)
        self.runner = web.AppRunner(
            app,
            access_log=None,
            handle_signals=False,
            shutdown_timeout=2.0,
            auto_decompress=False,  # a compressed request is forwarded compressed
            handler_cancellation=True,  # when the client goes away, stop its request upstream
        )
        try:
            await self.runner.setup()
            await web.TCPSite(self.runner, host, port).start()
        except OSError:
            await self.stop()
            raise
        self.port = int(self.runner.addresses[0][1])
        return self.port

    def _catch_up(self) -> None:
        """Take in the end of the recording: what an earlier run has cached can still be read, and the next
        request may go on from its last one."""
        day = self.store.records(since=self.clock() - DAY, bodies=False)
        self.analyzer.replay(deque(day, maxlen=EARLIER), self.store.body)

    async def stop(self) -> None:
        self._stopping = True
        if self.runner is not None:
            await self.runner.cleanup()
        await asyncio.gather(*self._saving)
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
            or bare.startswith(("/v1/messages/", "/api/"))  # /api/hello: Claude Code warms up its connection
        )
        if to_anthropic:
            base = self.anthropic
            if base.endswith("/v1") and path.startswith("/v1/"):
                path = path[3:]
        else:
            on_plan = "chatgpt-account-id" in request.headers and self.openai == OPENAI
            base = CODEX if on_plan else self.openai
            if path.startswith("/v1/") or path == "/v1" or path.startswith("/v1?"):
                path = path[3:]
        return base, base + path

    async def _proxy_for(self, base: str) -> str | None:
        """The way out to an upstream, looked up again every half minute: system settings change."""
        now = time.monotonic()
        looked, proxy = self._proxies.get(base, (-1e9, None))
        if now - looked > 30:
            proxy = await asyncio.to_thread(outgoing_proxy, base)
            self._proxies[base] = (now, proxy)
        return proxy

    # -- the handler ----------------------------------------------------------

    async def handle(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        if request.headers.get("upgrade", "").lower() == "websocket":
            # Told this, Codex sends the same requests over HTTP, where they can be recorded.
            return web.Response(status=426, text="cachetap records HTTP requests, not WebSockets")
        body = await request.read()
        base, url = self.route(request)
        api = detect_api(request.path) if request.method == "POST" else "other"
        secrets = redact.secrets(request.headers, request.query_string)
        rec = Record(
            id=await self._number(),
            started=0.0,  # set when the request leaves for the upstream
            method=request.method,
            path=redact.path(request.path_qs),
            upstream=redact.urls(base),
            api=api,
            key=key_id(
                request.headers.get("x-api-key")
                or request.headers.get("authorization")
                or request.headers.get("api-key")
            ),
        )
        payload = seen = None  # what the client says, and what of it cachetap looks at and keeps
        if api != "other":  # nothing else is analyzed, so nothing else is kept
            raw = _decoded(body, request.headers.get("content-encoding", "").lower())
            payload = _object(raw)
            seen = payload and redact.body(payload, secrets)
            rec.request = redact.scrub(raw if seen is payload else json.dumps(seen).encode(), secrets)
            seen = payload if rec.request == raw else _object(rec.request)
        if payload is not None:
            rec.model = str(payload.get("model") or "")
            rec.stream = payload.get("stream") is True
        headers = CIMultiDict(
            (k, v)
            for k, v in request.headers.items()
            if k.lower() not in HOP_BY_HOP and k.lower() != "accept-encoding"
        )
        headers["Accept-Encoding"] = "gzip, deflate"
        asking = self._asking_for_usage(rec, payload)
        rec.injected = asking is not None
        proxy = await self._proxy_for(base)
        rec.started = self.clock()
        if rec.id:
            self._safely(self.analyzer.begin, rec, seen)
        response: web.StreamResponse | None = None
        tap = StreamTap(api, streaming=rec.stream, strip_usage=rec.injected)
        try:
            if proxy is not None and not proxy.startswith(("http://", "https://")):
                raise ClientError(
                    f"the way to {base} is set to {proxy}, and cachetap can only use an HTTP proxy; "
                    "set HTTPS_PROXY to one"
                )
            for data in (body,) if asking is None else (asking, body):
                sent = headers.copy()
                if data is asking:
                    sent.popall("Content-Encoding", None)
                async with self.session.request(
                    request.method,
                    URL(url, encoded=True),
                    headers=sent,
                    data=data or None,
                    proxy=proxy,
                    allow_redirects=False,
                ) as upstream:
                    if data is asking and upstream.status in (400, 422):
                        early = await upstream.read()
                        if b"stream_options" in early or b"include_usage" in early:
                            self.no_inject.add(rec.upstream)
                            rec.injected = False
                            tap = StreamTap(api, streaming=rec.stream)
                            continue
                        response = await self._begin_response(request, upstream, rec, tap)
                        await self._send(response, tap, early)
                        break
                    response = await self._begin_response(request, upstream, rec, tap)
                    async for chunk in upstream.content.iter_any():
                        await self._send(response, tap, chunk)
                    break
            assert response is not None
            with _to_client():
                rest = tap.flush()
                if rest:
                    await response.write(rest)
                await response.write_eof()
        except asyncio.CancelledError:
            rec.error = "cachetap stopped" if self._stopping else "the client disconnected"
            raise
        except ClientGone:
            rec.error = "the client disconnected"
        except (ClientError, asyncio.TimeoutError, OSError) as exc:
            rec.error = redact.urls(f"upstream: {type(exc).__name__}: {exc}")
            if response is not None and request.transport is not None:
                # Part of the answer is out. End the connection without the final chunk, which is how
                # a client tells an answer that broke off from one that is complete.
                request.transport.close()
        finally:
            rec.first_token = tap.first_token
            rec.response = redact.scrub(bytes(tap.raw), secrets) if api != "other" else b""
            rec.finished = self.clock()
            if rec.id:
                self._record(rec)
        if response is None:
            error = {"type": "cachetap_upstream_error", "message": rec.error}
            response = web.json_response({"type": "error", "error": error}, status=502)
        return response

    def _asking_for_usage(self, rec: Record, payload: dict[str, Any] | None) -> bytes | None:
        """The request with ``stream_options.include_usage`` set, when it needs that to report usage."""
        if not self.inject_usage or rec.api != "openai-chat" or not rec.stream or payload is None:
            return None
        options = payload.get("stream_options")
        options = options if isinstance(options, dict) else {}
        if options.get("include_usage") or rec.upstream in self.no_inject:
            return None
        patched = {**payload, "stream_options": {**options, "include_usage": True}}
        return json.dumps(patched).encode()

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
        if rec.id:
            self._safely(self.analyzer.first_byte, rec)
        response = web.StreamResponse(status=upstream.status, reason=upstream.reason)
        for k, v in upstream.headers.items():
            if k.lower() not in HOP_BY_HOP and k.lower() != "content-encoding":
                response.headers.add(k, v)
        with _to_client():
            await response.prepare(request)
        return response

    async def _send(self, response: web.StreamResponse, tap: StreamTap, chunk: bytes) -> None:
        out = tap.feed(chunk, self.clock())
        if out:
            with _to_client():
                await response.write(out)

    # -- the recording ----------------------------------------------------------

    async def _number(self) -> int:
        """The request's number, or 0 when the recording cannot be written: the request goes out anyway."""
        try:
            return await asyncio.wait_for(asyncio.to_thread(self.store.next_id), 3)
        except (sqlite3.Error, asyncio.TimeoutError) as exc:
            print(
                f"cachetap: cannot write to {self.store.path} ({exc or 'locked'}); "
                "the request is forwarded but not recorded",
                file=sys.stderr,
            )
            return 0

    def _record(self, rec: Record) -> None:
        """Analyze the finished request now and store it on the side, so that no other stream waits."""
        finding = self._safely(self.analyzer.finish, rec)
        if finding is not None and self.on_finding is not None:
            self._safely(self.on_finding, rec, finding)
        saving = asyncio.ensure_future(asyncio.to_thread(self._save, rec))
        self._saving.add(saving)
        saving.add_done_callback(self._saving.discard)

    def _save(self, rec: Record) -> None:
        try:
            self.store.save(rec)
            self.recorded.add(rec.id)
        except Exception as exc:  # never take the proxy down over the recording
            print(
                f"cachetap: request #{rec.id} was forwarded but could not be recorded: {exc}",
                file=sys.stderr,
            )

    @staticmethod
    def _safely(fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except Exception:
            print("cachetap: analysis failed; the request was still forwarded and recorded", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return None
