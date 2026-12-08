# cachetap

[![CI](https://github.com/lu666by/cachetap/actions/workflows/ci.yml/badge.svg)](https://github.com/lu666by/cachetap/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/cachetap)](https://pypi.org/project/cachetap/)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Find out why your prompt cache missed, and what each miss cost.**

[中文说明](https://github.com/lu666by/cachetap/blob/main/README.zh-CN.md)

cachetap is a local proxy for the Claude API, the OpenAI API and OpenAI-compatible servers. It
records your agent's requests, replays each provider's caching rules over them, and explains every
request that read less from the cache than it could have: what changed in the prompt and where,
whether the entry had expired, whether the request was sent before the entry it needed was
readable, and how much money the miss cost.

```text
$ cachetap run -- python agent.py
#1    16:43:00  claude-sonnet-4-6  cold      read 0 · wrote 2,016 · new 0 · out 5  $0.0076
#2    16:43:00  claude-sonnet-4-6  hit       read 2,016 · wrote 51 · new 0 · out 5  $0.0009
#3    16:43:00  claude-sonnet-4-6  hit       read 2,067 · wrote 51 · new 0 · out 5  $0.0009
#4    16:43:00  claude-sonnet-4-6  MISS      read 0 · wrote 2,178 · new 0 · out 5  $0.0082  ≈$0.0073 lost
     the content changed in `system[0]` (compared with #3)
       - You are a meticulous research assistant working …
       + Current time: 2026-12-08T10:03:00Z.⏎You are a meticulous research assistant working …
     fix: The system prompt changed. Keep it static and send per-turn instructions as a message after the cached history.
#5    16:43:00  claude-sonnet-4-6  MISS      read 0 · wrote 2,229 · new 0 · out 5  $0.0084  ≈$0.0075 lost
     a timestamp changed in `system[0]`, character 29 (compared with #4)
       - Current time: 2026-12-08T10:03:00Z.⏎You are a meticulous research assistant wo…
       + Current time: 2026-12-08T10:04:00Z.⏎You are a meticulous research assistant wo…
     fix: Keep dates and times out of the cached prefix: put them in the newest message, after the last cache breakpoint.
...

model                        requests  prompt tokens  read from cache       cost       lost
claude-sonnet-4-6                   6         12,888            31.7%    $0.0347    $0.0225

Where the cache fell short (by money lost)
    $0.0152  a timestamp changed in `system[0]`                            2 × #5 #6
    $0.0073  the system prompt changed in `system[0]`                      1 × #4

Biggest fix: Keep dates and times out of the cached prefix: put them in the newest message, after the last cache breakpoint.
Run `cachetap explain 5` to see the change.
```

<sub>This run used the simulated Claude API from the test suite (`tests/fake_upstream.py`), so the token
counts are small. The [`demo` job in CI](https://github.com/lu666by/cachetap/blob/main/.github/workflows/ci.yml) runs a real model behind
cachetap on every push.</sub>

## On a real model

The `demo` job in CI serves SmolLM2-135M with [nanoserve](https://github.com/lu666by/nanoserve) on
a CPU runner, puts cachetap in front of it, and runs
[`examples/agent_loop.py`](https://github.com/lu666by/cachetap/blob/main/examples/agent_loop.py)
twice: with the current time in the system prompt, then with the time in the newest message. Six
turns each, from the first commit's run:

| Where the time goes | Prompt tokens read from the cache | Time to first token, turns 2–6 |
|---|---:|---:|
| System prompt | 1.6% | 3.35–3.96 s |
| Newest message | 82.5% | 0.22–0.24 s |

cachetap gave all five misses of the first run the same cause: a timestamp changed in
`messages[0].content`.

## Why

A cache read costs a tenth of the input price on most Claude models (less on some) and half or
less on OpenAI's, and it shortens the time to the first token. But caching fails silently. A date
in the system prompt, a dict serialized in a different key order, a tool list built from a set, a
fan-out of parallel requests, a pause longer than the TTL, a breakpoint more than 20 blocks behind
the new content: the request still succeeds, and the bill is just higher. The API tells you how
many tokens it read. It does not tell you why that number is lower than you expected.

cachetap answers that, per request, from the traffic itself. You don't change your code, opt in
to anything, or log payloads yourself.

## Install

Python 3.10 or later. The only dependency is aiohttp.

```bash
pipx install cachetap
# or: pip install cachetap
```

## Use

**Wrap a command.** `cachetap run` starts the proxy on a free port, points `ANTHROPIC_BASE_URL`
and `OPENAI_BASE_URL` at it for the command, prints a line per request, and prints a report when
the command exits:

```bash
cachetap run -- python agent.py
cachetap run -- npm test
cachetap run -- claude          # Claude Code reads ANTHROPIC_BASE_URL too
```

Anything that reads those variables works, which includes the official Anthropic and OpenAI SDKs
and the tools built on them. If the command already had a base URL set (a gateway, a local
server), cachetap forwards to it.

**Or run the proxy and point clients at it:**

```bash
cachetap proxy                                     # listens on 127.0.0.1:8787
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

Use `--anthropic-upstream` and `--openai-upstream` to forward somewhere other than
`api.anthropic.com` and `api.openai.com/v1`: a gateway, vLLM, llama.cpp, Ollama.

**Then read the recording** (`cachetap.db`, or `--db` / `$CACHETAP_DB`):

| Command | What you get |
|---|---|
| `cachetap report` | Hit rate, cost and money lost per model; misses grouped by cause, ranked by cost. `--since 2h`, `--model sonnet`, `--requests 20`, `--json` |
| `cachetap explain [ID ...]` | One request in detail: billed usage, what the rules expected, the diff against the request it should have reused, and a map of the prompt showing breakpoints, where the read ended and where the prefix broke. No ID: the latest miss |
| `cachetap html -o cache.html` | A self-contained HTML report with a per-request chart of read, written and uncached tokens |
| `cachetap report --fail-under 60` | Exits 1 when under 60% of prompt tokens were cache reads: a regression gate for CI |

## What it explains

Each miss gets one cause, the most expensive one that applies.

| Cause | What happened | Usual fix |
|---|---|---|
| `timestamp`, `uuid`, `id`, `number` | A value that changes per request sits in the cached prefix | Move it after the last breakpoint, into the newest message |
| `key_order`, `reordered` | The same JSON with keys or list items in another order | Serialize deterministically (`sort_keys=True`, sorted tool lists) |
| `tools_reordered`, `tool_added`, `tool_removed`, `tool_changed` | The tool list changed. Tools render first, so nothing after them can be read | Keep one tool set per conversation |
| `system`, `history_edited`, `edited`, `removed`, `structure` | The system prompt or earlier messages were edited, truncated or summarized | Append; edit only after the last breakpoint |
| `model`, `speed`, `tool_choice`, `images`, `thinking`, `format` | A parameter that is part of the cache key changed | Pin it for the conversation |
| `expired` | The entry outlived its TTL: 5 minutes or 1 hour from the start of the last request that wrote or read it | Keep requests within the TTL, or use the 1-hour TTL |
| `pending` | The request started before the request that writes the entry had started streaming its response | Wait for the first token of one request before fanning out |
| `lookback` | Every breakpoint is more than 20 positions past the entry the request should have found | Add a breakpoint inside long turns |
| `after_breakpoint` | Requests share a prefix but no breakpoint ends on it: the breakpoint sits on content that differs per request, such as a question after a shared document with automatic caching | Put a breakpoint at the end of the shared part; cachetap names the block |
| `no_cache_control` | A Claude request with no breakpoints at all | Add `cache_control` |
| `below_minimum` | The prefix is shorter than the model's minimum (512 to 4,096 tokens on Claude, 1,024 on OpenAI) | Nothing to fix |
| `provider` | The rules say the read should have happened and the provider did not serve it | Nothing in the request. cachetap adds what it knows: a different API key (caches are per workspace), routing on OpenAI |

The report also counts cache writes that no later request read. Writing costs 1.25× the input price
(2× for the 1-hour TTL), so an entry nobody reads is a surcharge; when most requests leave one, the
breakpoint sits after per-request content.

## How it works

cachetap keeps a model of each provider's cache, fed by the request stream:

- **Prompts are cut into segments** in the order the provider renders them (for Claude: tools,
  system, then messages, with parameters such as `tool_choice` and `thinking` where they sit in
  the cache key), and each prefix gets a chained hash. Finding the longest cached prefix is a
  binary search over hashes.
- **Each request is compared with the earlier request it should have reused.** That is not always
  the previous one: with sub-agents, retries and parallel calls in one recording, cachetap picks
  the most similar earlier prompt by bytes in shared segments, and notices when a more similar one
  belongs to another model.
- **The rules are replayed in event order.** A request's entries are created when it starts,
  become readable when its response starts streaming, and expire 5 minutes (or 1 hour) after the
  last request that used them started. Breakpoints, the 20-block lookback (a run of `tool_use`
  blocks counts as one position, as does a run of `tool_result` blocks), the 4-breakpoint limit,
  automatic caching and the per-model minimums follow the Claude API documentation; OpenAI's
  1,024-token minimum and 128-token steps follow OpenAI's.
- **The bill is the ground truth.** Token positions are estimated from bytes, then calibrated on
  each response's usage: the billed read and write ends anchor the estimate at the breakpoints
  they fall on. When the provider read less than the rules allow, cachetap says so, and its model
  of the cache follows the bill rather than its own prediction.
- **A miss costs the difference** between the request's real cost and its cost had it read
  everything it could have, priced with the model's input, cache-read and cache-write prices.

The proxy analyzes live and the report replays the recording through the same code in the same
order, so the two agree. The details, and what cachetap cannot see, are in
[docs/method.md](https://github.com/lu666by/cachetap/blob/main/docs/method.md).

## Supported

| Traffic | Caching rules applied |
|---|---|
| Claude Messages API, on `api.anthropic.com` or any gateway serving Claude models | Claude's: breakpoints, lookback, TTLs, per-model minimums |
| OpenAI Chat Completions and Responses, on `api.openai.com`, Azure OpenAI, or a gateway serving OpenAI models | OpenAI's: automatic, 1,024-token minimum, 128-token steps |
| Any other OpenAI-compatible server: vLLM, SGLang, llama.cpp, Ollama, DeepSeek, [nanoserve](https://github.com/lu666by/nanoserve) | Plain prefix caching |

`--rules anthropic|openai|auto` overrides the choice. Streaming and non-streaming responses, gzip,
tool use, images, thinking, and both TTLs are handled. OpenAI streams don't report
usage unless asked, so cachetap asks (`stream_options.include_usage`) and removes the extra chunk
before your client sees it; `--no-inject` turns that off. Everything else passes through byte for
byte.

## Privacy

Everything stays on your machine. The recording is a SQLite file holding the request and response
bodies (compressed), because explaining a miss needs the text. API keys are never stored: only the
first 8 hex digits of their SHA-256, to tell keys apart. The proxy listens on 127.0.0.1 unless you
pass `--host`. Keep `cachetap.db*` out of version control, and don't share a recording you would
not share the prompts of.

## Limits

- Token positions inside a prompt are estimates: exact at the points the bill pins down, scaled
  from bytes in between. Causes are reliable; token counts in the explanation are approximate.
- The rules are modeled from the providers' public documentation. Where a provider does something
  undocumented, cachetap reports it as `provider` instead of guessing.
- Thinking configuration is placed after the system prompt. Some Claude models render it before
  tools and system, so on those a thinking change can show as `provider`.
- Built-in prices cover current Claude and OpenAI models. Pass `--prices prices.json` for others;
  a model without a price is reported in tokens.
- Not covered yet: the Batch APIs, the OpenAI Realtime API, Gemini, and the native Bedrock and
  Vertex AI endpoints.

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check . && mypy src
```

The tests run agent loops through the proxy against a fake upstream (`tests/fake_upstream.py`)
that implements the Claude and OpenAI caching rules on its own, with its own token counts, so
cachetap's analysis is checked against an independent implementation rather than against itself.
They cover the causes above, live analysis against replay, streams passing through unchanged, and
credentials never reaching the recording.

## License

MIT
