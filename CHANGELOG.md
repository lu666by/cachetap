# Changelog

## 0.2.0

cachetap now calculates what to change and what that saves, goes by today's caching rules (GPT-5.6's
among them), explains the requests that the newest models refuse, and works with Codex. A long list of
wrong verdicts is gone, and so are credentials that could end up in a recording.

### Added

* **`cachetap plan`**: what to change so that the same requests cost less, and how much less. It takes
  text that varies out of the way, sends tools and JSON in one order, splits off what repeats, and tries
  breakpoints and lifetimes, by replaying the recorded requests with each change. Before that it replays
  them as they were and compares the result with the bill. `report` ends with the sum, the HTML page has
  all of it, `--json` gives it to a script.
* **`cachetap demo`**: a made-up session, recorded, explained and planned, in five seconds and without a
  key.
* **Refused and dropped thinking.** What changed when the API answers "The block is bound to a different
  conversation" (Claude Opus 5.6 and others), and which earlier reasoning GPT-6.2 and later left out of
  a request. New causes `bound` and `withheld`.
* **Codex.** `cachetap run -- codex` gives it the address in the way it reads it, answers its WebSocket
  requests so that it goes on over HTTP, and knows the address of ChatGPT plans.
* **Claude Code.** For its requests, the advice is about its settings, since its user cannot change the
  requests. While it or Codex draws on the whole terminal, `run` prints no lines into the picture.
* The caching rules of GPT-5.6 and later: implicit and explicit breakpoints, 30-minute and 12-hour
  lifetimes, writes that are billed, a cache for each `prompt_cache_key`, `instructions` read after
  the input from GPT-6.2 on. New causes: `unmarked`, `longer_ttl`, `no_breakpoint`, `cache_key`,
  `settings`.
* New causes elsewhere: `inside_block` (with the place to split the block), `truncated` for dropped
  messages, `compaction`, `context_editing`, `thinking_dropped`, and `attribution` for Claude Code's
  billing line behind a gateway. The fix for `expired` depends on the lifetime of the entry.
* System messages for one turn (`clear_at`) and tools added in the middle of a conversation
  (`additional_tools`) are read the way the API reads them.
* OpenAI's cache diagnostics are shown by `explain`, as Claude's were.
* `--model` finds the model that answered as well, in any case.
* A new proxy goes on from the end of the recording: the first request after a restart is no longer
  "cold" when an earlier run has filled the cache.
* A page with [all causes](docs/causes.md), type information for users of the package (`py.typed`), and
  two scripts in `benchmarks/` that check the plan. CI sends what the plan proposes to a real server and
  compares.

### Fixed: credentials

Credentials in headers were never recorded. These could be, and are taken out now: keys in the address of
a request (`?key=…`), passwords in the address of a server or a proxy, tokens for MCP servers and other
keys in the body, and all of them where a response or an error message repeats them. What 0.1.0 recorded
is cleaned when it is read, but it is still in the file: delete recordings that you do not need. New ones
can be read by their owner only (Linux, macOS).

### Fixed: verdicts

* Servers that do not report cached tokens, which is how vLLM and SGLang start by default, had
  every request but the first called a miss of the provider's. Such requests are marked `skipped`,
  with the option that turns the reporting on; changes in the prompt are still found.
* So were requests that missed nothing: a server's read that ended with its last whole block of
  tokens, server tools that ran the model several times, the answer of a fallback model after a
  refusal, and Claude models behind an alias, which went by the rules for unknown servers.
* And misses with a cause in the request: the thinking of earlier turns, which older Claude models
  drop; a compacted history; context editing; a 5-minute entry before a 1-hour breakpoint; and an
  entry exactly 20 blocks back. Claude checks 20 blocks, the breakpoint's own included, so 19 is the
  farthest.
* Several agents in one recording were taken for one: what the second one did differently was "a change
  in the system prompt" of the first. A request is now compared within its own conversation or with
  another question to the same agent, and a model switch needs a conversation that was switched. That
  goes for the subagents of Claude Code, too.
* A new conversation with the system prompt of an earlier one was `cold`, or "an earlier message
  changed". It lacks a breakpoint at the end of what the two share (`after_breakpoint`), and cachetap
  names the block. Once the entry would have expired, it is not the breakpoint's fault any more.
* Parallel requests with the breakpoint in the right place were told to put one there. They were
  sent too early (`pending`).
* A block with two values that change, a clock and a counter, say, was "edited". The first one is
  where the prefix breaks, and it is named.
* A changed system message in OpenAI's format was "an earlier message changed".
* Deferred tools and the tokens for MCP servers are not part of the prompt, and a setting spelled out at
  its default is no change.
* Failed requests left cache entries behind, refreshed others, and were compared with.
* An automatic breakpoint was added to requests that had four already.

### Fixed: costs

* Streams report a write to the 5-minute and the 1-hour cache as one number at the end. The split
  from the start of the stream was lost, and all of it priced as 5-minute writes.
* Prices for the Claude and OpenAI models that had none, writes on GPT-5.6 and later, flex, priority
  and ultrafast processing, US-only inference, and refusals that are not billed.
* `--prices` ignored prices of 0 and names with an organization (`Qwen/Qwen3-8B`). Mistakes in the
  file are explained.
* The HTML report showed `$0.0000` for models without a price.

### Fixed: the proxy

* Compressed request bodies were unpacked and sent on with the old headers, so the upstream could
  not read them. They are passed on as they are.
* When the upstream broke off in the middle of a response, the client saw a complete one. It sees
  the break now, and can retry.
* A client that went away left its request running, and being billed.
* `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY` and the system's proxy settings are used for upstreams, and
  a command under `cachetap run` does not look for cachetap behind them.
* Cookies of one client were sent along with requests of the others, and headers were added that
  the client had not sent.
* Two proxies recording to one file overwrote each other's requests.
* Streams with CRLF line ends keep them when the usage chunk is taken out.
* `cachetap run`: Ctrl+C is left to the command, SIGTERM is passed on, and the exit code is the
  command's (128 + the signal if one ended it). A command that never called the API gets a hint, and
  a port in use, or a command that cannot be started, a message instead of a traceback.
* On Windows, a client that closed its connection early left a traceback of asyncio's in the terminal.

### Fixed: reports

* `report`, `explain` and `html` no longer write to the file they read, and say so when it is not a
  recording. `cachetap report | head` ends quietly.
* After one request that no API would take (a text where an object belongs, half of an emoji), `report` and
  `explain` failed for the whole recording.
* `report` and `html` work when every request failed, and `--fail-under` fails when there is nothing to
  judge.
* The HTML page fits narrow screens, scrolls charts of long sessions, and names what each miss cost.
* Advice is printed once for each cause, and wrapped to the width of the terminal.

### Changed

* Memory grows with the conversation, no longer with every request that repeats it: 146 MB became 2 MB for
  a session of 300 requests, and analyzing it takes a quarter less time. The proxy records on a thread of
  its own.
* `--json`: `read_share` is null when the server does not say what it read. Requests have two more
  fields, `read` and `silent`. `--fail-under` exits with 1 in that case.
* Recordings of 0.1.0 can be read, and added to.

## 0.1.0

First release.

### Added

* `cachetap proxy` and `cachetap run`: a local proxy for the Claude Messages API, OpenAI Chat
  Completions and Responses, and OpenAI-compatible servers. It records traffic to SQLite, prints a
  line per request, and passes responses through byte for byte. API keys are never stored.
* The caching rules, replayed event by event: Claude's breakpoints, automatic caching, 20-position
  lookback, 5-minute and 1-hour TTLs, readability at the first streamed byte, and per-model
  minimums; OpenAI's 1,024-token minimum and 128-token steps; plain prefix caching for other
  servers. The rules are chosen by upstream host and model name, so Claude and OpenAI models
  behind a gateway get their provider's rules.
* Causes for every miss: changes in the prompt (timestamps, IDs, numbers, key order, reordered
  items, tools, parameters, system prompt, history), expiry, parallel requests, lookback,
  breakpoints placed after per-request content, missing `cache_control`, prompts below the
  minimum, model switches, and misses the rules do not explain. Each comes with the money lost and
  a fix.
* `cachetap report` (`--since`, `--model`, `--requests`, `--json`, `--fail-under` for CI),
  `cachetap explain` with a diff and a map of the prompt, and `cachetap html`.
* Usage for OpenAI streams that don't ask for it, added on the way out and removed on the way back,
  with a fallback for servers that refuse `stream_options`.
* Built-in prices for current Claude and OpenAI models, long-context tiers and fast mode;
  `--prices` for others.
* `examples/agent_loop.py`: the same agent loop with the time in the system prompt and in the
  newest message.
