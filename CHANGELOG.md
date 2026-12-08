# Changelog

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
