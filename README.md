<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/banner-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/banner-light.png" width="846" alt="cachetap: find the line that broke your prompt cache, and what it cost">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/lu666by/cachetap/actions/workflows/ci.yml"><img src="https://github.com/lu666by/cachetap/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/cachetap/"><img src="https://img.shields.io/pypi/v/cachetap" alt="PyPI"></a>
  <a href="https://pypi.org/project/cachetap/"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-blue" alt="Python 3.10 to 3.13"></a>
  <a href="https://github.com/lu666by/cachetap/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

<p align="center"><b>English</b> · <a href="https://github.com/lu666by/cachetap/blob/main/README.zh-CN.md">简体中文</a></p>

Prompt caching fails silently. A clock in the system prompt, a tool list in another order, a break of six
minutes: the request still succeeds, the answer is still right, and the same prompt costs **25 times as
much**: $5.00 instead of $0.20 per million tokens on
[Claude Opus 5.6](https://platform.claude.com/docs/en/about-claude/pricing), $10.00 instead of $0.40 on
[GPT-6.3 Astra](https://developers.openai.com/api/docs/pricing). The bill says how many tokens came from
the cache. It does not say why it was not more.

**cachetap shows you the line that broke the cache, what that cost, and the cheapest way to fix it.** It is
a proxy on your own computer, for the Claude API, the OpenAI API and OpenAI-compatible servers. Your code
stays as it is, and nothing is sent anywhere but where it was going anyway.

```bash
uvx cachetap demo               # see it work: needs no key, takes five seconds
uvx cachetap run -- claude      # or: codex, python agent.py, npm test ...
```

You can also [**read a sample report in your browser**](https://lu666by.github.io/cachetap/), with nothing to install.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/run-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/run-light.png" width="846" alt="Terminal output of the demo, one line per request. Request 6 is a miss that cost 9 cents: a timestamp changed in the system prompt, with the old and the new text below it and how to fix it. Request 12 is a miss that cost 20 cents: the cache entry had expired after a break of 12 minutes.">
  </picture>
  <br>
  <sub>The demo, shortened. The agent and the API it talks to are made up, cachetap is the real one. It leaves the
  recording <code>cachetap-demo.db</code>, so that you can try the other commands on it.</sub>
</p>

## What it tells you

**Which text changed.** cachetap keeps your requests, so it can put the old and the new version of the
prompt side by side, with the price of the miss and the place where the cache stopped:

```text
$ cachetap explain 6 --db cachetap-demo.db
…
usage    read 0 · wrote 18,313 · uncached 0 · output 26
cost     $0.1151   ≈$0.0853 lost to the cause below
cache    expected to read ≈0 · could have read ≈14,829 · read 0

MISS: a timestamp changed in `system[0]`, character 89 (compared with #5)
  - …ode of a web shop.⏎Current time: 2026-12-24 22:20⏎⏎Cart: amounts are kept in …
  + …ode of a web shop.⏎Current time: 2026-12-24 22:21⏎⏎Cart: amounts are kept in …
  …
prompt, in the order the cache sees it (≈18,313 tokens):
       197  tools[0..3]
       872  system[0]                system     ✗ differs from #5 here
        32  messages[0]              user
        24  messages[1]              assistant
            …
     3,462  messages[10]             user       ◆ breakpoint 5m
```

**What to change, and what that will save.** `cachetap plan` edits the recorded requests and replays them by
the provider's rules: without the clock, with the tools in one order, with other breakpoints, with a
lifetime of five minutes or of an hour. It picks the cheapest version and tells you how to get there. Before
that, it replays the requests as they were and compares the result with your real bill, so you see how far to
trust it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/plan-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/plan-light.png" width="846" alt="Output of cachetap plan for the demo. As it was, the prompts cost 96 cents, by the rules and by the bill. Taking the time out of the system prompt saves 41%, keeping the cache entries for an hour another 5%. Below it, what to change in the requests.">
  </picture>
</p>

**Why, when nothing in the prompt changed.** An entry that expired, a parallel request that came too early,
an entry 20 blocks or more before the breakpoint, a provider that did not keep to its own rules:
[more than 40 causes](https://github.com/lu666by/cachetap/blob/main/docs/causes.md), each with its price and
what to do about it.

**Why the API says "The block is bound to a different conversation".** The newest models do not just charge
more for such a change. Claude Opus 5.6, Sonnet 5.6 and Fable 5.2
[refuse a request](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation)
if something before their earlier thinking is no longer the same, and GPT-6.2 and later
[leave out their earlier reasoning](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged)
without an error. cachetap shows what has changed since that thinking was written, and which reasoning was
left out.

**The same on one page.** `cachetap html` makes a file that you can send to a colleague:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/report-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/report-light.png" width="846" alt="The page for the demo: 13 requests, 49.1% read from the cache, cost 97 cents, 59 of them lost to four misses. A chart shows for each request what was read from the cache and what was written to it, with the price of each miss. A table lists the two causes and how to fix them.">
  </picture>
</p>

**Whether it stays fixed.** `cachetap report --fail-under 60` fails in CI when less than 60% of the prompt
tokens came from the cache, so that the next clock in the system prompt does not reach production.

## Quick start

```bash
pipx install cachetap        # or: uv tool install cachetap, pip install cachetap
```

**Wrap a command.** `cachetap run` starts the proxy, points this one command at it, prints a line per
request, and a report at the end:

```bash
cachetap run -- python agent.py     # anything built on the Anthropic or OpenAI SDK
cachetap run -- claude              # Claude Code
cachetap run -- codex               # Codex
```

Claude Code and Codex draw on the whole terminal, so with them only the report is printed, when you leave
them.

**Or keep the proxy running** and point your programs at it:

```bash
cachetap proxy                      # listens on 127.0.0.1:8787
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

If you use a gateway or a server of your own, name it with `--anthropic-upstream` or `--openai-upstream`. In
PowerShell, the variables are set with `$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8787"`.

**Then ask the recording**, `cachetap.db`:

| command | answers |
|---|---|
| `cachetap report` | How much was read from the cache, what did it cost, what was lost, and why? |
| `cachetap explain [ID]` | What happened to this request? Without an ID: to the latest miss |
| `cachetap plan` | What should I change, and what will it save? |
| `cachetap html -o cache.html` | The same as a page |

`--json` gives the first and the third to a script, `--since 2h` and `--model opus` select requests. In the
plan's JSON, `error` says how far the provider's rules are from your real bill: at 0.05 they give 5% more. A
script can look at that before it trusts the savings.

## What usually breaks a cache

| what cachetap finds | what to do |
|---|---|
| A clock, an ID or a counter near the top of the prompt | Put it in the newest message, after the last breakpoint, and leave it there |
| Tools or JSON keys in another order each time | Serialize them in a fixed order |
| A tool that comes or goes in the middle of a conversation | Keep one set of tools for a conversation |
| A break longer than the entry lives: 5 minutes on Claude, unless you ask for an hour | Ask for the longer lifetime if the breaks are regular; `cachetap plan` calculates if it pays |
| Ten requests at once that begin with the same text | Send one, wait for its first token, then send the rest |
| No breakpoint where the common part ends | Add one; cachetap names the block |
| Another model, tool choice or effort in the same conversation | Keep them, or begin a new conversation |

[All causes in detail, and what they mean in Claude Code](https://github.com/lu666by/cachetap/blob/main/docs/causes.md)

## Can you trust the numbers?

* **The bill has the last word.** cachetap replays each provider's published rules over your requests and
  corrects itself with the usage in every response. When the provider read less than its rules allow,
  cachetap says so, and does not blame your prompt.
* **The tests have a second opinion.** Another implementation of the Claude and OpenAI rules, which shares no
  code with cachetap, writes the bills in the tests. For 19 kinds of sessions,
  [`benchmarks/plan.py`](https://github.com/lu666by/cachetap/blob/main/benchmarks/plan.py) has it bill the
  requests as `cachetap plan` changed them. The promised costs were at most 4% off.
* **Claude Code and Codex ran through it**, against a stand-in for their APIs that bills in the same way:
  resumed sessions, subagents, `/compact`, another model or effort, MCP servers that come and go.
* **A real model runs in CI.** A small agent talks to SmolLM2-135M, once with the time in the system prompt
  and once in the newest message:

  | where the time is | prompt tokens read from the cache | time to the first token, turns 2 to 6 |
  |---|---:|---:|
  | system prompt | 1.6% | 2.65 to 2.97 s |
  | newest message | 82.5% | 0.16 to 0.18 s |

  Then the first recording is sent once more, as `cachetap plan` changed it, to a server with an empty cache.
  Of 9,791 tokens that server had 1,915 left to process. The plan had said 1,925.

[How the replay works, and what it cannot see](https://github.com/lu666by/cachetap/blob/main/docs/method.md)

## How it compares

There are other good tools for this. What each of them says about itself, in December 2026:

| | what it shows for a miss | help with the fix | what it keeps |
|---|---|---|---|
| **cachetap** | the old and the new text, one of more than 40 causes, the price | what your requests would have cost with each change, each set of breakpoints and each lifetime | requests and answers, on your computer |
| The diagnostics of [Claude](https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics) and [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching/diagnostics) | the part that changed: model, tools, system prompt, messages, a setting | advice for each part | fingerprints, at the provider |
| [prefixwise](https://github.com/tejachavali/prefixwise) | the block that changed, one of 19 causes, the price | repairs the order of tools and the breakpoints on the way to the API | hashes and counts |
| [cacheplan](https://github.com/shamiksaharcciit-oss/cacheplan) | the place where the prefix breaks, and what changed there | a forecast for no caching, automatic caching, planned breakpoints and a moved value, for each lifetime; can check it on the live API | requests, on your computer, with the text scrambled if you like |
| [llmtap](https://github.com/AshishAgrawal101/llmtap) | the old and the new text, the price | ranks the possible savings; adds breakpoints to Claude requests that have none | requests and answers, on your computer |
| [PrefixLens](https://github.com/bearcatty/prefixlens) | the old and the new text, the price | what three changes would have saved | requests, on your Mac |

The diagnostics of the APIs need no extra program, only the ID of the response before in each request.
prefixwise is the closest relative and ahead in several ways: its repairs were measured on live models, it
reads the logs that Claude Code and Codex write anyway, it knows Gemini and the events of vLLM and SGLang, and
it keeps no prompts. cacheplan does what `cachetap plan` does, and has shown for Claude how good that is: its
forecasts were within two points of what the live API billed. It also reads the exports of Langfuse and other
tracing tools. llmtap also limits spending, stops leaked keys and has a cache of its own for repeated
requests.

cachetap is for when you want to see the exact text and to know in advance what a change is worth. It knows
the rules in detail, down to the lookback of 20 blocks, parallel requests and minimum sizes, shows how well
they explain your bill, and only then tries the changes against each other. And it explains the thinking that
the newest models refuse or leave out.

## Works with

| traffic | rules |
|---|---|
| Claude Messages API, directly or through a gateway | breakpoints, lookback, lifetimes of 5 minutes and an hour, minimum sizes |
| OpenAI Chat Completions and Responses, directly, on Azure or through a gateway | GPT-5.6 and later: breakpoints, lifetimes of 30 minutes and 12 hours. Before: automatic caching |
| vLLM, SGLang, llama.cpp, Ollama, DeepSeek, [nanoserve](https://github.com/lu666by/nanoserve) and other OpenAI-compatible servers | plain prefix caching |

vLLM and SGLang say what they read from the cache only if they are told to: start them with
`--enable-prompt-tokens-details` or `--enable-cache-report`.

## Privacy

Everything stays on your computer. The recording is an SQLite file with the complete requests and answers,
because it takes the text to explain a miss: treat it like the prompts themselves. New ones can be read by
your user only (on Linux and macOS). Credentials are taken out before anything is written: API keys in headers
and addresses, passwords in proxy addresses, tokens for MCP servers inside a request. Of a key, the first
8 hex digits of its SHA-256 remain, to tell two keys apart. The proxy listens on 127.0.0.1 unless you say
otherwise.

Requests and answers pass through byte for byte, with one exception. A stream of OpenAI's Chat Completions
tells what it cost only if the request asks for it. If yours does not, cachetap asks, and takes the extra
piece out of the answer again. `--no-inject` turns that off.

## Limits

* **The rules come from the documentation** of December 2026. They were tested against a second implementation
  and against one real server for open models, [nanoserve](https://github.com/lu666by/nanoserve), but not with a
  key for the live Claude and OpenAI APIs. `cachetap plan` shows how far they are from your bill. If that is
  more than a few percent, please [open an issue](https://github.com/lu666by/cachetap/issues).
* **Positions inside a prompt are estimates** between the points that the bill makes certain. The causes are
  reliable, the token counts in the explanations are approximate.
* **A plan says what a change costs, not what it does to the answers.** Moving text can change them. Test it.
* **Prices** of current Claude and OpenAI models are built in. `--prices prices.json` adds others; without a
  price, losses are given in tokens.
* **A recording grows**: a long session with images can take hundreds of megabytes. Delete it when you are
  done.
* **Not covered:** the Batch APIs, WebSockets and the Realtime API, Gemini, and the native endpoints of
  Bedrock and Vertex AI.

## Documentation

* [All causes](https://github.com/lu666by/cachetap/blob/main/docs/causes.md), what to do about each, and what
  helps in Claude Code
* [Method notes](https://github.com/lu666by/cachetap/blob/main/docs/method.md): how the replay and the plan
  work, what they assume, and how they were tested
* [Changelog](https://github.com/lu666by/cachetap/blob/main/CHANGELOG.md)

To work on it:

```bash
git clone https://github.com/lu666by/cachetap && cd cachetap
pip install -e ".[dev]"
pytest
```

## License

[MIT](https://github.com/lu666by/cachetap/blob/main/LICENSE)
