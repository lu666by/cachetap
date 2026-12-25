# How cachetap explains a cache miss

For every request, cachetap works out three numbers:

- **read**: the tokens the provider billed as cache reads;
- **expected**: the tokens the caching rules say it could read, given every request cachetap saw
  before it;
- **possible**: the tokens it could have read if the prompt had not changed, the entry had not
  expired, the request had waited for the writer, and so on.

`read ≈ possible` is a hit. Otherwise the gap between *possible* and *read* has a cause, and the
cause has a price. If *expected* is already below *possible*, the cause is in the requests: a
change, an expiry, a parallel request, a breakpoint out of reach. If *read* is below *expected*,
the rules allowed the read and the provider did not serve it.

This page describes how each number is computed and where the estimates are, how `cachetap plan` uses
the same rules to predict what a change saves (section 9), and how all of it is tested (12). The code
follows the same order: `prompt.py` (section 1), `rules.py` (2), `analyze.py` (2, 3, 5, 7), `diff.py`
(4), `findings.py` (6), `binding.py` (8), `repair.py`, `placement.py`, `forecast.py` and `plan.py` (9),
`proxy.py`, `redact.py` and `store.py` (11).

## 1. Prompts as the cache sees them

Prompt caching is a prefix match over the rendered prompt, so cachetap renders each request into
an ordered list of **segments** in the provider's order:

- **Claude**: the model, the tools, `speed`, the output schema, the system blocks, `tool_choice`,
  whether images are present, the thinking and effort settings, then one segment per content block
  of each message. The parameters sit where they sit in the cache key: changing `speed` keeps the
  tools cache but not the system cache; changing `tool_choice` or `thinking` keeps tools and system
  but not messages.
- **OpenAI**: the model, the settings that change what OpenAI puts before the prompt (reasoning
  effort, verbosity, `parallel_tool_calls`, `service_tier`), tools and output schemas, then the
  messages (Chat Completions) or `instructions` and the input items (Responses). From GPT-5.6 on
  `prompt_cache_key` comes right after the model, because each key has a cache of its own; from
  GPT-6.2 on `instructions` come last, because the model reads them after the input.

Each segment is compact JSON of the block with the cache markers removed: they move from turn to
turn and are not part of the content. Keys keep their order, because the provider sees bytes and a
reordered dict is a different prefix.

A request is not always what the model gets to see. What the API leaves out, cachetap leaves out:

- a setting spelled out at its default, and how thinking is displayed;
- tools with `defer_loading`, which come into the history once the model has found them;
- everything before the last `compaction` block that has a summary;
- the thinking of earlier turns, on models that keep only the current turn's (Claude Haiku 4.5,
  Sonnet 4.5, Opus 4.1 and older, GPT before 5.6) and in requests that ask for it (`clear_thinking`,
  `reasoning.context`), and reasoning that OpenAI's response lists as removed;
- system messages for one turn (`"clear_at": "next_user_message"`), once another user message has
  followed;
- what OpenAI only passes on to an MCP server: its headers and its token;
- the attribution line Claude Code puts first in its system prompt, when the request goes to
  Anthropic's own API. A gateway passes the line on, and there it is part of the prompt.

A **chain of hashes** (`h[i] = H(h[i-1] ‖ digest(segment i))`) gives every prefix an identity.
Two prompts share their first *k* segments exactly when `h[k-1]` matches, which is monotone in
*k*, so the longest common prefix is a binary search: O(log n) comparisons. This is the same idea
as the block hashes vLLM and SGLang use to find cached KV blocks.

Claude's 20-block lookback counts **positions**, not segments: a run of consecutive `tool_use`
blocks is one position, and so is a run of `tool_result` blocks. Each segment records its position.

## 2. The cache model

cachetap keeps one cache **space** per upstream. An **entry** is keyed by a prefix hash and
remembers the request that wrote it, when it became readable, when it was last used, and its
lifetime. Four sets of rules say when an entry is written and who can read it. They come from the
providers' documentation: [Claude](https://platform.claude.com/docs/en/build-with-claude/prompt-caching),
[OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching).

**Claude**

- Entries exist only at breakpoints: blocks with `cache_control`, at most 4, plus the automatic
  breakpoint when the request has a top-level `cache_control` (placed on the last block that can
  take one, walking back past thinking blocks).
- A read starts from each breakpoint and checks 20 positions for an entry, the breakpoint's own
  included. An entry that ends 19 blocks before the breakpoint is found, one 20 blocks before is
  not.
- An entry is created when the writing request starts, becomes readable when that request's
  response starts streaming, and expires 5 minutes (or 1 hour) after the start of the last request
  that wrote or read it. Reads refresh it.
- A 5-minute entry does not help a request that has a 1-hour breakpoint further on with no entry of
  its own: the API then writes the whole prefix again, for an hour.
- Prefixes shorter than the model's minimum (512, 1,024, 2,048 or 4,096 tokens) are not cached.
- A request writes from the end of its read to its last breakpoint, and the bill splits the write
  by TTL.

**OpenAI, GPT-5.6 and later**

- Entries exist only at breakpoints here, too. In implicit mode, the default, there is one at the
  end of the latest user message or group of tool results (or of the opening developer message),
  and the latest 3 blocks with a `prompt_cache_breakpoint` are used besides. In explicit mode only
  the markers count, the latest 4.
- A read ends exactly at a breakpoint of the request or, in implicit mode, where one of about 20
  earlier messages of that kind ended. An entry that ends anywhere else is out of reach, even if
  all of its text is in the request (`unmarked`).
- Entries last 30 minutes after their last use, or 12 hours if the request asks for it. Asking for
  12 hours where there is a 30-minute entry writes the prefix again.
- Writes are billed. The minimum is 1,024 tokens.

**OpenAI, before GPT-5.6**: no breakpoints. Every prefix of 1,024 tokens or more is cacheable, and
reads come in 128-token steps. OpenAI caches up to a point every 2,048 tokens or so on some models,
so a read that ends up to that much early is not a miss. Prefixes last 5–10 minutes of inactivity,
or about half an hour with `prompt_cache_retention: "24h"`, which newer models use by default.

**Other servers** (vLLM, SGLang, llama.cpp, DeepSeek...): plain prefix caching, with no minimum and
no lifetime, since these depend on the server's configuration. They cache whole blocks of tokens,
so a read may end up to 256 tokens early.

The model is updated **event by event**:

| Event | What happens |
|---|---|
| request starts | find the earlier request to compare with; look up every prefix of the request in the cache and classify each matching entry as readable, `pending`, `expired`, `lookback`, `after_breakpoint`, `unmarked` or `longer_ttl`; create the entries the request will write |
| response starts | the request's entries become readable |
| request finishes | calibrate on the bill, explain, then make the model agree with the bill |

If the response names another model than the request did, the name was an alias. The request is
planned again by the rules of the model behind it, and so are later requests from the start.

## 3. The request to compare with

The previous request is often the wrong one to compare with. A recording mixes the main loop with
sub-agents, retries, summarization calls and parallel requests. cachetap gathers candidates (the
last dozen requests on the upstream and those still in flight, up to eight that had the latest
segments of this prompt, and the one with the longest prefix in common). One that this request
continues whole goes first. The others are scored by the **bytes they share with this one**: the
common prefix, and the segments after it that both have. Between equals, the latest wins. The best
candidate on the same model becomes the *ancestor*.

Similar is not the same as related. A program that runs several agents gives each its own
instructions, and what they have in common, some tools say, does not make one of them the other with
a change. So the ancestor has to belong to the same conversation, which shows in an answer of the model
that both have, or it has to have the same instructions, at least in part: another question to the same
agent. If neither is so, the request is a new beginning, unless the two share enough of a beginning for a
breakpoint to pay. Claude Code starts many conversations of its own, for subagents and titles, and its
user cannot change how: only the same conversation counts there.

If a candidate for another model covers more than half the prompt's bytes, scores more than 1.5× the
best same-model one and is the same conversation, the request was switched to a different model on the
way, and caches belong to one model.

A long session repeats its history in every request. cachetap keeps the text once, and lets go of
prompts that a later one contains whole, so what the proxy holds grows with the conversation, not
with the number of requests. Beyond 128 MB, the oldest conversations go first.

## 4. What changed

The first segment where the request and its ancestor differ decides the kind of change:

1. **A parameter**: `model`, `speed`, `tool_choice`, `images`, `thinking`, output `format`,
   `cache_key`, other `settings`.
2. **A tool**: compared by name: `tool_added`, `tool_removed`, `tools_reordered`, or
   `tool_changed` when a definition differs.
3. **Something the API did**: `compaction`, `thinking_dropped`; or Claude Code's `attribution` line.
4. **Blocks that came or went**: what is there now comes further on in the other prompt. `removed`,
   `structure` for inserted ones, and `truncated` when the oldest messages were dropped.
5. **The same block with other content**, tested in this order:
   - equal once parsed as JSON → `key_order`; equal once lists and keys are sorted → `reordered`;
   - otherwise the first place where the two texts differ is tested against patterns: dates and
     times in ISO, RFC 2822, US and clock formats plus Unix epochs (`timestamp`), UUIDs (`uuid`),
     prefixed or long random identifiers such as `req_…`, `toolu_…` or 12+ hex digits (`id`),
     numbers (`number`), whitespace. Both texts must have such a value there, and go on alike after
     it. What changes further on, a counter behind a clock, say, does not matter: the first
     difference is where the prefix ends;
   - anything else is named by where it is: `system`, `history_edited` for an earlier message,
     `edited`.

Two requests that share their beginning need not be versions of one conversation. If nothing after
the difference was there before, or if it is in the **newest message** of the request, this is
another question about the same context, and nobody edited anything. The shared part could have
been read if a breakpoint ended on it (`after_breakpoint`): cachetap names that block. If the
difference comes late in a block, it says where to split it (`inside_block`).

## 5. From bytes to tokens

The rules are stated in tokens, the requests are bytes, and cachetap has no tokenizer for most
models. It estimates and then **calibrates on the bill**:

1. Segment sizes start as bytes (images use the provider's formula: about `w × h / 750` after
   resizing for Claude; 85 + 170 per 512-pixel tile for OpenAI), scaled so the total matches the
   billed prompt tokens.
2. The bill pins more points where there are breakpoints. The end of the write falls on one, the
   nearest in the estimate. The end of the read falls on a segment that had an entry, again the
   nearest, or the one an earlier bill gave exactly that size. Those become **anchors**, and the
   estimate is rescaled piecewise between them.

Every boundary cachetap reasons about is therefore exact or interpolated between exact points.
Amounts are compared with a tolerance of `max(step, 48 tokens, 4%)`. Where there are breakpoints,
whether the provider read less than the rules allowed is also decided by **segment**: did the read
end on the entry the rules predicted? Estimation error alone cannot turn a hit into a miss.

A request with server tools runs the model several times, and its usage is the sum. The cache is
judged by the first run (`usage.iterations`), which is the one that got the prompt as it is in the
request; the cost is that of all of them, each at the price of the model that ran.

## 6. Choosing the cause

Each finished request yields candidate reads, each with a cause:

- matching entries that were **not readable**: `pending`, `expired`, `lookback`,
  `after_breakpoint`, `unmarked`, `longer_ttl`;
- the shared prefix, when the request goes on differently from there (`after_breakpoint`,
  `inside_block`);
- the ancestor's entry beyond the first difference, put out of reach by the **change** (or, if
  that entry is also expired or pending, by that);
- the other model's entries, on a **model switch**.

*possible* is the largest of these and *expected*. If the bill reached it, the request is a hit.
If the rules already kept the request from reading that much, the cause is the candidate that
explains it, the first in this order when several do.

If the bill fell short of what the rules allowed, there are three explanations left. The API left
something out first, and says so: part of the history (`context_editing`) or reasoning (`withheld`).
A setting changed whose place in the prompt depends on the model (`thinking`, `format`, `settings`).
Or nothing in the requests explains it: `provider`, annotated with what cachetap knows (a different API
key, many requests on one prefix within a minute on OpenAI, a changed `prompt_cache_key`).

What helps depends on who can change it. Requests of Claude Code are recognized by the first words of its
system prompt, and there the advice is about its settings.

The **loss** is counterfactual: the request's billed cost minus its cost had it read *possible*
tokens, with the rest of the prompt billed the way it was (written with the same lifetime where
writes are billed, uncached elsewhere). Prices are per model, with long-context tiers, fast and
flex processing, and US-only inference where they apply.

**Servers that do not say what they read.** vLLM and SGLang leave the cached tokens out of the
usage unless they are started with `--enable-prompt-tokens-details` or `--enable-cache-report`.
Zero and "not reported" look alike in a report, and mean very different things. For these cachetap
goes by its rules: a change in the prompt is still found and explained, and the other requests are
marked `skipped`, with the tokens that *may* have come from the cache.

## 7. The bill wins

After explaining, cachetap makes its model agree with what the provider reported:

- an entry the rules promised but the bill shows was not served is dropped;
- a read longer than anything cachetap saw being written registers an entry from an **unseen
  writer**, such as another client on the same key or traffic from before cachetap started;
- where there are breakpoints, the entries written are exactly those between the read end and the
  write end;
- a request that failed leaves nothing behind, and refreshes nothing.

So one eviction is reported once, as `provider`, and does not echo through later requests as
misses the rules cannot explain.

Entries nobody read before they expired are counted when the recording ends. Their write premium
(writing costs 1.25× the input price, 2× for the hour, against 1× for sending the same tokens
uncached) is what a breakpoint after content that differs per request costs.

## 8. Thinking that is refused or left out

The newest models tie the thinking that is sent back to what came before it. Claude Opus 5.6 and others
[refuse a request](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation)
in which that has changed, and name the block, but not always the change. cachetap remembers which request
each thinking block was part of the answer to, by a hash of the block. It compares the tools, the system
prompt and the messages before the block with those of that request, the way section 4 compares prompts,
and names the first difference (`bound`). It compares what was sent, as the API does, not what the model
read: the order of JSON keys, cache markers and parameters do not count, a system message for one turn does.
If the recording began later than the block, the ancestor has to do.

GPT-6.2 and later leave such reasoning out and say so in `input_transformations`. For cachetap, those
items are then not part of the prompt, and the cache is judged without them (`withheld`). Claude answers
the same way when a request asks for `drop_block`; that is a note on the request.

## 9. The plan

`cachetap plan` answers what the recorded requests would have cost if they had been written differently.
It does not estimate that from the misses. It writes the requests differently, sends them once more, in
thought, to a cache that keeps to the rules of section 2, and adds up the bill.

**The replay of the original comes first.** The requests go through the rules at the times they were
sent, and the result is compared with the real bill: *"Replayed as it was, the rules give $0.9612; the
bill says $0.9612."* If the two are far apart, so is the rest, and you can see that. Where the bill shows a
read that nothing in the recording explains, an entry from before it, say, that entry is taken as given in
every version.

**What it changes** (`repair.py`). Each request is compared with its ancestor, wherever a prompt should
repeat: in the tools, the system prompt and the first message.

- Text that varies leaves its place: a clock, an ID, a sentence with a number in it. The newest message
  states it, when it has changed, and later requests repeat that message as it was. That is what a program
  has to do as well, for the cache and for the thinking of section 8.
- Tools are sent in one order, JSON with its keys in one order, whitespace the same every time.
- A block whose beginning repeats is split where the repetition ends, so that a breakpoint can end there.
- `instructions` become a developer message (GPT-5.6 and later).

A history that was rewritten, another model or other settings are decisions of a person. The plan leaves
them alone, and lists what they cost under *What these edits do not repair*.

**Where it caches** (`placement.py`). On Claude and GPT-5.6 and later, a request says where its cache
entries end and how long they live. With each set of repairs, the plan tries the recorded breakpoints and
the automatic one, one more where the last turn ended if turns are longer than the lookback, one at the end
of the tools, the system prompt or the first message, each with both lifetimes, and no cache at all. A
version that the API would refuse, with five breakpoints or a long lifetime after a short one, is not
considered.

**How it chooses.** The cheapest version wins. Of versions within 0.5% of each other it takes the one that
takes the least to do. A repair that saves less than 1% of the bill is dropped again. The rest is put in
the order in which each step saves the most, and each step is priced on top of the ones before it.

**How tokens are counted.** The bills give the size of every prompt, so whatever an edit leaves alone
keeps its size. New text is counted at the tokens per byte of the text around it. That guess is what the
error of a forecast mostly comes from.

**What it does not know.** The output is taken as it was: a model can answer an edited prompt differently.
Requests that failed, go on from a conversation the API keeps, or had their history cleared by the API
cannot be replayed; they are left out and counted. Claude Code's requests cannot be edited by its user, so
for them the plan calculates only what it has a setting for, the lifetime.

## 10. Live and replay agree

The proxy runs the analysis live, line by line, and `report` replays the recording. Both feed the
same events to the same code, in the same order:

- The proxy timestamps each event right before handing it to the analyzer, from a clock that never
  repeats: on Windows before Python 3.13, `time.time()` advances in 15.6 ms steps, and a tie
  between one request's end and the next one's start would make a sequential request look
  parallel.
- Replay orders events by time, then request number, then kind (start, first byte, end).

A new proxy begins with the end of the recording, up to 50 requests of the last day: what an earlier
run has cached can still be read, and the next request may go on from its last one. `report` reads the
whole file, and with `--since` also the day before. So it can know the writer of an entry that the live
line calls unseen traffic, if that is further back.

Every scenario test checks that the replay gives each request the same finding as the live run.

## 11. The proxy

- Requests with an `anthropic-version` header or a `/v1/messages` path go to the Anthropic
  upstream; everything else goes to the OpenAI upstream. Paths and query strings are kept, and
  `count_tokens`, model listing and other endpoints are forwarded without analysis.
- Bodies pass through **byte for byte** in both directions, compressed ones included, and responses
  are streamed as they arrive. cachetap reads what it needs on the side.
- What happens on one side happens on the other. If the upstream breaks off in the middle of a
  response, so does cachetap, and the client's own error handling and retries work as without it. If
  the client goes away, the upstream request is cancelled, and nobody pays for the rest.
- Upstreams are reached the way other programs reach them: through `HTTPS_PROXY`, `HTTP_PROXY` or the
  system's proxy settings, and not for hosts in `NO_PROXY`.
- Requests share connections, but not cookies or headers.
- The one exception: OpenAI streams omit usage unless the request sets
  `stream_options.include_usage`. cachetap sets it, removes the extra usage chunk before the client
  sees it, and, if an upstream rejects the option, retries once without it and remembers that
  upstream.
- An unreachable upstream returns a 502 with a JSON error naming cachetap, so a failure is never
  mistaken for the provider's answer.
- Credentials are forwarded and never stored. The headers of a request are not recorded at all. Keys in
  its address, passwords in the address of a server or a proxy, and tokens for MCP servers in its body are
  replaced, and so is the key where a response repeats it. What remains is the first 8 hex digits of its
  SHA-256, enough to tell keys apart for the per-workspace note. Versions before 0.2 did not do all of
  this: what they recorded is cleaned when it is read, but it is still in the file.
- `cachetap run` sets `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL` for the command. Codex does not read the
  second one, so it gets the address as a setting, and is asked not to compress its requests. It tries a
  WebSocket first; the proxy answers that with status 426, and Codex goes on over HTTP. Its requests on a
  ChatGPT plan carry a `chatgpt-account-id` header and go to the address that Codex uses for them.
- Claude Code and Codex draw on the whole terminal. While they do, `cachetap run` prints nothing.
- The recording is written on a thread of its own, so a slow disk does not delay a request, and
  requests go out even when it cannot be written. Several proxies can record to one file.

## 12. How it is tested

The tests run agent loops through the real proxy against a **fake provider**
(`tests/fake_upstream.py`). It implements the Claude and OpenAI caching rules on its own: its own
rendering, its own token counts (4 bytes a token), breakpoints, lookback, lifetimes, readiness at
the first byte, minimums, 128-token steps, GPT-5.6's reads and writes, and usage reporting, SSE
streams included. cachetap's analysis is checked against that independent implementation, not
against itself. It is still an implementation of the documentation, not of the providers' servers:
where those differ, only real traffic shows it.

- `test_scenarios.py` goes through the proxy: a stable loop, a timestamp in the system prompt, an
  expiry, parallel requests, a model switch, an eviction, injected usage, timestamps that tie.
- `test_rules_claude.py` and `test_rules_openai.py` go through the rules one by one, both sides of
  each: 19 blocks back and 20, 25 minutes and 40, a marker in the right place and next to it.
- `test_proxy.py` is about what must not change on the way: broken streams, compressed bodies,
  cookies, clients that go away, two proxies on one file. `test_secrets.py` looks for keys in every
  place of a recording and of what is printed.
- `test_claude_code.py` and `test_binding.py` have what runs of the real Claude Code and the documentation
  of preserved thinking showed: subagents, resumed sessions, refused requests.
- `test_analyze.py` is about long sessions: what is kept, and what is found again. `test_damaged.py` sends
  requests and answers that are broken in many ways: the proxy has to pass them on, and nothing may crash.

**The plan is tested by doing it.** For each of 19 kinds of sessions, `test_plan.py` lets the plan choose,
sends the edited requests to a fresh fake provider at the times of the originals, and compares the two
bills. They have to agree within 5%; [`benchmarks/plan.py`](../benchmarks/plan.py) prints how closely they
do:

| session | requests | bill | what `cachetap plan` changes | promised | billed | off by |
|---|---:|---:|---|---:|---:|---:|
| a clock | 10 | $0.0844 | take the time out of `system[0]` | $0.0158 | $0.0160 (−81%) | −1.3% |
| a clock, tools in a loop | 16 | $0.2978 | take the time out of `system` | $0.0513 | $0.0517 (−83%) | −0.7% |
| a clock, 512 tokens minimum | 10 | $0.1126 | take the time out of `system[0]` | $0.0169 | $0.0172 (−85%) | −1.6% |
| tools in any order | 10 | $0.0548 | send the tools in one order | $0.0152 | $0.0153 (−72%) | −0.4% |
| no caching | 10 | $0.0674 | turn on automatic caching | $0.0153 | $0.0153 (−77%) | 0.0% |
| breaks of seven minutes | 10 | $0.0842 | keep the cache entries for an hour | $0.0208 | $0.0208 (−75%) | 0.0% |
| a few long breaks | 24 | $0.1019 | keep the cache entries for an hour | $0.0371 | $0.0371 (−64%) | 0.0% |
| breaks of two hours | 6 | $0.0482 | do not cache | $0.0386 | $0.0386 (−20%) | 0.0% |
| at the same time | 12 | $0.0937 | cache up to the end of the system prompt and no further | $0.0516 | $0.0516 (−45%) | +0.1% |
| at the same time, an hour for the system | 12 | $0.0793 | cache up to the end of the system prompt and no further | $0.0516 | $0.0516 (−35%) | 0.0% |
| many blocks in a turn | 6 | $0.1120 | turn on automatic caching, and mark where the last turn ended | $0.0335 | $0.0335 (−70%) | 0.0% |
| unrelated questions | 12 | $0.0941 | cache up to the end of the system prompt and no further | $0.0176 | $0.0175 (−81%) | +0.8% |
| one document | 8 | $0.2183 | split `messages[0].content` where the repetition ends, and mark the end of `messages[0].content[0]` | $0.0429 | $0.0429 (−80%) | −0.1% |
| two documents | 12 | $0.3183 | split `messages[0].content` where the repetition ends, and mark the end of `messages[0].content[0]` and of the system prompt | $0.0678 | $0.0679 (−79%) | −0.1% |
| GPT-4.1, a clock | 10 | $0.0472 | take the time out of `messages[0].content` | $0.0169 | $0.0174 (−63%) | −2.8% |
| GPT-5.6, a clock | 10 | $0.1469 | take the time out of `messages[0].content` | $0.0278 | $0.0280 (−81%) | −0.8% |
| GPT-5.6, breaks of 40 minutes | 8 | $0.0935 | keep the cache entries for 12 hours | $0.0327 | $0.0327 (−65%) | 0.0% |
| GPT-5.6, a clock in a developer message | 8 | $0.0946 | take the time out of `input[0].content[0]` | $0.0201 | $0.0206 (−78%) | −2.5% |
| GPT-6.2, instructions | 8 | $0.0299 | send `instructions` as a developer message | $0.0063 | $0.0066 (−78%) | −4.0% |

19 sessions, the promise is off by −4.0% to +0.8%

For four of the sessions, all versions the plan has tried are sent, not only the one it chose, and none of
them may be cheaper.

**CI runs a real model**, SmolLM2-135M on [nanoserve](https://github.com/lu666by/nanoserve), behind
cachetap. It checks that the timestamp of the example agent is found and that the repaired agent reads its
cache. Then [`benchmarks/live_server.py`](../benchmarks/live_server.py) sends the recording, as the plan
edited it, to a second server with an empty cache:

| request | prompt tokens | read from the cache | the plan said |
|---:|---:|---:|---:|
| 1 | 1,516 | 0 | 0 |
| 2 | 1,608 | 1,520 | 1,510 |
| 3 | 1,703 | 1,632 | 1,591 |
| 4 | 1,775 | 1,696 | 1,673 |
| 5 | 1,853 | 1,776 | 1,734 |
| 6 | 1,940 | 1,856 | 1,794 |

Tokens to process: 9,791 as recorded, 1,925 planned, 1,915 measured (the plan is off by +0.5%)

The two hardly differ in the total, but do so in each request: the plan has to guess the tokens of the
text it moved, and a server caches whole blocks.

**The real Claude Code (2.1.332) and Codex (0.172.0)** ran through the proxy against a stand-in for the two
APIs that bills like the fake provider. What was tried: tool loops, resumed sessions, another model and
effort, subagents on the same and on another model, `/compact`, MCP servers with and without tool search, a
lifetime of an hour, a lost cache. The verdicts fit the bills. No real account and no live API was
involved.

## 13. What cachetap cannot see

- **The provider's cache.** Evictions, routing and capacity are invisible. cachetap reports them
  as `provider` rather than guessing.
- **Workspaces.** Claude caches are per workspace. cachetap sees API key fingerprints, not which
  workspace a key belongs to.
- **Exact tokenization.** Between the points the bill pins down, positions are interpolated.
- **Where a setting goes.** Some Claude models render the thinking configuration before tools and
  system, and OpenAI does not say for each setting whether it changes the prompt. cachetap assumes
  the usual place. When a request lost more than that, the changed setting is named as the cause,
  which is likely but not certain.
- **Traffic that bypasses the proxy.** Reads of entries written elsewhere are attributed to an
  unseen writer.
- **Server-side state.** Requests that continue a conversation the API keeps (`previous_response_id`,
  `conversation`, Claude's message threads) carry a prefix the proxy never saw. They are recorded,
  priced and skipped.
- **Beta headers.** Claude requests with different `anthropic-beta` headers can have different
  prompts. cachetap does not look at headers; the fix for a `provider` miss says so.
