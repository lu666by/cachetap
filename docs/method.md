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

This page describes how each number is computed and where the estimates are.

## 1. Prompts as the cache sees them

Prompt caching is a prefix match over the rendered prompt, so cachetap renders each request into
an ordered list of **segments** in the provider's order:

- **Claude**: the model, the tools, `speed`, the system blocks, `tool_choice`, whether images are
  present, the thinking and effort settings, then one segment per content block of each message.
  The parameters sit where they sit in the cache key: changing `speed` keeps the tools cache but not
  the system cache; changing `tool_choice` or `thinking` keeps tools and system but not messages.
- **OpenAI**: the model, tools and output schemas first, then the messages (Chat Completions) or
  the input items (Responses).

Each segment is compact JSON of the block with `cache_control` markers removed: the marker moves
from turn to turn and is not part of the content. Keys keep their order, because the provider sees
bytes and a reordered dict is a different prefix.

A **chain of hashes** (`h[i] = H(h[i-1] ‖ digest(segment i))`) gives every prefix an identity.
Two prompts share their first *k* segments exactly when `h[k-1]` matches, which is monotone in
*k*, so the longest common prefix is a binary search: O(log n) comparisons. This is the same idea
as the block hashes vLLM and SGLang use to find cached KV blocks.

Claude's 20-block lookback counts **positions**, not segments: a run of consecutive `tool_use`
blocks is one position, and so is a run of `tool_result` blocks. Each segment records its position.

## 2. The cache model

cachetap keeps one cache **space** per upstream. An **entry** is keyed by a prefix hash and
remembers the request that wrote it, when it became readable, when it was last used, and its TTL.

**Claude rules**

- Entries exist only at breakpoints: blocks with `cache_control`, at most 4, plus the automatic
  breakpoint when the request has a top-level `cache_control` (placed on the last block that can
  take one, walking back past thinking blocks).
- A read starts from each breakpoint and walks back at most 20 positions looking for an entry.
- An entry is created when the writing request starts, becomes readable when that request's
  response starts streaming, and expires 5 minutes (or 1 hour) after the start of the last request
  that wrote or read it. Reads refresh it.
- Prefixes shorter than the model's minimum (512, 1,024, 2,048 or 4,096 tokens) are not cached.
- A request writes from the end of its read to its last breakpoint, and the bill splits the write
  by TTL.

**OpenAI rules**: no breakpoints. Every prefix of 1,024 tokens or more is cacheable, and reads come
in 128-token steps. Entries last at least 5 minutes of inactivity.

**Other servers** (vLLM, llama.cpp, DeepSeek...): plain prefix caching, with no minimum, no steps
and no TTL, since these depend on the server's configuration.

The rules come from the providers' documentation. The model is updated **event by event**:

| Event | What happens |
|---|---|
| request starts | find the earlier request to compare with; look up every prefix of the request in the cache and classify each matching entry as readable, `pending`, `expired`, `lookback` or `after_breakpoint`; create the entries the request will write |
| response starts | the request's entries become readable |
| request finishes | calibrate on the bill, explain, then make the model agree with the bill |

## 3. The request to compare with

The previous request is often the wrong one to compare with. A recording mixes the main loop with
sub-agents, retries, summarization calls and parallel requests. cachetap gathers candidates (the
last dozen requests on the upstream, the requests holding the last two segment hashes this prompt
shares, and the request holding its longest cached prefix) and scores each by the **bytes in
segments that match at the same path**. The best candidate with the same first segment, which
means the same model, becomes the *ancestor*.

If a candidate for another model covers more than half the prompt's bytes and scores more than
1.5× the best same-model one, the request was most likely switched to a different model mid
conversation, and caches belong to one model.

## 4. What changed

The first segment where the request and its ancestor differ decides the kind of change:

1. **A parameter**: `model`, `speed`, `tool_choice`, `images`, `thinking`, output `format`.
2. **A tool**: compared by name: `tool_added`, `tool_removed`, `tools_reordered`, or
   `tool_changed` when a definition differs.
3. **A different block**: one prompt has a block where the other has another kind of block, or
   none: `structure`, `removed`.
4. **The same block with other content**, tested in this order:
   - equal once parsed as JSON → `key_order`; equal once lists and keys are sorted → `reordered`;
   - otherwise the differing span (the text left after removing the common prefix and suffix) is
     tested against patterns that must *cover* it: dates and times in ISO, RFC 2822, US and
     clock formats plus Unix epochs (`timestamp`), UUIDs (`uuid`), prefixed or long random
     identifiers such as `req_…`, `toolu_…` or 12+ hex digits (`id`), numbers (`number`),
     whitespace;
   - anything else is named by where it is: `system`, `history_edited` for an earlier message,
     `edited`.

When the two requests differ only inside their **newest message**, the same message in both, the
request is one question after shared context, not an edited history: an agent loop appends
messages, so one request's newest message is never the next one's newest. On Claude that pattern
makes the miss an `after_breakpoint` problem: the shared part could have been read if a breakpoint
ended on it. cachetap names that block.

## 5. From bytes to tokens

The rules are stated in tokens, the requests are bytes, and cachetap has no tokenizer for most
models. It estimates and then **calibrates on the bill**:

1. Segment sizes start as bytes (images use the provider's formula: about `w × h / 750` after
   resizing for Claude; 85 + 170 per 512-pixel tile for OpenAI), scaled so the total matches the
   billed prompt tokens.
2. The bill pins two more points. On Claude, the end of the write
   (`cache_read + cache_creation`) falls on a breakpoint, the one nearest in the estimate. The end
   of the read falls on a segment that had an entry, again the nearest. Those become **anchors**,
   and the estimate is rescaled piecewise between them.

Every boundary cachetap reasons about is therefore exact or interpolated between exact points.
Amounts are compared with a tolerance of `max(step, 48 tokens, 4%)`. On Claude, whether the
provider read less than the rules allowed is also decided by **segment**: did the read end on the
entry the rules predicted? Estimation error alone cannot turn a hit into a miss.

## 6. Choosing the cause

Each finished request yields candidate reads, each with a cause:

- the ancestor's entry beyond the first difference, put out of reach by the **change** (or, if
  that entry is also expired or pending, by that);
- the longest matching entry that was **not readable**: `pending`, `expired`, `lookback`,
  `after_breakpoint`;
- the shared prefix, when the difference is in the newest message (`after_breakpoint`);
- the other model's entries, on a **model switch**.

*possible* is the largest of these and *expected*. If the bill reached it, the request is a hit.
If the bill fell short of what the rules allowed, the cause is `provider`, annotated with what
cachetap knows (a different API key, many requests on one prefix within a minute on OpenAI, a
changed `prompt_cache_key`). Otherwise the cause is the candidate that would have read the most.

The **loss** is counterfactual: the request's billed cost minus its cost had it read *possible*
tokens, with the rest of the prompt billed the way it was (written at the same TTL on Claude,
uncached on OpenAI). Prices are per model, with long-context tiers and fast mode where they apply.

## 7. The bill wins

After explaining, cachetap makes its model agree with what the provider reported:

- an entry the rules promised but the bill shows was not served is dropped;
- a read longer than anything cachetap saw being written registers an entry from an **unseen
  writer**, such as another client on the same key or traffic from before cachetap started;
- on Claude, the entries written are exactly the breakpoints between the read end and the write
  end.

So one eviction is reported once, as `provider`, and does not echo through later requests as
misses the rules cannot explain.

Entries nobody read before they expired are counted when the recording ends. Their write premium
(writing costs 1.25× the input price, 2× for the hour, against 1× for sending the same tokens
uncached) is what a breakpoint after content that differs per request costs.

## 8. Live and replay agree

The proxy runs the analysis live, line by line, and `report` replays the recording. Both feed the
same events to the same code, in the same order:

- The proxy timestamps each event right before handing it to the analyzer, from a clock that never
  repeats: on Windows before Python 3.13, `time.time()` advances in 15.6 ms steps, and a tie
  between one request's end and the next one's start would make a sequential request look
  parallel.
- Replay orders events by time, then request number, then kind (start, first byte, end).

A test runs a recording with parallel requests, an expiry and changes, and checks that the replay
gives every request the same status and cause as the live run.

## 9. The proxy

- Requests with an `anthropic-version` header or a `/v1/messages` path go to the Anthropic
  upstream; everything else goes to the OpenAI upstream. Paths and query strings are kept, and
  `count_tokens`, model listing and other endpoints are forwarded without analysis.
- Responses pass through **byte for byte**, streamed as they arrive. cachetap reads usage from the
  stream on the side.
- OpenAI streams omit usage unless the request sets `stream_options.include_usage`. cachetap sets
  it, removes the extra usage chunk before the client sees it, and, if an upstream rejects the
  option, retries once without it and remembers that upstream.
- An unreachable upstream returns a 502 with a JSON error naming cachetap, so a failure is never
  mistaken for the provider's answer.
- Credentials are forwarded and never stored. The recording keeps the first 8 hex digits of the
  key's SHA-256, enough to tell keys apart for the per-workspace note.

## 10. How it is tested

The tests run agent loops through the real proxy against a **fake provider**
(`tests/fake_upstream.py`). It implements the Claude and OpenAI caching rules on its own: its own
rendering, its own token counts (4 bytes a token), breakpoints, lookback, TTLs, readiness at the
first byte, minimums, 128-token steps and usage reporting, SSE streams included. cachetap's
analysis is checked against that independent implementation, not against itself.

The scenarios include a stable loop, a timestamp in the system prompt, an expiry, parallel
requests, reordered tools and schema keys, a turn longer than the lookback, a prompt below the
minimum, requests without `cache_control`, a model switch, a provider eviction, a history edit with
a second breakpoint, the 1-hour TTL, a question after a shared document with automatic caching,
OpenAI usage injection and its refusal, and a recording whose timestamps tie. CI also runs a real
model on [nanoserve](https://github.com/lu666by/nanoserve) behind cachetap and checks that the
example agent's timestamp is found.

## 11. What cachetap cannot see

- **The provider's cache.** Evictions, routing and capacity are invisible. cachetap reports them
  as `provider` rather than guessing.
- **Workspaces.** Claude caches are per workspace. cachetap sees API key fingerprints, not which
  workspace a key belongs to.
- **Exact tokenization.** Between the points the bill pins down, positions are interpolated.
- **Thinking placement.** Some Claude models render the thinking configuration before tools and
  system. cachetap places it after the system prompt, so on those models a thinking change can show
  as `provider`.
- **Traffic that bypasses the proxy.** Reads of entries written elsewhere are attributed to an
  unseen writer.
- **Server-side state.** Responses API requests that use `previous_response_id` carry a prefix the
  proxy never saw. They are recorded and skipped.
