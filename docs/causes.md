# Every cause cachetap names

A miss gets one cause: the one that explains most of the tokens that were not read. `cachetap explain ID`
shows what changed, where, and what to do about it. The names below are the ones in `cachetap report --json`.

* [Something in the prompt changed](#something-in-the-prompt-changed)
* [A setting changed](#a-setting-changed)
* [Nothing changed, and it still missed](#nothing-changed-and-it-still-missed)
* [Earlier thinking was refused or left out](#earlier-thinking-was-refused-or-left-out)
* [Cache entries that nobody reads](#cache-entries-that-nobody-reads)
* [In Claude Code](#in-claude-code)
* [In Codex](#in-codex)

A cache holds the beginning of a prompt, in this order: tools, system prompt, messages. One change makes
everything after it new. That is why the usual advice is always the same: **build the tools and the system
prompt once for a conversation, send every earlier message back as it was, and put whatever is new at the
end.**

## Something in the prompt changed

| cause | what happened | what helps |
|---|---|---|
| `timestamp`, `uuid`, `id`, `number` | A value that is different in every request sits in the cached part | Put it in the newest message, after the last breakpoint, and leave it there in later requests |
| `whitespace` | Only spaces or line breaks differ: a template does not render the same text twice | Normalize them |
| `key_order`, `reordered` | The same JSON with its keys or its items in another order | Serialize with sorted keys, and sort what comes from a set |
| `tools_reordered` | The same tools in another order | Sort them by name |
| `tool_added`, `tool_removed`, `tool_changed` | The tool list changed. Tools come first, so nothing after them can be read | One set of tools for a conversation. Newer models take a new tool at the end of it: Claude as a [`tool_addition`](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages) in a system message, GPT as an `additional_tools` item |
| `system` | The system prompt changed | Keep it, and send instructions for one turn as a message at the end |
| `history_edited`, `edited`, `structure`, `removed` | An earlier message was rewritten, replaced or taken out | Only append |
| `truncated` | The oldest messages were dropped, which moved all the others | Drop many at a time and rarely, or sum them up once |
| `compaction` | A summary replaced the history. This is expected | A breakpoint at the end of the system prompt keeps that part |
| `context_editing` | Claude's context editing cleared old tool results | Clear rarely and much at a time (`clear_at_least`) |
| `attribution` | The line for billing that Claude Code puts first in the system prompt changed on its way through a gateway | `CLAUDE_CODE_ATTRIBUTION_HEADER=0`, or a newer Claude Code: since 2.1.181 the line stays the same for a whole conversation |

## A setting changed

| cause | what happened | what helps |
|---|---|---|
| `model` | Each model has a cache of its own | One model for a conversation; give cheaper subtasks a conversation of their own |
| `speed` | Fast mode has a cache of its own | Choose the speed at the beginning |
| `tool_choice`, `images`, `thinking` | On Claude, another tool choice, the first image, or another thinking or effort setting makes the messages new. Tools and system prompt survive it on most models | Keep them. Opus from 5 on, Sonnet and Haiku from 5.5 on and Fable from 5.1 on take another effort in a system message at the end (beta) |
| `format` | The schema for structured output changed | Keep it. GPT-6 and later take a new one at the end of the conversation, as a `configuration_update` item (Responses API) |
| `settings` | On OpenAI, the reasoning effort, the verbosity, the service tier or parallel tool calls changed | Keep them for requests that share a prefix. GPT-6 and later take a new effort as a `configuration_update` item |
| `cache_key` | From GPT-5.6 on, each `prompt_cache_key` has a cache of its own | One key for the requests that share a prefix, or none |
| `message_options` | An option of an earlier message changed | Leave earlier messages as they were |

## Nothing changed, and it still missed

| cause | what happened | what helps |
|---|---|---|
| `expired` | The entry had outlived its lifetime: 5 minutes or an hour on Claude, counted from the start of the last request that used it, 30 minutes or 12 hours on OpenAI, less on older models | Ask for the longer lifetime, if the breaks are regular. `cachetap plan` calculates if that pays |
| `pending` | The request was sent before the response to the one that writes the entry had begun | Wait for the first token of one request, then send the others |
| `lookback` | Claude looks back 20 positions from a breakpoint, and the entry ends further back than that | One more breakpoint in long turns, every 15 blocks or so |
| `after_breakpoint` | Requests have a beginning in common, but no breakpoint ends on it | A breakpoint at the end of the common part. cachetap names the block |
| `inside_block` | The common part ends in the middle of a block, as with a question right after a document | Split the block there, and mark the end of the first half |
| `unmarked` | From GPT-5.6 on: the entry is there, but this request has no breakpoint where it ends | Mark the same place in every request |
| `longer_ttl` | The request asks for a longer lifetime than the entry has, so the API writes all of it again | One lifetime for the common part |
| `no_cache_control`, `no_breakpoint` | A Claude request without `cache_control`, or an OpenAI one in explicit mode without a breakpoint | Add one |
| `below_minimum` | The prefix is shorter than what the model caches: 512 to 4,096 tokens on Claude, 1,024 on OpenAI | Nothing to fix |
| `provider` | By the rules, the entry should have been read, and it was not | Nothing in the request. Caches are best-effort. cachetap adds what could play a role, such as another API key: caches belong to a workspace |

One waste comes without a miss: from GPT-6.2 on, `instructions` are put after the input and billed in full with
every request. Send them as the first developer message. `cachetap plan` calculates what that saves.

## Earlier thinking was refused or left out

The newest models tie their thinking to the conversation it was written in. When you send it back, the API
compares everything before it, the tools and the system prompt included, with what stood there at that time.
So the mistakes that break a cache now also break the reasoning:

* Claude Opus 5.6, Sonnet 5.6 and Fable 5.2
  [refuse the request](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation)
  with status 400 and the words *The block is bound to a different conversation*. Some models before them can
  do that too.
* GPT-6.2 and later [leave out the reasoning](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged)
  and answer without it. Only a list in the response tells.

| cause | what happened | what helps |
|---|---|---|
| `bound` | Claude refused the request. cachetap looks up the request that the thinking was part of the answer to, and shows what has changed since | What helps against that change. If it is meant, as with a summary of your own, leave out all thinking after it, or let the API do that: `"block_binding": {"prefix_mismatch_behavior": "drop_block"}` in `thinking` (beta). cachetap then notes what was dropped |
| `thinking_gap` | A thinking block is missing between others | Send all of them back, or leave out the oldest, the newest or all of them, but none from in between |
| `thinking_dropped` | The thinking of earlier turns is not kept: older Claude models and GPT before 5.6 never keep it, others can be asked not to | Mostly nothing. If the request sets `clear_thinking`, `"keep": "all"` spares the cache; if it sets `reasoning.context` to `"current_turn"`, `"all_turns"` does |
| `withheld` | OpenAI left reasoning out of the prompt. cachetap shows the reason it gives: something earlier has changed, another model or organization wrote it, or it came with another `safety_identifier` | Only append, and keep model, organization and `safety_identifier` for a conversation |

## Cache entries that nobody reads

The report also counts the writes that no later request read. Claude, and OpenAI from GPT-5.6 on, charge 1.25
times the input price for a write (2 times for an hour on Claude, 2.5 times for 12 hours on OpenAI), so an
entry that nobody reads costs more than no cache at all. The last turn of a conversation always leaves one. If
most requests do, the breakpoint sits after something that is different in each of them.

## In Claude Code

Claude Code places the breakpoints itself, and appends what is new instead of changing what was there. Its
misses mostly come from what you do in a session, and cachetap's advice for it is about its settings, not about
requests that you cannot edit. [How Claude Code uses prompt caching](https://code.claude.com/docs/en/prompt-caching)
has the details.

| what cachetap shows | what was going on | what helps |
|---|---|---|
| `expired` | A break of more than five minutes. Claude Code asks for an hour by itself only where a Claude plan pays, and only for the main conversation | `promptCacheTtl` set to `1h` in its settings, `subagentPromptCacheTtl` for subagents. Before a long break, `/compact`: it costs little while the cache is warm |
| `model` | `/model`, `opusplan`, a fallback, or a skill that sets a model | Choose the model when a session starts. Subagents have caches of their own and can use another one |
| `thinking` | Another effort. Opus, Sonnet and Haiku 5.5, Fable 5.1 and later keep the cache within a running session | Choose it when a session starts, and resume with the same one |
| `speed` | `/fast` | Turn it on when a session starts |
| `tool_added`, `tool_removed`, `tool_changed` | An MCP server or a plugin came or went while tool search was off | Leave tool search on. Behind a proxy or gateway address it is on by itself since version 2.1.304; before that, set `ENABLE_TOOL_SEARCH=true` |
| `compaction` | `/compact`, or the automatic one | Expected. Run it between two tasks |
| `pending` | Subagents that started at the same moment | Expected. If they share a lot, let the first one start before the others |
| `bound` | Something between Claude Code and the API changes the requests | Update Claude Code, and look at the gateway |

Subagents are conversations of their own, so their first request is a new beginning and not a miss.

`cachetap run -- claude` changes nothing but the address. Claude Code treats every address of your own as a
gateway: with a version before 2.1.304, set `ENABLE_TOOL_SEARCH=true`, so that it sends what it sends without
cachetap.

## In Codex

`cachetap run -- codex` gives Codex the address as a setting for this run (`-c openai_base_url=…`), because it
does not read `OPENAI_BASE_URL`, and asks it not to compress its requests. Codex tries a WebSocket first;
cachetap turns that down, and Codex goes on over HTTP by itself.

* If your `config.toml` has an `openai_base_url`, give that address to cachetap with `--openai-upstream`. A
  `model_provider` of your own is not affected by `cachetap run`: point its `base_url` at `cachetap proxy`.
* With a ChatGPT plan, the requests go where Codex would send them. That part follows Codex's source code and was
  not tested with a real account.
* Another model or another `model_reasoning_effort` in the same conversation makes everything new (`model`,
  `settings`).
