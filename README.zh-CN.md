# cachetap

[![CI](https://github.com/lu666by/cachetap/actions/workflows/ci.yml/badge.svg)](https://github.com/lu666by/cachetap/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/cachetap)](https://pypi.org/project/cachetap/)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**找出提示词缓存（prompt cache）为什么没命中，以及每次没命中花了多少钱。**

[English](README.md)

cachetap 是一个本地代理，支持 Claude API、OpenAI API 和兼容 OpenAI 的推理服务。它记录 agent
发出的请求，按各家的缓存规则把这些请求重放一遍，然后逐条解释那些从缓存里读得比应有的少的请求：
提示词哪里变了、变成了什么，缓存条目是不是已经过期，请求是不是在它要读的条目可读之前就发出了，
以及这次未命中多花了多少钱。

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

<sub>这段输出来自测试套件里模拟的 Claude API（`tests/fake_upstream.py`），所以 token 数很小。
[CI 里的 `demo` 任务](.github/workflows/ci.yml)每次推送都会在 cachetap 后面跑一个真实模型。</sub>

## 在真实模型上

CI 里的 `demo` 任务在 CPU 机器上用 [nanoserve](https://github.com/lu666by/nanoserve) 部署
SmolLM2-135M，前面接上 cachetap，然后把 [`examples/agent_loop.py`](examples/agent_loop.py) 跑两遍：
第一遍把当前时间放在系统提示词里，第二遍放在最新一条消息里。各 6 轮，以下是第一次提交时的运行结果：

| 时间放在哪里 | 来自缓存的提示词 token | 首 token 延迟（第 2–6 轮） |
|---|---:|---:|
| 系统提示词 | 1.6% | 3.35–3.96 秒 |
| 最新一条消息 | 82.5% | 0.22–0.24 秒 |

第一遍的 5 次未命中，cachetap 给出的原因都是同一个：`messages[0].content` 里的时间戳变了。

## 为什么需要它

在大多数 Claude 模型上，缓存读取只收输入价格的十分之一（有些模型更低），OpenAI 上是一半或更低；
它还能缩短首个 token 的等待时间。但缓存失效是悄无声息的：系统提示词里的日期、换了键顺序序列化的
dict、用 set 拼出来的工具列表、一次并发扇出、超过 TTL 的停顿、离新内容超过 20 个块的断点——请求照样
成功，只是账单变高。API 会告诉你读了多少 token，不会告诉你为什么比预期的少。

cachetap 直接从流量里逐条回答这个问题。不用改代码，不用开启任何选项，也不用自己记录请求内容。

## 安装

需要 Python 3.10 或更高版本，唯一的依赖是 aiohttp。

```bash
pipx install cachetap
# 或者：pip install cachetap
```

## 使用

**包住一条命令。** `cachetap run` 在一个空闲端口上启动代理，为这条命令把 `ANTHROPIC_BASE_URL` 和
`OPENAI_BASE_URL` 指向它，每个请求打印一行，命令结束后打印报告：

```bash
cachetap run -- python agent.py
cachetap run -- npm test
cachetap run -- claude          # Claude Code 也读取 ANTHROPIC_BASE_URL
```

凡是读取这两个环境变量的程序都能用，包括官方的 Anthropic 和 OpenAI SDK 以及基于它们的工具。如果
命令原本就设置了 base URL（网关、本地服务），cachetap 会转发到那里。

**或者单独运行代理，让客户端指向它：**

```bash
cachetap proxy                                     # 监听 127.0.0.1:8787
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

用 `--anthropic-upstream` 和 `--openai-upstream` 转发到 `api.anthropic.com` 和 `api.openai.com/v1`
以外的地方：网关、vLLM、llama.cpp、Ollama。

**然后查看录制结果**（`cachetap.db`，或用 `--db` / `$CACHETAP_DB` 指定）：

| 命令 | 得到什么 |
|---|---|
| `cachetap report` | 按模型统计命中率、花费和损失；未命中按原因分组，按损失金额排序。可加 `--since 2h`、`--model sonnet`、`--requests 20`、`--json` |
| `cachetap explain [ID ...]` | 单个请求的详情：账单上的用量、规则预期读多少、与它本该复用的那个请求的差异，以及一张提示词结构图，标出断点、读取在哪里结束、前缀在哪里断开。不给 ID 时显示最近一次未命中 |
| `cachetap html -o cache.html` | 一个自包含的 HTML 报告，带逐请求的读取、写入、未缓存 token 图表 |
| `cachetap report --fail-under 60` | 缓存读取占提示词 token 的比例低于 60% 时以退出码 1 结束，可作为 CI 里的回归检查 |

## 能解释哪些原因

每次未命中归到一个原因：在所有适用的原因里，损失最大的那个。

| 原因 | 发生了什么 | 常见修法 |
|---|---|---|
| `timestamp`、`uuid`、`id`、`number` | 每次请求都会变的值出现在被缓存的前缀里 | 把它移到最后一个断点之后，放进最新一条消息 |
| `key_order`、`reordered` | 同样的 JSON，键或列表项的顺序变了 | 确定性地序列化（`sort_keys=True`，工具列表排序） |
| `tools_reordered`、`tool_added`、`tool_removed`、`tool_changed` | 工具列表变了。工具最先渲染，所以它后面的内容都读不到 | 一个对话里保持同一套工具 |
| `system`、`history_edited`、`edited`、`removed`、`structure` | 系统提示词或之前的消息被修改、截断或总结 | 只追加；只改最后一个断点之后的内容 |
| `model`、`speed`、`tool_choice`、`images`、`thinking`、`format` | 属于缓存键的参数变了 | 在一个对话里固定它 |
| `expired` | 条目超过了 TTL：从最后一次写入或读取它的请求开始算，5 分钟或 1 小时 | 让请求间隔保持在 TTL 内，或改用 1 小时 TTL |
| `pending` | 请求发出时，负责写入该条目的请求还没开始流式返回 | 先等一个请求的首个 token，再并发其余请求 |
| `lookback` | 每个断点都在它该找到的条目之后超过 20 个位置 | 在很长的轮次里加断点 |
| `after_breakpoint` | 多个请求共享前缀，但没有断点落在前缀末尾：断点放在了每次都不同的内容上，比如开启自动缓存后，共享文档后面跟着不同的问题 | 在共享部分的末尾放断点；cachetap 会指出是哪个块 |
| `no_cache_control` | Claude 请求里一个断点都没有 | 加上 `cache_control` |
| `below_minimum` | 前缀短于该模型的最小可缓存长度（Claude 为 512 到 4,096 token，OpenAI 为 1,024） | 不需要修 |
| `provider` | 按规则本该读到，服务方却没有提供 | 请求本身没有问题。cachetap 会附上它知道的线索：换了 API key（缓存按 workspace 隔离）、OpenAI 的路由情况 |

报告还会统计写入后没有任何请求读取的缓存条目。写入价格是输入价格的 1.25 倍（1 小时 TTL 为 2 倍），
没人读的条目就是额外开销；如果大多数请求都留下这样的条目，说明断点放在了每次都不同的内容之后。

## 工作原理

cachetap 为每个服务方维护一个缓存模型，由请求流驱动：

- **提示词按服务方的渲染顺序切成段**（Claude 是 tools、system、再到 messages，`tool_choice`、`thinking`
  等参数放在它们在缓存键里的位置），每个前缀有一个链式哈希。找最长的已缓存前缀就是在哈希上二分查找。
- **每个请求与它本该复用的那个更早的请求比较。** 那不一定是上一个请求：一份录制里有子 agent、重试和
  并发调用时，cachetap 按共享段的字节数选出最相似的更早提示词，并能发现更相似的那个属于另一个模型。
- **按事件顺序重放规则。** 请求开始时创建它的缓存条目，响应开始流式返回时条目变为可读，在最后一个
  使用它的请求开始后 5 分钟（或 1 小时）过期。断点、20 个位置的回看窗口（连续的 `tool_use` 块算一个
  位置，连续的 `tool_result` 块也算一个）、最多 4 个断点、自动缓存和各模型的最小长度都依据 Claude API
  文档；OpenAI 的 1,024 token 最小长度和 128 token 步长依据 OpenAI 文档。
- **以账单为准。** 提示词内部的 token 位置先按字节估算，再用每个响应的 usage 校准：账单上读取和写入的
  终点，把估算锚定在它们所在的断点上。服务方读得比规则允许的少时，cachetap 会明说，并让自己的缓存模型
  跟随账单，而不是跟随自己的预测。
- **一次未命中的损失**，是请求的实际花费与"读到所有本可读的内容"时的花费之差，按该模型的输入、缓存读取
  和缓存写入价格计算。

代理实时分析，报告则用同一套代码、按同样的顺序重放录制，所以两者结论一致。细节以及 cachetap 看不到
的东西，见 [docs/method.md](docs/method.md)。

## 支持范围

| 流量 | 采用的缓存规则 |
|---|---|
| Claude Messages API，`api.anthropic.com` 或任何提供 Claude 模型的网关 | Claude 的规则：断点、回看窗口、TTL、各模型最小长度 |
| OpenAI Chat Completions 和 Responses，`api.openai.com`、Azure OpenAI 或提供 OpenAI 模型的网关 | OpenAI 的规则：自动缓存、1,024 token 最小长度、128 token 步长 |
| 其他兼容 OpenAI 的服务：vLLM、SGLang、llama.cpp、Ollama、DeepSeek、[nanoserve](https://github.com/lu666by/nanoserve) | 普通前缀缓存 |

`--rules anthropic|openai|auto` 可以手动指定。支持流式和非流式响应、gzip、工具调用、图片、thinking，
以及两种 TTL。OpenAI 的流式响应默认不返回 usage，所以 cachetap 会替请求加上
`stream_options.include_usage`，并在客户端看到之前去掉多出来的那个数据块；`--no-inject` 可关闭此行为。
其余内容逐字节原样转发。

## 隐私

所有数据都留在本机。录制文件是一个 SQLite 文件，保存（压缩后的）请求和响应正文，因为解释未命中需要
原文。API key 从不保存：只存其 SHA-256 的前 8 位十六进制，用来区分不同的 key。代理默认只监听
127.0.0.1，除非传入 `--host`。不要把 `cachetap.db*` 提交进版本库；不愿意分享提示词的话，也不要分享录制
文件。

## 局限

- 提示词内部的 token 位置是估算值：在账单能确定的位置是精确的，中间按字节比例推算。原因判断是可靠的，
  解释里的 token 数是近似值。
- 规则依据各服务方公开的文档建模。服务方有文档之外的行为时，cachetap 会归为 `provider`，而不是去猜。
- thinking 配置被放在系统提示词之后。有些 Claude 模型把它渲染在 tools 和 system 之前，在这些模型上，
  thinking 的改动可能显示为 `provider`。
- 内置价格覆盖当前的 Claude 和 OpenAI 模型。其他模型用 `--prices prices.json` 提供价格；没有价格的模型
  以 token 数报告损失。
- 暂不支持：Batch API、OpenAI Realtime API、Gemini，以及 Bedrock 和 Vertex AI 的原生端点。

## 开发

```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check . && mypy src
```

测试让 agent 循环经过代理，访问一个假的上游服务（`tests/fake_upstream.py`）。这个假服务独立实现了
Claude 和 OpenAI 的缓存规则，用自己的方式计 token，所以 cachetap 的分析是和一个独立实现对照检验的，
而不是自己验证自己。测试覆盖上面列出的各种原因、实时分析与重放结果一致、流式数据原样透传，以及凭证
不会进入录制文件。

## 许可证

MIT
