<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/banner-zh-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/banner-zh-light.png" width="846" alt="cachetap：找出是哪一行弄坏了提示词缓存，花了你多少钱">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/lu666by/cachetap/actions/workflows/ci.yml"><img src="https://github.com/lu666by/cachetap/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/cachetap/"><img src="https://img.shields.io/pypi/v/cachetap" alt="PyPI"></a>
  <a href="https://pypi.org/project/cachetap/"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-blue" alt="Python 3.10 至 3.13"></a>
  <a href="https://github.com/lu666by/cachetap/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="许可证：MIT"></a>
</p>

<p align="center"><a href="https://github.com/lu666by/cachetap/blob/main/README.md">English</a> · <b>简体中文</b></p>

提示词缓存失效时，没有任何提示。系统提示词里写了当前时间，工具列表换了顺序，中间停了六分钟：请求照样成功，回答照样正确，只是同一段提示词的价格变成了 **25 倍**。每百万 token，[Claude Opus 5.6](https://platform.claude.com/docs/en/about-claude/pricing) 从 0.20 美元变成 5 美元，[GPT-6.3 Astra](https://developers.openai.com/api/docs/pricing) 从 0.40 美元变成 10 美元。账单会告诉你从缓存读了多少 token，不会告诉你为什么没有读到更多。

**cachetap 告诉你是哪一行弄坏了缓存、多花了多少钱、怎么改最省。** 它是跑在你自己电脑上的一个代理，支持 Claude API、OpenAI API 和兼容 OpenAI 的推理服务。代码不用改；请求原本发给谁，现在还是只发给谁。

```bash
uvx cachetap demo               # 先看效果：不要密钥，五秒钟
uvx cachetap run -- claude      # 或者：codex、python agent.py、npm test ……
```

不想装，也可以[**在浏览器里直接看一份示例报告**](https://lu666by.github.io/cachetap/)（英文）。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/run-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/run-light.png" width="846" alt="演示的终端输出，每个请求一行。第 6 个请求没读到缓存，多花了 9 美分：系统提示词里的时间变了，下面列出新旧两段文字和改法。第 12 个请求没读到缓存，多花了 20 美分：停了 12 分钟，缓存条目已经过期。">
  </picture>
  <br>
  <sub>演示的一部分。里面的 agent 和它调用的 API 是虚构的，cachetap 是真的。运行后会留下录制文件 <code>cachetap-demo.db</code>，后面的命令都可以拿它来试。</sub>
</p>

## 它能告诉你什么

**到底是哪段文字变了。** cachetap 保存了你的请求，所以能把提示词的新旧两个版本放在一起，标出这次没读到缓存的代价，以及缓存断在哪里：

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

**该改什么，能省多少。** `cachetap plan` 修改录下来的请求，按服务商的规则重放一遍：把时间挪走会怎样，工具固定一个顺序会怎样，断点换个位置会怎样，缓存留 5 分钟还是 1 小时更划算。它选出最便宜的方案，并告诉你具体怎么改。在此之前，它会先把原样的请求重放一遍，和你的真实账单对一下，这样你就知道后面的数字能信几分。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/plan-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/plan-light.png" width="846" alt="cachetap plan 对演示的输出。原样的提示词花了 96 美分，按规则算出来的和账单一致。把时间移出系统提示词省 41%，缓存条目保留一小时再省 5%。下面写着请求具体要改哪里。">
  </picture>
</p>

**提示词一个字没变，为什么也读不到。** 条目过期了，并发的请求发得太早，条目在断点前 20 个块以外，服务商自己没按规则来：[四十多种原因](https://github.com/lu666by/cachetap/blob/main/docs/causes.md)（英文），每一种都标明多花了多少钱、该怎么办。

**API 为什么报错 “The block is bound to a different conversation”。** 遇到同样的改动，最新的模型不只是多收钱。Claude Opus 5.6、Sonnet 5.6 和 Fable 5.2 会[直接拒绝请求](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation)，只要它们之前思考时看到的内容和现在对不上；GPT-6.2 及以后的模型会[丢掉自己之前的推理](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged)，而且不报错。cachetap 会指出那段思考写下之后有什么变了，以及哪些推理被丢掉了。

**汇总成一页。** `cachetap html` 生成一个网页文件，可以直接发给同事：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/report-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/cachetap/main/docs/assets/report-light.png" width="846" alt="演示的网页报告：13 个请求，49.1% 的 token 读自缓存，花费 97 美分，其中 59 美分亏在 4 次未命中上。图表逐个请求画出读缓存和写缓存的量，并标出每次未命中的代价。下面的表格列出两种原因和改法。">
  </picture>
</p>

**改好之后会不会又坏。** 在 CI 里运行 `cachetap report --fail-under 60`：读自缓存的提示词 token 不到 60% 就报错，免得下一个写进系统提示词的时间被带上线。

## 快速开始

```bash
pipx install cachetap        # 或者：uv tool install cachetap、pip install cachetap
```

**包住一条命令。** `cachetap run` 启动代理，只让这一条命令走代理，每个请求打印一行，结束时给出报告：

```bash
cachetap run -- python agent.py     # 用 Anthropic 或 OpenAI SDK 写的任何程序
cachetap run -- claude              # Claude Code
cachetap run -- codex               # Codex
```

Claude Code 和 Codex 会占满整个终端，所以这时不逐行打印，等你退出后再给出报告。

**或者让代理一直开着**，把你的程序指过去：

```bash
cachetap proxy                      # 监听 127.0.0.1:8787
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

如果你用的是网关、中转站或自己的推理服务，用 `--anthropic-upstream` 或 `--openai-upstream` 写上它的地址。在 PowerShell 里这样设置变量：`$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8787"`。

**然后查录下来的数据**，默认存在 `cachetap.db`：

| 命令 | 回答的问题 |
|---|---|
| `cachetap report` | 从缓存读了多少，花了多少，亏了多少，为什么？ |
| `cachetap explain [ID]` | 这个请求出了什么事？不写 ID 就看最近一次未命中 |
| `cachetap plan` | 该改什么，能省多少？ |
| `cachetap html -o cache.html` | 同样的内容，做成一个网页 |

第一条和第三条加 `--json` 可以给脚本用；`--since 2h` 和 `--model opus` 用来筛选请求。`plan` 的 JSON 里有一项 `error`，是按规则推算的费用和真实账单差多少：0.05 就是推算得高了 5%。脚本可以先看它，再决定信不信后面的节省数字。

## 缓存通常是怎么坏的

| cachetap 发现了什么 | 怎么办 |
|---|---|
| 提示词开头附近有时间、ID 或计数器 | 放进最新一条消息，排在最后一个断点后面，以后也别再动它 |
| 工具或 JSON 的键每次顺序都不一样 | 按固定顺序序列化 |
| 对话进行到一半，多了或少了工具 | 一个对话从头到尾用同一套工具 |
| 停顿超过了条目的有效期：Claude 默认 5 分钟，可以要求 1 小时 | 经常停顿就用更长的有效期；划不划算，`cachetap plan` 会算 |
| 十个开头相同的请求同时发出 | 先发一个，等它返回第一个 token，再发其余的 |
| 共同内容的末尾没有断点 | 加一个；cachetap 会指出加在哪个块上 |
| 同一个对话里换了模型、`tool_choice` 或思考强度 | 保持不变，或者另开一个对话 |

[全部原因的细节，以及在 Claude Code 里分别意味着什么](https://github.com/lu666by/cachetap/blob/main/docs/causes.md)（英文）

## 这些数字可信吗

* **以账单为准。** cachetap 用各家公开的规则重放你的请求，并用每次响应里的用量校正自己。服务商读得比规则允许的少，它会直说，不会怪到你的提示词头上。
* **测试有第二份意见。** 测试里的账单来自另一份 Claude 和 OpenAI 规则的实现，它和 cachetap 没有共用一行代码。[`benchmarks/plan.py`](https://github.com/lu666by/cachetap/blob/main/benchmarks/plan.py) 拿 19 种会话做实验：把 `cachetap plan` 改过的请求交给它计费，和承诺的花费最多相差 4%。
* **真实的 Claude Code 和 Codex 跑过。** 对面是一个按同样规则计费的替身 API：恢复会话、子 agent、`/compact`、换模型、换思考强度、中途接入或断开 MCP 服务器，都试过。
* **CI 里有真实模型。** 一个小 agent 和 SmolLM2-135M 对话，时间一次写在系统提示词里，一次写在最新的消息里：

  | 时间写在哪里 | 读自缓存的提示词 token | 首个 token 的等待时间（第 2 到 6 轮） |
  |---|---:|---:|
  | 系统提示词 | 1.6% | 2.65 到 2.97 秒 |
  | 最新的消息 | 82.5% | 0.16 到 0.18 秒 |

  然后，把第一次的录制按 `cachetap plan` 的方案改好，重新发给一台缓存是空的服务器。原来要处理 9,791 个 token，现在只要 1,915 个，而 plan 事先算出来的是 1,925 个。

[重放是怎么做的，有哪些看不到的地方](https://github.com/lu666by/cachetap/blob/main/docs/method.md)（英文）

## 和同类工具比

做这件事的好工具不止一个。下表是它们各自文档里的说法（2026 年 12 月）：

| | 未命中时给你看什么 | 怎么帮你改 | 保存什么 |
|---|---|---|---|
| **cachetap** | 新旧两段原文，四十多种原因之一，多花的钱 | 算出每种改法、每组断点、每种有效期下，你这些请求会花多少钱 | 请求和回答，在你的电脑上 |
| [Claude](https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics) 和 [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching/diagnostics) 自带的诊断 | 变的是哪一部分：模型、工具、系统提示词、消息或某个参数 | 每一部分有一条建议 | 指纹，在服务商那里 |
| [prefixwise](https://github.com/tejachavali/prefixwise) | 变的是哪个块，19 种原因之一，多花的钱 | 请求发出途中自动修正工具顺序和断点 | 哈希和计数 |
| [cacheplan](https://github.com/shamiksaharcciit-oss/cacheplan) | 前缀断在哪里，那里变了什么 | 预测不开缓存、自动缓存、重新安排断点、挪走变化的内容各要花多少钱，每种有效期都算；可以拿真实 API 核对 | 请求，在你的电脑上，可以把文字打乱再存 |
| [llmtap](https://github.com/AshishAgrawal101/llmtap) | 新旧两段原文，多花的钱 | 给可能的省钱办法排序；Claude 请求一个断点都没有时自动加上 | 请求和回答，在你的电脑上 |
| [PrefixLens](https://github.com/bearcatty/prefixlens) | 新旧两段原文，多花的钱 | 算出三种改法一共能省多少 | 请求，在你的 Mac 上 |

API 自带的诊断不用装任何东西，只要每次请求带上前一个响应的 ID。prefixwise 和 cachetap 最像，而且有几点走在前面：它的自动修正在真实模型上测量过，能直接读 Claude Code 和 Codex 本来就在写的日志，支持 Gemini 以及 vLLM、SGLang 的缓存事件，也不保存提示词。cacheplan 做的事和 `cachetap plan` 一样，而且已经在真实的 Claude API 上证明了预测有多准：和账单相差不到两个百分点；它还能读 Langfuse 等追踪工具导出的数据。llmtap 还能限制花费、拦截泄露的密钥，并用自己的缓存回答重复的请求。

cachetap 适合想看到原文、并且想在动手之前就知道改了值不值的时候。它对规则了解得很细，包括 20 个块的回溯、并发请求和最小长度；它先让你看这些规则能不能解释你的账单，再拿各种改法互相比较。最新模型拒绝或丢掉的思考，它也能解释。

## 支持什么

| 流量 | 按什么规则分析 |
|---|---|
| Claude Messages API，直连，或经过网关、中转站 | 断点、回溯、5 分钟和 1 小时有效期、最小长度 |
| OpenAI Chat Completions 和 Responses，直连、Azure，或经过网关、中转站 | GPT-5.6 及以后：断点，30 分钟和 12 小时有效期；更早的模型：自动缓存 |
| vLLM、SGLang、llama.cpp、Ollama、DeepSeek、[nanoserve](https://github.com/lu666by/nanoserve) 等兼容 OpenAI 的服务 | 普通的前缀缓存 |

vLLM 和 SGLang 默认不报告从缓存读了多少，启动时要加上 `--enable-prompt-tokens-details` 或 `--enable-cache-report`。

## 隐私

所有数据都留在你的电脑上。录制文件是一个 SQLite 数据库，里面有完整的请求和回答，因为解释未命中需要原文，请像对待提示词本身一样保管它。在 Linux 和 macOS 上，新建的录制文件只有你自己的用户能读。凭据在写入之前就会去掉：请求头和网址里的 API 密钥、代理地址里的密码、请求里交给 MCP 服务器的令牌。每个密钥只留下 SHA-256 的前 8 位十六进制数字，用来区分不同的密钥。代理默认只监听 127.0.0.1。

请求和回答都逐字节原样转发，只有一个例外：OpenAI 的 Chat Completions 流式响应，只有请求里要求了才会报告用量。如果你的请求没有要求，cachetap 会替你加上，再把多出来的那一小段从回答里去掉。`--no-inject` 可以关掉这个行为。

## 局限

* **规则来自 2026 年 12 月的官方文档。** 它们和另一份独立实现核对过，也和一台运行开源模型的真实服务器（[nanoserve](https://github.com/lu666by/nanoserve)）核对过，但还没有用密钥在真实的 Claude 和 OpenAI API 上测试过。`cachetap plan` 会显示规则和你的账单差多少；如果超过百分之几，欢迎[提 issue](https://github.com/lu666by/cachetap/issues)。
* **提示词内部的位置是估算的。** 账单只能确定其中几个点，其余按比例推算。原因可靠，解释里的 token 数是近似值。
* **plan 只算花费，不管回答会不会变。** 挪动文字可能影响回答，改完请自己测一下。
* **内置的价格**覆盖当前的 Claude 和 OpenAI 模型，其他模型用 `--prices prices.json` 补充；没有价格时，损失用 token 数表示。
* **录制文件会变大。** 带图片的长会话可能有几百 MB，用完可以删掉。
* **暂不支持：** Batch API、WebSocket 和 Realtime API、Gemini，以及 Bedrock 和 Vertex AI 的原生接口。

## 文档

* [全部原因](https://github.com/lu666by/cachetap/blob/main/docs/causes.md)（英文）：每一种该怎么办，在 Claude Code 里能做什么
* [方法说明](https://github.com/lu666by/cachetap/blob/main/docs/method.md)（英文）：重放和 plan 怎么算，有什么前提，怎么测试的
* [更新日志](https://github.com/lu666by/cachetap/blob/main/CHANGELOG.md)（英文）

参与开发：

```bash
git clone https://github.com/lu666by/cachetap && cd cachetap
pip install -e ".[dev]"
pytest
```

## 许可证

[MIT](https://github.com/lu666by/cachetap/blob/main/LICENSE)
