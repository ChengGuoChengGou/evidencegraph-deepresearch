# EvidenceGraph DeepResearch

一个轻量级 Deep Research Agent 项目，基于 `langchain-ai/open_deep_research` 的 LangGraph 研究流程做二次改造，并接入 `Panniantong/Agent-Reach` 风格的多源互联网能力层。项目面向中文研究任务执行 Agent-Reach / Exa 真实搜索、网页正文抽取、LLM 证据综合，并输出报告、证据卡片、Claim Graph、Trace 和 Eval 测评结果。

## 项目定位

这个项目不是把多个开源仓库完整堆在一起，而是选择 `langchain-ai/open_deep_research` 作为主底座，保留它的研究 Agent 流程语义：

```text
clarify_question -> write_research_brief -> retrieve_sources -> compress_context
-> build_evidence_cards -> build_claim_graph -> final_report_generation -> evaluate
```

在此基础上新增更适合简历展示的工程模块：

- `Retriever`：默认使用 Agent-Reach / Exa 真实检索，保留 Demo 测试来源。
- `Web Extractor`：抓取网页正文，过滤脚本、导航和页面噪声。
- `LLM Synthesizer`：使用 OpenAI-compatible Chat Completions 生成研究计划、证据卡片和带引用报告。
- `Evidence Cards`：把真实来源整理成可追溯证据卡片。
- `Claim Graph`：用 claim/evidence/supports 表达结论与证据关系。
- `STORM-style Report`：参考 STORM 的 knowledge curation 思路，先组织章节大纲，再按章节生成带引用长报告。
- `Eval`：参考 Tongyi DeepResearch / Deep Research Bench / GPT Researcher / STORM / Agent-Reach，输出基础指标、引用评测、LLM-as-Judge、研究轨迹、搜索污染风险和 benchmark reference。
- `Trace`：记录每个研究阶段的执行事件。
- `Web Dashboard`：中文界面，一键创建研究任务并查看报告和中间产物。

## 代码来源

复用源码放在：

```text
vendor_src/open_deep_research/
```

当前复制并保留的上游文件包括：

- `deep_researcher.py`
- `state.py`
- `prompts.py`
- `configuration.py`
- `utils.py`
- `langgraph.json`
- `LICENSE`

同时保留 Agent-Reach 的关键源码在：

```text
vendor_src/agent_reach/
```

当前使用它的设计和源码作为 Retriever 层参考，重点复用 `channels/web.py`、`channels/exa_search.py`、`channels/base.py` 的通道抽象和 Exa/Jina Reader 路线。

本地代码在 `src/evidencegraph_dr/` 中做轻量适配，把上游 Open Deep Research 的长流程压缩成一个更容易运行、测试和讲清楚的中文 Deep Research 项目。

## 项目结构

```text
src/evidencegraph_dr/
  api.py          FastAPI 接口和中文 Dashboard
  main.py         Uvicorn 启动入口
  models.py       Run、TraceEvent、EvidenceCard 数据模型
  pipeline.py     Deep Research 主执行链路
  retriever.py    Demo / DuckDuckGo 检索器
  storage.py      运行状态、JSON artifact、Trace 读写
  workflow.py     LangGraph 工作流定义和上游复用说明
  eval.py         Benchmark/Judge/Citation/Trajectory/Leakage 测评模块

artifacts per run/
  report.md        标准 Deep Research 报告
  storm_report.md  STORM-style 章节大纲报告
  eval.json        Benchmark/Judge/Citation/Trajectory/Leakage 测评结果

tests/
  test_api.py
  test_agent_reach_retriever.py
  test_pipeline.py
  test_workflow.py

eval_data/
  mini_deepresearch_zh.jsonl

vendor_src/
  open_deep_research/
```

## 启动

真实模式需要配置 OpenAI-compatible 环境变量：

需要设置这些环境变量：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_MODEL`

并配置 Agent-Reach 推荐的 Exa MCP：

```powershell
mcporter config add exa https://mcp.exa.ai/mcp
mcporter list exa --schema
```

```powershell
cd D:\application\evidencegraph-open-deep-research
uv run uvicorn evidencegraph_dr.main:app --app-dir src --host 127.0.0.1 --port 8892
```

打开：

```text
http://127.0.0.1:8892/dashboard
```

## 测试

```powershell
cd D:\application\evidencegraph-open-deep-research
uv run pytest -q
```

## 面试讲法

一句话：

> 我基于 LangChain 官方的 Open Deep Research 做了一个轻量级中文 Deep Research Agent，把原项目的 LangGraph 研究流程抽出来，并参考 Agent-Reach 接入 Exa/Jina Reader 互联网能力层，完成真实搜索、网页正文抽取、LLM 证据综合、Claim Graph、Eval 测评和 Trace 可视化 Dashboard。

重点讲三件事：

- 不是普通 RAG：它有研究计划、真实检索、网页抽取、上下文压缩、证据综合、报告生成、证据图和测评闭环。
- 不是纯调包：保留上游源码作为 `vendor_src`，本地做统一的数据模型、执行链路和可视化产物。
- 适合长任务：每次运行都会沉淀 run state、trace、sources、evidence cards、claim graph、eval 和 report。
- Eval 不只是 Claim 支撑率：它参考 Tongyi DeepResearch 的 benchmark evaluation / Pass@K 思路，增加 LLM-as-Judge、Citation Accuracy Proxy、Trajectory Eval 和 Search Leakage Risk。
- 报告不只有一种：除标准 Deep Research 报告外，还生成 STORM-style Outline Report，用于展示章节大纲、章节正文和参考资料。
