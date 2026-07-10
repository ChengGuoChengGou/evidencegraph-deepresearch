# EvidenceGraph DeepResearch

EvidenceGraph DeepResearch 是一个面向复杂问题研究的多源深度研究系统。用户输入研究问题后，系统会自动完成问题拆解、资料检索、来源筛选、证据抽取、结论组织、报告生成和质量测评，并通过 Web Dashboard 展示完整研究过程和结果。

系统的核心目标不是只生成一段回答，而是让研究过程可追踪、结论可回溯、来源可评估、结果可复盘。

## 核心流程

```text
研究问题输入
-> 研究计划生成
-> 多 query 资料检索
-> 来源去重与质量筛选
-> 网页内容压缩
-> 证据卡片抽取
-> 证据链图构建
-> 研究报告生成
-> 自动测评
-> 执行轨迹记录
```

## 功能模块

- **研究任务编排**：将一次复杂研究任务拆分为规划、检索、压缩、证据抽取、报告生成和测评等阶段。
- **多源检索**：根据研究问题生成多个检索 query，获取候选资料，并对结果进行合并与去重。
- **来源身份与去重**：按规范化 URL 生成稳定来源 ID，合并多 Query 命中的同一网页，并保留发现该来源的 Query 和检索轮次。
- **网页正文读取**：入选来源优先通过 Jina Reader 获取正文，失败时降级为直接 HTML 提取，最终保留搜索摘要。
- **来源质量门控**：对资料来源进行质量评分，优先保留官方报告、权威媒体、学术或数据类来源，降低营销页、转载页和低质量内容的影响。
- **证据卡片**：从资料中抽取结构化证据，记录结论、引用片段、来源地址和置信度。
- **证据链图**：将研究结论和支撑证据连接起来，形成可追踪的 Claim-Evidence 关系。
- **报告生成**：生成标准研究报告和章节化长报告，包含核心结论、证据表、风险分歧、行动建议和资料来源。
- **自动测评**：从引用准确性、证据覆盖率、来源质量、结论完整度、缺失点和弱结论等维度评估报告质量。
- **Trace 时间线**：记录任务每个阶段的执行事件、耗时、输入输出和中间产物。
- **Web Dashboard**：支持创建研究任务、查看历史任务，并展示报告、来源、证据卡片、证据链图、测评结果和执行时间线。
- **Benchmark Runner**：支持使用 JSONL 数据集批量运行研究任务，汇总完成率、平均来源质量和平均测评分。

## 项目结构

```text
src/evidencegraph_dr/
  api.py                 FastAPI 接口和 Web Dashboard
  main.py                Uvicorn 启动入口
  models.py              Run、TraceEvent、EvidenceCard 数据模型
  pipeline.py            深度研究主执行链路
  retriever.py           检索入口
  agent_reach_retriever.py
                          真实检索适配
  source_quality.py      来源质量评分、去重和 Top-K 筛选
  trace_timeline.py      Trace 时间线聚合
  benchmark.py           批量测评 runner
  storage.py             运行状态、JSON artifact、Trace 读写
  eval.py                自动测评模块
  workflow.py            研究工作流描述

tests/
  test_api.py
  test_agent_reach_retriever.py
  test_pipeline.py
  test_source_selection.py
  test_trace_timeline.py
  test_benchmark.py
  test_workflow.py

eval_data/
  mini_deepresearch_zh.jsonl
```

## 运行产物

每次研究任务都会沉淀一组可复盘产物：

```text
run_state.json
trace.jsonl
workflow.json
research_brief.json
sources.json
compressed_context.json
evidence_cards.json
claim_graph.json
eval.json
report.md
storm_report.md
```

## Dashboard

Dashboard 支持：

- 创建研究任务
- 后台执行长任务
- 查看历史任务
- 查看标准研究报告
- 查看章节化长报告
- 查看来源列表
- 查看证据卡片
- 查看 Claim Graph
- 查看 Eval 测评结果
- 查看 Trace 原始记录
- 查看阶段耗时时间线

启动后访问：

```text
http://127.0.0.1:8892/dashboard
```

## 运行方式

需要设置这些环境变量：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_MODEL`

配置真实检索服务：

```powershell
mcporter config add exa https://mcp.exa.ai/mcp
mcporter list exa --schema
```

启动服务：

```powershell
cd D:\application\evidencegraph-open-deep-research
uv run uvicorn evidencegraph_dr.main:app --app-dir src --host 127.0.0.1 --port 8892
```

## 测试

```powershell
uv run pytest -q
```

当前测试覆盖 API、Pipeline、Retriever 解析、来源筛选、Trace 时间线、Benchmark 和工作流描述等核心模块。

## 当前效果

真实运行样例中，系统可以完成：

- 生成研究计划
- 完成多源检索和来源筛选
- 抽取 7 张证据卡片
- 构建 Claim Graph
- 生成约 9.8k 字符标准研究报告
- 生成约 18.5k 字符章节化长报告
- 记录 9 个 Trace 阶段
- 输出 Eval 测评结果

样例指标：

```text
LLM 调用次数：5
证据卡片数量：7
Trace 阶段数：9
引用准确率 proxy：1.0
平均来源质量：0.905
时间线总耗时：约 191s
自动化测试：17 条
```
