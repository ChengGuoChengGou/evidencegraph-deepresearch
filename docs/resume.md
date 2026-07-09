# EvidenceGraph DeepResearch 项目说明

## 项目名称

EvidenceGraph DeepResearch：多源证据链深度研究系统

## 项目简介

EvidenceGraph DeepResearch 用于处理复杂问题研究任务。用户输入研究问题后，系统会自动完成研究计划生成、资料检索、来源筛选、证据抽取、报告生成、结果测评和执行轨迹记录。

系统的核心特点是把研究过程结构化。它不仅输出最终报告，还会保存来源、证据卡片、证据链图、测评结果和 Trace 时间线，使研究结论可以被追溯和复盘。

## 功能组成

- **研究计划生成**：根据用户问题生成研究方向、子问题和检索 query。
- **多源资料检索**：围绕多个 query 获取候选资料，并对结果进行合并去重。
- **来源质量筛选**：对资料来源进行质量评分，优先保留高可信来源，降低低质量页面影响。
- **证据卡片抽取**：从资料中抽取结构化证据，记录结论、引用片段、来源地址和置信度。
- **Claim Graph 构建**：将研究结论与证据连接起来，形成可追踪的证据链关系。
- **报告生成**：生成标准研究报告和章节化长报告。
- **自动测评**：从引用准确率、证据覆盖率、来源质量、弱结论和缺失点等维度评估结果。
- **Trace 时间线**：记录每个阶段的执行事件和耗时。
- **Dashboard 展示**：支持历史任务回放，并展示报告、来源、证据卡片、证据链图、测评和时间线。
- **Benchmark Runner**：支持批量运行研究问题并汇总测评指标。

## 技术组成

- Python 3.12
- FastAPI
- Pydantic
- LangGraph
- OpenAI-compatible Chat Completions
- Exa 检索服务
- Pytest
- HTML / CSS / JavaScript

## 产物沉淀

每次运行会生成：

```text
run_state
trace
sources
compressed_context
evidence_cards
claim_graph
eval
report
storm_report
```

## 项目效果

- 支持真实研究任务执行。
- 支持后台长任务运行和历史任务查看。
- 支持多 query 检索、来源质量门控和 Top-K 来源筛选。
- 支持证据卡片和 Claim Graph 证据链生成。
- 支持标准报告和章节化长报告生成。
- 支持 Eval 测评和 Trace 时间线展示。
- 当前包含 17 条自动化测试。
