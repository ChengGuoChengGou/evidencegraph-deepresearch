# 简历项目写法

## 项目名称

EvidenceGraph DeepResearch：基于 LangGraph 的多阶段深度研究 Agent

## 简历描述

基于 `langchain-ai/open_deep_research` 改造实现中文 Deep Research Agent，复用其 LangGraph 研究流程和 Prompt/State 设计，构建“研究计划 - 检索 - 上下文压缩 - 证据卡片 - Claim Graph - 报告生成 - Eval 测评 - Trace 可视化”的完整链路。系统支持 Demo / DuckDuckGo Retriever，能够为长任务研究生成可追溯报告，并通过 Web Dashboard 查看来源、证据链、Claim 支撑关系、执行轨迹和测评指标。

## 技术栈

- Python 3.12
- FastAPI
- LangGraph
- Pydantic
- DuckDuckGo Search / ddgs
- Pytest
- HTML/CSS/JavaScript

## 可以写进简历的工作点

- 基于 Open Deep Research 的 LangGraph 流程进行轻量化改造，抽象出 `clarify -> brief -> retrieve -> compress -> report -> evaluate` 多阶段研究链路。
- 设计 Evidence Card 和 Claim Graph 数据结构，将非结构化来源转成“证据 - 结论 - 支撑关系”的可追溯图谱。
- 实现 Trace 事件记录机制，按阶段记录研究任务执行过程，便于长任务观测、调试和复盘。
- 增加 Eval 测评模块，统计 Claim 支撑率、引用覆盖率、证据数量和来源多样性。
- 实现中文 Web Dashboard，支持创建研究任务、查看报告、来源、证据卡片、Claim Graph、Trace 和 Eval。
- 编写 API / Pipeline / Workflow 自动化测试，保证核心链路可重复运行。

## 面试展开

### 为什么做这个项目

普通 RAG 更像“问答”，但 Deep Research 更像“长任务研究”。我希望项目能体现 Agent 的规划、检索、证据组织、结果生成和测评闭环，所以选择 Open Deep Research 作为底座，再补上证据链和观测能力。

### 和原开源项目的关系

原项目提供了成熟的 Open Deep Research 思路和 LangGraph 流程。我保留了它的核心源码在 `vendor_src/open_deep_research`，本地代码主要做轻量适配：统一数据模型、简化运行依赖、增加中文 Dashboard、Evidence Card、Claim Graph、Trace 和 Eval。

### 技术难点

- 如何把长研究任务拆成可观测的阶段。
- 如何让每条结论能回溯到来源。
- 如何用简单指标评估报告是否有证据支撑。
- 如何在复用开源代码的同时，让项目结构保持轻量、可运行、好讲。

### 可以进一步扩展

- 接入真实 LLM 生成研究 brief 和最终报告。
- 接入 Firecrawl、Tavily、SearXNG 等 Retriever。
- 把 Claim Graph 做成可交互图谱。
- 增加更严格的事实一致性和引用质量测评。
