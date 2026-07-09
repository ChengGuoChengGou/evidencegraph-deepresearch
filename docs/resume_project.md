# EvidenceGraph DeepResearch Agents 简历项目描述

## 项目名称

EvidenceGraph DeepResearch Agents：多源证据链深度研究 Agent 系统

## 一句话介绍

设计并实现一个面向长任务研究场景的 Deep Research Agent 系统，支持多轮检索、来源质量门控、证据卡片抽取、Claim Graph 证据链、LLM-as-Judge 测评、Trace 时间线和 Web Dashboard 回放。

## STAR 版项目经历

### Situation

传统大模型问答在复杂研究任务中容易出现来源不可追踪、低质量网页污染结论、执行过程不可观测、报告质量难评估等问题。为解决“能生成报告但不能证明报告可信”的痛点，设计一个可检索、可追溯、可测评、可复盘的 Deep Research Agent 系统。

### Task

负责系统核心链路设计与实现，将单次问答改造成长任务研究工作流，覆盖研究规划、真实检索、证据抽取、报告生成、自动测评和可视化回放，并保证项目结构轻量、可演示、适合简历讲解。

### Action

- 设计多阶段研究工作流，将一次研究任务拆解为研究计划生成、多 query 检索、来源质量筛选、上下文压缩、证据卡片抽取、Claim Graph 构建、报告生成、LLM-as-Judge 测评和 Trace 记录等阶段。
- 实现多 query 检索策略，根据研究计划生成多个搜索 query，对候选来源进行 URL 去重、质量评分和 Top-K 选择，降低单 query 搜索导致的证据覆盖不足。
- 实现 Source Quality 来源质量门控，对官方/学术/报告/权威媒体来源加权，对培训营销、转载聚合、薄内容来源降权，并将低质量来源从证据抽取链路中剔除。
- 设计 Evidence Card 结构，将非结构化网页内容抽取为 `claim / quote / source_url / confidence`，并构建 Claim Graph，把结论与支撑证据建立可追踪关系。
- 构建 Eval 测评模块，覆盖 Claim 支撑率、引用覆盖率、引用准确率 proxy、平均证据置信度、来源质量、搜索污染风险、LLM-as-Judge 总分、弱结论和缺失点分析。
- 实现 Trace 时间线机制，记录每个阶段的事件、payload 和耗时，支持定位长任务卡点并复盘 Agent 执行轨迹。
- 开发 FastAPI + Web Dashboard，支持创建后台研究任务、历史任务回放、报告/证据/Claim Graph/Eval/Trace/时间线多视图展示。
- 实现 mini benchmark runner，支持基于 JSONL 数据集批量运行研究任务，输出完成率、平均 Claim 支撑率、平均来源质量和平均 Judge 分。

### Result

- 系统已支持真实长任务执行，单次研究任务可生成标准研究报告、STORM-style 章节化长报告、证据卡片、Claim Graph、Eval 和 Trace 产物。
- 真实运行样例中完成 5 次 LLM 调用、7 张证据卡片抽取、9 个 Trace 阶段记录，生成约 9.8k 字符标准报告和约 18.5k 字符结构化长报告。
- Eval 指标在真实样例中达到引用准确率 proxy 1.0、平均来源质量 0.905，并能识别低质量来源数量、缺失点和弱结论。
- Dashboard 支持历史任务列表和时间线回放，最新任务 timeline 可统计总耗时约 191s、9 个执行阶段。
- 项目包含 17 条自动化测试，覆盖 API、Pipeline、来源筛选、Trace 时间线、Benchmark 和 Retriever 解析等核心模块。

## 简历 Bullet 版

- 设计并实现 Deep Research Agent 长任务工作流，将复杂研究任务拆解为研究规划、多 query 检索、来源质量门控、证据抽取、Claim Graph 构建、报告生成和自动测评等阶段。
- 实现多源检索与 Top-K 来源筛选，对候选网页进行 URL 去重、质量评分和低质量来源剔除，在真实样例中达到平均来源质量 0.905、低质量来源数 0。
- 设计 Evidence Card 与 Claim Graph 数据结构，将网页内容转化为可追踪证据链，支持从报告结论回溯到原始来源和证据片段。
- 构建 Eval 测评体系，覆盖引用准确率、Claim 支撑率、来源质量、搜索污染风险、LLM-as-Judge 评分、弱结论和缺失点分析。
- 实现 Trace 时间线与 Dashboard 回放能力，记录 Agent 每阶段事件、耗时和中间产物，支持长任务状态追踪与问题定位。
- 开发 mini benchmark runner，支持批量运行研究问题并统计完成率、平均 Claim 支撑率、平均来源质量和平均 Judge 分；项目核心链路通过 17 条自动化测试验证。

## 面试讲法

这个项目的重点不是“让大模型写一篇报告”，而是解决 Deep Research 的三个工程问题：

1. 来源是否可信：通过 Source Quality 对搜索结果去重、打分、降权和筛选。
2. 结论是否可追踪：用 Evidence Card 和 Claim Graph 把每个结论连接到证据。
3. 过程是否可观测：用 Trace 时间线、Eval 和 Dashboard 复盘长任务执行过程。

## 可量化指标

- 自动化测试：17 条。
- 真实样例 LLM 调用：5 次。
- 真实样例证据卡片：7 张。
- Trace 阶段：9 个。
- 标准报告长度：约 9.8k 字符。
- STORM-style 长报告长度：约 18.5k 字符。
- 引用准确率 proxy：1.0。
- 平均来源质量：0.905。
- 最新任务时间线总耗时：约 191s。
