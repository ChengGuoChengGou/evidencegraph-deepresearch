# LangGraph Runtime V1 设计

## 目标

把当前顺序执行的 `EvidenceGraphPipeline` 改造成真实运行研究节点的 LangGraph 多 Agent 运行时，同时保持现有检索、网页正文、证据卡片、报告、Eval 和 Dashboard 产物兼容。

本阶段完成后，系统应具备以下能力：

- Supervisor 根据研究问题拆分多个独立研究单元。
- Researcher 子图并行执行搜索、网页读取和研究结果压缩。
- Supervisor 根据已有发现判断是否需要追加研究轮次。
- 每次运行使用 SQLite Checkpoint 保存图状态。
- 任务可以在节点边界暂停，并可从最近 Checkpoint 恢复。
- Trace 能区分 Supervisor、Researcher、工具调用、预算变化和错误。
- 现有报告、证据链和 Eval 继续生成，不在本阶段重写报告算法。

## 当前基线

当前项目已经完成检索与证据 V1：

- URL 规范化和稳定 `source_id`。
- 多 Query 重复来源合并。
- Agent-Reach / Exa 真实搜索。
- Jina Reader、直接 HTML、搜索摘要三级降级。
- 来源正文、哈希、提取方式和抓取时间持久化。
- 29 条自动化测试通过。

当前主要问题是：

- `workflow.py` 编译的节点只写入布尔标记，没有执行研究逻辑。
- `pipeline.py` 在一个方法中顺序调用所有阶段。
- 检索 Query 固定取前三个，不会根据研究结果继续追问。
- 没有真实 Supervisor、Researcher 或并行研究单元。
- 后台线程失败后只能重新运行整个任务。
- Trace 只记录阶段事件，不能表达 Agent、工具、轮次和父子关系。

## 范围

### 本阶段包含

- 真实 LangGraph 主图。
- Supervisor 子图。
- Researcher 子图。
- `Send` 并行研究单元。
- 研究预算和终止条件。
- SQLite Checkpoint。
- 暂停、恢复、取消的运行控制。
- Agent 与工具级 Trace。
- 现有 Pipeline 外部接口兼容。

### 本阶段不包含

- WebWeaver 动态大纲。
- STORM 分章节 Writer。
- DeepResearch Bench FACT 语义引用验证。
- 多 Claim 的 `supports/contradicts/unknown` 图。
- Redis、Celery 或独立任务队列。
- React 前端重写。
- 向量数据库或 Embedding 检索。

这些能力分别进入后续 `Dynamic Outline V1` 和 `Citation Eval V1`。

## 上游源码依据

### Open Deep Research

仓库：`langchain-ai/open_deep_research`，MIT，调研提交 `408da44`。

直接复用和适配：

- `src/open_deep_research/state.py`
  - `ConductResearch`
  - `ResearchComplete`
  - `AgentState`
  - `SupervisorState`
  - `ResearcherState`
  - State Reducer 设计
- `src/open_deep_research/configuration.py`
  - 研究并发、Supervisor 轮次、Researcher 工具调用轮次配置
- `src/open_deep_research/deep_researcher.py`
  - Supervisor 工具调用循环
  - Researcher 工具调用循环
  - 研究压缩与终止条件
- `src/legacy/multi_agent.py`
  - `Command(goto=[Send(...)])` 并行派发模式
- `tests/supervisor_parallel_evaluation.py`
  - Checkpointer、`thread_id` 和并行度测试方法

### MiroThinker

仓库：`MiroMindAI/MiroThinker`，Apache-2.0，调研提交 `1c4253f`。

选择性复用和适配：

- `apps/miroflow-agent/src/logging/task_logger.py`
  - Agent、工具、步骤、状态和元数据日志结构
- `apps/miroflow-agent/src/core/orchestrator.py`
  - 重复 Query 检测
  - 最大轮次与连续失败保护
  - 工具调用耗时记录

不会复制 MiroThinker 的完整运行时、MCP 工具管理器和 Benchmark 框架。

### Agent-Reach

继续复用当前项目已接入的 Agent-Reach / Exa 搜索方式和 Jina Reader 网页读取方式。本阶段只增加异步 Tool Adapter，不替换检索实现。

## 方案对比

### 方案 A：把现有 Pipeline 方法逐个挂到 Graph 节点

优点：改动较小，现有测试容易保留。

缺点：仍然没有 Supervisor、Researcher、并行派发和自适应循环，只是把顺序代码换了一层写法。

### 方案 B：复用 Open Deep Research 多 Agent Graph 并适配本地工具

优点：真实多 Agent、状态清晰、支持并行和循环，能够直接复用成熟源码，同时保留本项目的证据链产物。

缺点：需要增加 LangChain ChatModel Adapter，并拆分当前 `pipeline.py`。

### 方案 C：把 Open Deep Research 作为外部服务运行

优点：本地代码最少。

缺点：运行状态、来源模型、Trace 和现有 Artifact 需要跨服务同步，项目讲解会变成两个系统拼接。

## 设计决策

采用方案 B。

核心原则是复制并适配上游 Graph 代码，而不是重新设计一套 Agent 框架。自有代码只负责：

- OpenAI-compatible 模型配置适配。
- Agent-Reach 与网页读取工具适配。
- 现有来源、证据和 Artifact 数据模型适配。
- 本地 Checkpoint、RunStore、Trace 和 API 接入。

## 总体架构

```text
API / CLI
  -> EvidenceGraphPipeline facade
  -> LangGraph main graph
      -> initialize_run
      -> write_research_brief
      -> research_supervisor subgraph
          -> supervisor_plan
          -> dispatch_researchers
              -> Researcher A subgraph
              -> Researcher B subgraph
              -> Researcher C subgraph
          -> supervisor_review
          -> continue research or finish
      -> prepare_evidence
      -> build_claim_graph
      -> generate_report
      -> evaluate
      -> finalize_run
```

## 主图状态

新增 `ResearchGraphState`，保留可序列化字段：

```python
class ResearchGraphState(TypedDict, total=False):
    run_id: str
    query: str
    retriever: str
    max_sources: int
    messages: Annotated[list[BaseMessage], add_messages]
    research_brief: dict[str, Any]
    supervisor_messages: Annotated[list[BaseMessage], add_messages]
    research_units: Annotated[list[ResearchUnit], merge_research_units]
    sources: Annotated[list[dict[str, Any]], merge_source_updates]
    raw_notes: Annotated[list[str], operator.add]
    compressed_notes: Annotated[list[str], operator.add]
    evidence_cards: list[dict[str, Any]]
    claim_graph: dict[str, Any]
    report: str
    eval_result: dict[str, Any]
    budget: ResearchBudget
    status: str
    error: str | None
```

所有 State 字段必须能够被 SQLite Checkpointer 序列化。网络客户端、文件句柄、Retriever 实例和 LLM 实例不得放入 State。

## ResearchUnit

Supervisor 派发的最小研究任务：

```python
class ResearchUnit(BaseModel):
    unit_id: str
    topic: str
    search_queries: list[str] = []
    status: Literal["planned", "running", "completed", "failed"]
    iteration: int = 0
    source_ids: list[str] = []
    summary: str = ""
    error: str | None = None
```

`unit_id` 根据 `run_id + topic` 生成稳定摘要，避免重试时创建重复研究单元。

## 研究预算

```python
class ResearchBudget(BaseModel):
    max_supervisor_iterations: int = 3
    max_concurrent_research_units: int = 3
    max_tool_calls_per_researcher: int = 6
    max_search_queries: int = 12
    max_selected_sources: int = 8
    supervisor_iterations: int = 0
    tool_calls: int = 0
    search_queries: int = 0
```

预算是确定性终止条件，不依赖 LLM 自觉结束。

当任一限制到达时：

- Supervisor 不再派发新单元。
- Researcher 进入压缩节点。
- Trace 记录 `budget_exhausted`。
- 已有研究结果继续进入报告生成，不因预算耗尽而整任务失败。

## Supervisor 子图

Supervisor 使用 Open Deep Research 的三类工具 Schema：

- `ConductResearch`：创建一个研究单元。
- `ResearchComplete`：结束研究阶段。
- `Think`：输出可公开记录的决策摘要，不保存隐藏思维链。

Supervisor 每轮执行：

1. 读取研究问题、已有摘要、来源覆盖和剩余预算。
2. 通过结构化 Tool Call 生成 1 到 N 个 `ConductResearch`。
3. 去除与已有 `ResearchUnit.topic` 重复的任务。
4. 使用 `Send("research_team", ...)` 并行派发。
5. 收集子图输出后再次判断缺口。
6. 命中 `ResearchComplete` 或预算上限后退出。

Supervisor 单轮最多派发 `max_concurrent_research_units` 个研究单元。

## Researcher 子图

每个 Researcher 只负责一个 `ResearchUnit`：

```text
START
  -> researcher_plan
  -> search_tool
  -> read_selected_pages
  -> researcher_review
  -> search_tool or compress_research
  -> END
```

Researcher 可调用：

- `search_web(query, max_results)`
- `read_page(url)`
- `research_complete(summary)`

工具实现直接包装现有：

- `retrieve_sources`
- `select_sources`
- `read_page`
- `merge_sources`

同步 subprocess 和 HTTP 读取通过 `asyncio.to_thread` 执行，避免阻塞其他 Researcher。

Researcher 输出：

- 新发现来源。
- 压缩研究摘要。
- 实际使用 Query。
- 工具调用次数。
- 失败和降级记录。

## 来源合并

并行 Researcher 可能发现相同网页。State Reducer 必须调用当前 `merge_sources`，按 `canonical_url` 合并：

- `search_queries`
- `retrieval_rounds`
- `research_unit_ids`
- 正文和质量元数据

不得用列表追加后再依赖最终阶段去重，否则 Checkpoint 中会长期保存重复来源。

## 模型适配

增加 `LangChainModelFactory`，从现有环境变量创建 `ChatOpenAI`：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_MODEL`

模型必须支持：

- Tool Calling。
- Pydantic Structured Output。
- OpenAI-compatible Chat Completions。

现有 `ResearchLLM` 继续用于报告和 Eval 的兼容路径。本阶段完成后再决定是否统一到一个模型接口，避免同时重写所有 Prompt。

## Checkpoint 与恢复

每个 Run 使用独立文件：

```text
runs/<run_id>/checkpoint.sqlite
```

编译 Graph 时：

```python
connection = sqlite3.connect(path, check_same_thread=False)
checkpointer = SqliteSaver(connection)
graph = builder.compile(checkpointer=checkpointer)
config = {"configurable": {"thread_id": run_id}}
```

恢复流程：

1. API 读取 Run 状态和 `thread_id`。
2. 使用相同 Checkpoint 路径重新编译 Graph。
3. 读取 `graph.get_state(config)`。
4. 如果存在待执行节点，继续 `graph.invoke(None, config)`。
5. 如果处于 `interrupt`，使用 `Command(resume={"action": "continue"})`。

V1 不做服务启动后的自动恢复。进程重启后由用户点击“恢复任务”，或调用恢复 API。

## 暂停与取消

新增 `control.json`：

```json
{
  "pause_requested": false,
  "cancel_requested": false
}
```

每个节点开始前检查：

- `pause_requested=true`：调用 LangGraph `interrupt`，Run 状态变为 `paused`。
- `cancel_requested=true`：返回 `Command(goto="cancelled")`，Run 状态变为 `cancelled`。

V1 的暂停和取消发生在节点边界，不强制终止正在执行的 HTTP 或 subprocess 调用。

## Trace

扩展 `TraceEvent`：

```python
class TraceEvent(BaseModel):
    run_id: str
    phase: str
    event_type: str
    message: str
    agent_id: str | None = None
    span_id: str | None = None
    parent_span_id: str | None = None
    status: str | None = None
    duration_ms: int | None = None
    payload: dict[str, Any] = {}
```

必须记录：

- Supervisor 每一轮开始和结束。
- ResearchUnit 创建、开始、完成和失败。
- Tool 名称、参数摘要、结果数量、耗时和错误。
- Budget 使用量。
- Checkpoint、暂停、恢复和取消事件。

Trace 不保存隐藏 Chain-of-Thought。`Think` 只保存模型明确输出的短决策摘要。

## Artifact 兼容

保留现有产物名称：

- `workflow.json`
- `research_brief.json`
- `sources.json`
- `compressed_context.json`
- `evidence_cards.json`
- `claim_graph.json`
- `eval.json`
- `report.md`
- `storm_report.md`
- `trace.jsonl`

新增：

- `checkpoint.sqlite`
- `control.json`
- `research_units.json`

旧 Dashboard 不需要理解 Graph State，只继续通过 Artifact API 展示结果。

## 模块结构

```text
src/evidencegraph_dr/runtime/
  __init__.py
  config.py          预算与模型配置
  state.py           Graph State、ResearchUnit 和 Reducer
  model.py           LangChain ChatModel Adapter
  tools.py           Agent-Reach、网页读取和 Tool Adapter
  researcher.py      Researcher 子图
  supervisor.py      Supervisor 子图
  graph.py           主图和节点编排
  checkpoint.py      SQLite Checkpointer 生命周期
  control.py         暂停、恢复和取消控制
```

现有模块调整：

- `pipeline.py`：保留 Facade，委托 Runtime Graph。
- `workflow.py`：改为真实 Graph 构建和描述兼容入口。
- `models.py`：增加输出路径和 Trace 字段。
- `storage.py`：增加控制文件和研究单元 Artifact。
- `api.py`：增加暂停、恢复、取消接口。

## 异常处理

- 单个 Researcher 失败：记录失败单元，其他单元继续。
- 单个搜索 Query 失败：Researcher 可尝试后续 Query。
- 网页读取失败：沿用搜索摘要降级。
- 结构化输出解析失败：最多重试三次，随后记录 Agent 失败。
- 所有 Researcher 失败：主任务失败，不生成虚假报告。
- 部分 Researcher 成功：使用已有证据生成报告，并在 Eval 中记录研究不完整。
- Checkpoint 文件损坏：返回明确错误，不自动删除或覆盖。

## 测试策略

所有生产代码修改前先写失败测试。

必须覆盖：

1. 主图节点真实调用研究函数，而不是只修改布尔值。
2. Supervisor 能生成多个稳定 `ResearchUnit`。
3. `Send` 能并行执行至少两个 Researcher。
4. 并行来源通过 `canonical_url` 合并。
5. 重复研究 Topic 不会再次派发。
6. Researcher 工具调用达到预算后进入压缩节点。
7. 一个 Researcher 失败不会取消其他 Researcher。
8. Checkpoint 能恢复一次人为中断的运行。
9. 暂停、恢复和取消状态正确持久化。
10. 原有 Artifact 和 API 测试继续通过。
11. 所有测试默认离线，不访问 Exa、Jina 或真实 LLM。

## 完成标准

- `workflow.py` 返回的 Graph 节点执行真实业务代码。
- 一次测试运行能产生两个以上独立 ResearchUnit。
- 并行 Researcher 的最大并发数受配置限制。
- Checkpoint 恢复测试稳定通过。
- Trace 可以还原 Agent、ResearchUnit 和 Tool 父子关系。
- 原有 29 条测试全部通过，新增测试不少于 12 条。
- 生产代码总量保持在本阶段预算内，净新增不超过约 900 行。
- 所有复制和适配代码在 `docs/code_reuse_map.md` 中记录来源、提交和许可证。

## 后续阶段接口

本阶段为后续能力预留两处稳定接口：

- `compressed_notes + sources -> OutlinePlanner`
- `report + sources -> CitationAuditor`

后续 WebWeaver 和 DeepResearch Bench 改造只能通过这两个接口接入，不回头修改 Retriever 或 Researcher 内部实现。
