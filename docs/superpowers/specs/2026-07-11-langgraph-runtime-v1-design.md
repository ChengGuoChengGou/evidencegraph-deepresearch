# LangGraph Runtime V1 设计

## 目标

将 EvidenceGraph 的研究执行链路落到真实的 LangGraph 运行时，同时保持来源、证据卡、Claim Graph、报告、评估和 Dashboard artifact API 的兼容性。运行时应支持：

- Supervisor 将问题拆成独立 Researcher 单元，并通过 `Send` 并行派发；
- 预算明确限制 Supervisor 轮数、每轮并发、Researcher 工具调用、查询和入选来源；
- 每个 run 独立 checkpoint、控制文件和研究单元 artifact；
- 在节点边界暂停、恢复或取消；
- 可追溯 Supervisor、Researcher、工具和阶段事件。

本阶段不引入 Redis、Celery、外部 worker queue、自动重启恢复、向量数据库或 embedding 检索。生产检索保持 Agent-Reach 风格的 Exa MCP 路径，正文读取保持 Jina Reader 加本地降级。

## 最终架构

```text
FastAPI
  -> EvidenceGraphPipeline（同步 facade）
      -> 主 StateGraph（同步 invoke）
          -> 研究简报
          -> Supervisor 子图（异步 ainvoke bridge）
              -> Supervisor 规划/工具循环
              -> Send("research_team", state) 并行派发
              -> Researcher 子图（异步）
                  -> 模型 -> search/read 工具 -> 压缩
          -> 证据卡 -> Claim Graph -> 报告 -> Eval -> artifact
```

### 同步 facade 与异步子图桥接

`EvidenceGraphPipeline._invoke_graph()` 通过 `graph.invoke()` 驱动同步主图。主图 `research_supervisor` 节点检测 Supervisor 是否提供 `ainvoke`，并用 `asyncio.run()` 调用异步子图；同步依赖仍按普通阶段函数执行。该边界让已有 pipeline/API 保持同步，同时保留 Researcher 的并发异步工具执行。

这意味着主图节点本身不是全异步执行器；异步只在 Supervisor/Researcher 内部。运行环境不得在已运行的事件循环中直接调用该同步 facade。

### 嵌套图和 checkpoint

主图每次执行都创建 run 私有的 `runs/<run_id>/checkpoint.sqlite`，以 `thread_id=run_id` 编译：

```python
with checkpoint_context(run.output_paths["checkpoint"]) as saver:
    graph = build_research_graph(dependencies, checkpointer=saver)
    state = graph.invoke(graph_input, graph_config(run.run_id))
```

Supervisor 和 Researcher 是被主图调用的嵌套图，均使用 `compile(checkpointer=False)`。这样只有主图将 checkpoint 写入 run 私有 SQLite，避免子图继承或污染父图的 checkpoint namespace。

### Supervisor 和 Researcher

Supervisor 绑定 `ConductResearch` 与 `ResearchComplete`。它增加 Supervisor iteration，去除与现有单元重复的 topic，限制单轮派发数，并把单元送入 `research_team`。`research_team` 以 `Send` 并行调用同一个已编译的 Researcher 图，单个失败被映射为失败单元，不会取消其他单元。

Researcher 按 `researcher -> researcher_tools -> researcher/compress_research` 循环。可调用本地 `search_web` 与 `read_page` 工具；`RuntimeTools` 用 `asyncio.to_thread()` 包装 Agent-Reach/Exa 检索和正文读取，以免阻塞其他 Researcher。来源通过 canonical URL 合并，保留研究单元归属、查询和提取元数据。

## 预算和终止

`ResearchBudget` 默认值：

| 字段 | 值 |
|---|---:|
| `max_supervisor_iterations` | 3 |
| `max_concurrent_research_units` | 3 |
| `max_tool_calls_per_researcher` | 6 |
| `max_search_queries` | 12（配置字段；当前 V1 未将其递增为全局硬限制） |
| `max_selected_sources` | 8 |

`max_selected_sources=8` 是 `ResearchBudget` 的类默认值，不是实际 run 的固定来源数。Pipeline 创建图输入时会构造 `ResearchBudget(max_selected_sources=run.max_sources)`；公开 API/Pipeline 的 run 默认 `max_sources=5`，API 接受范围为 1-8。

Supervisor 达到迭代上限、没有工具调用或调用 `ResearchComplete` 时退出。Researcher 达到工具调用上限、没有工具调用、工具全部失败或收到取消时进入压缩/终止。单轮派发数和最终来源数量也受配置约束。`max_search_queries` 已在 `ResearchBudget` 中声明，但当前实现未递增全局查询计数，不能把它描述为独立的终止条件。

达到预算时保留已有结果并继续进入证据、报告和评估，不把预算耗尽等同于 run 失败。

## 状态、控制与恢复

每个 run 维护：

- `run_state.json`：可见 run 状态和输出路径；
- `control.json`：`pause_requested` 和 `cancel_requested`；
- `checkpoint.sqlite`：主图状态；
- `research_units.json`：研究单元的计划、执行结果和摘要。

控制 API 通过 `RunStore.claim_control()` 或 `RunStore.claim_resume()` 在 run 状态锁内声明状态所有权，再更新控制文件。`RunControlStore` 使用同一路径锁和临时文件 `os.replace()` 写入控制 JSON；这确保单个服务进程中的 control/run state 转换不会产生半写入或两个本地线程同时取得同一恢复所有权。它不是跨进程分布式锁。

图在每个主节点前读取 `control.json`：

- 暂停请求调用 LangGraph `interrupt()`，pipeline 将 `pause_requested` 收敛为 `paused`；
- 取消请求跳转到 `cancelled` 终点；Researcher 在工具执行前也检查取消；
- resume 仅接受 `paused` 或 `failed`，清除暂停标志，重新打开相同 SQLite，并以 `Command(resume={"action": "continue"})` 或 `None` 继续。

暂停和取消只在节点边界生效，不能强制停止已经开始的 HTTP 或 subprocess 调用。服务进程重启后不自动扫描或恢复任务：只有已持久化为 `paused` 或 `failed` 的 run 可直接被 resume API 认领；遗留在 `created`、`running`、`pause_requested` 或 `cancel_requested` 的 run 不会自动恢复，需要状态修复或创建新 run。没有外部 worker queue 承担恢复或重试。

## Trace 和产物

`TraceEvent` 记录 `phase`、`event_type`、`agent_id`、`span_id`、`parent_span_id`、状态、耗时和 payload。Supervisor 的 span ID 以 run 为粒度；Researcher span 归属于该 Supervisor，工具 span 归属于对应 Researcher。`/timeline` 从 `trace.jsonl` 按 phase 聚合事件和耗时。

完成 run 继续写入既有 artifact：`workflow.json`、`research_brief.json`、`sources.json`、`compressed_context.json`、`evidence_cards.json`、`claim_graph.json`、`eval.json`、`report.md`、`storm_report.md` 和 `trace.jsonl`，并新增/使用 checkpoint、control、research unit 文件。Dashboard 读取 artifact API，不需要理解 LangGraph 内部状态。

## 上游边界

Open Deep Research 的状态机、Supervisor/Researcher 工具循环和压缩模式被适配到本地运行时；Agent-Reach 的 Exa MCP 和 Jina Reader 接入约定被保留；MiroThinker 的结构化追踪模式仅作参考。准确的 copied/adapted/referenced 清单见 [../../code_reuse_map.md](../../code_reuse_map.md)。

## 验证范围

运行时测试覆盖主图真实调用、Supervisor 多单元和 `Send` 并行、Researcher 工具预算、来源 reducer、单元失败隔离、checkpoint 恢复、pause/resume/cancel、嵌套图 checkpoint 隔离和 trace。测试必须离线运行，不访问 Exa、Jina 或真实模型。
