# EvidenceGraph DeepResearch

EvidenceGraph DeepResearch 是一个面向复杂问题的可追溯深度研究服务。它将检索、网页正文读取、证据整理、报告生成和评估组织为可检查的 LangGraph 运行时；每次运行都保留状态、产物和执行轨迹。

## 运行时

```text
FastAPI / EvidenceGraphPipeline
  -> LangGraph 主图
      -> initialize_run -> write_research_brief
      -> research_supervisor 子图
          -> Supervisor 规划与复核
          -> Send 并行派发 Researcher 研究单元
          -> Researcher 搜索、阅读、压缩
      -> prepare_evidence -> build_claim_graph
      -> generate_report -> evaluate -> finalize_run
```

- **主 LangGraph**：负责研究简报、研究编排、证据、Claim Graph、报告、评估和产物落盘等阶段顺序。
- **Supervisor**：通过 `ConductResearch` 和 `ResearchComplete` 工具决定研究主题、派发单元并判断研究是否结束；同一 run 使用一个 Supervisor span。
- **Researcher**：一个子图只处理一个研究单元，在预算内调用搜索和网页读取工具，最后压缩为研究摘要。
- **并行研究单元**：Supervisor 通过 LangGraph `Send` 将可执行单元派发到 Researcher 子图。每轮派发数量受并发预算限制，来源和研究单元结果由 reducer 合并。
- **同步外观与异步子图**：`EvidenceGraphPipeline` 以同步主图调用对外提供运行接口；主图在边界处桥接 Supervisor 的异步 `ainvoke`，而 Supervisor 和 Researcher 内部保持异步工具调用。

## 检索与正文读取

生产检索路径仅保留 Agent-Reach 风格的 Exa MCP 检索：`mcporter` 调用 Exa 的 `web_search_exa`。入选 URL 先由 Jina Reader 读取正文；读取失败时降级为直接 HTML 提取，最后保留检索摘要。系统不包含向量数据库或 embedding 检索。

真实运行需要配置 OpenAI-compatible 模型环境变量和 Exa MCP：

```powershell
$env:OPENAI_API_KEY = "..."
$env:OPENAI_BASE_URL = "https://..."
$env:OPENAI_MODEL = "..."

mcporter config add exa https://mcp.exa.ai/mcp
```

`demo` retriever 仅用于离线测试，不是生产检索后端。

## 预算与终止

每个运行都携带 `ResearchBudget`。默认上限为：

| 限制 | 默认值 |
|---|---:|
| Supervisor 轮数 | 3 |
| 单轮并发研究单元 | 3 |
| 每个 Researcher 工具调用 | 6 |
| 搜索查询总数 | 12（配置字段；当前 V1 未将其递增为全局硬限制） |
| 最终入选来源 | `ResearchBudget.max_selected_sources` 类默认值为 8；每个 run 会用自身的 `max_sources` 覆盖它。公开 API 默认 5，接受范围为 1-8。 |

Supervisor 收到 `ResearchComplete`、没有工具调用或达到轮数上限时结束研究阶段。Researcher 达到工具调用上限、没有工具调用、所有已执行工具失败或被取消时压缩/结束。单轮派发数量和最终入选来源也受预算约束。`max_search_queries` 已保存在 `ResearchBudget` 中，但当前 V1 不会递增其全局计数，因此它不是独立的终止条件。达到已执行的预算限制不会把已有研究结果丢弃；后续证据、报告和评估阶段仍可执行。

## 运行文件与产物

每个 run 都在 `runs/<run_id>/` 下独立保存文件。主图使用该 run 独有的 `checkpoint.sqlite` 和 `thread_id`；不会共享其他 run 的 checkpoint。

| 文件 | 用途 |
|---|---|
| `run_state.json` | run 元数据和当前状态 |
| `control.json` | `pause_requested`、`cancel_requested` 控制标志 |
| `checkpoint.sqlite` | 主 LangGraph 的 SQLite checkpoint |
| `research_units.json` | Supervisor 派发的研究单元及其结果 |
| `trace.jsonl` | 原始 Trace 事件 |
| `workflow.json`、`research_brief.json`、`sources.json`、`compressed_context.json` | 工作流、计划、来源和压缩上下文 |
| `evidence_cards.json`、`claim_graph.json` | 证据卡和 Claim Graph |
| `report.md`、`storm_report.md` | 标准报告和章节化报告 |
| `eval.json` | 评估结果 |

## 控制 API 与状态

| API | 成功响应 | 语义 |
|---|---:|---|
| `POST /api/runs` | `200` | 创建 run。非 `demo` run 在服务进程的后台线程执行。 |
| `POST /api/runs/{run_id}/pause` | `202` | `created`、`running` 或 `resume_requested` 的 run 变为 `pause_requested`；运行到下一个图节点边界后中断并变为 `paused`。 |
| `POST /api/runs/{run_id}/resume` | `202` | 仅 `paused` 或 `failed` run 可声明恢复所有权，状态变为 `resume_requested`，随后由后台线程从 checkpoint 恢复。`completed` 和 `cancelled` 返回 `409`。 |
| `POST /api/runs/{run_id}/cancel` | `202` | 可取消的 run 变为 `cancel_requested`；暂停中的 run 会启动恢复线程，以便图进入取消终点。 |
| `GET /api/runs/{run_id}` | `200` | 读取 run 状态。 |
| `GET /api/runs/{run_id}/trace` | `200` | 返回原始 Trace 事件。 |
| `GET /api/runs/{run_id}/timeline` | `200` | 返回按 phase 聚合的 Timeline。 |
| `GET /api/runs/{run_id}/artifacts/{artifact}` | `200` | 返回已落盘的 JSON 或文本产物。 |

暂停和取消在图节点边界生效，不会强制中止正在进行的 HTTP 或 subprocess 调用。run 状态和控制文件由同一进程内的路径锁协调；`control.json` 使用临时文件加替换写入，避免半写入文件。

恢复是人工触发的：服务进程重启后，只有已持久化为 `paused` 或 `failed` 的 run 可以直接调用 resume API 恢复。若 run 停留在 `created`、`running`、`pause_requested` 或 `cancel_requested`，V1 不会自动恢复；需要先修复状态，或创建新的 run。V1 不包含 Redis、Celery、外部 worker queue 或服务启动后的自动恢复。

## Trace 与 Timeline

`trace.jsonl` 记录 run、Supervisor、Researcher 和工具事件。事件包含 `agent_id`、`span_id`、`parent_span_id`、状态、耗时和结构化 payload。Supervisor 使用 run 级 span；Researcher span 归属于该 Supervisor，工具 span 再归属于对应 Researcher。Timeline API 以这些事件按 phase 汇总耗时和事件数量。

Trace 记录公开的执行事件、输入摘要和结果计数，不保存模型的隐藏推理过程。

## 启动与测试

在仓库根目录安装依赖并启动：

```powershell
git clone https://github.com/ChengGuoChengGou/evidencegraph-deepresearch.git
cd evidencegraph-deepresearch
python -m pip install -e .
python -m uvicorn evidencegraph_dr.main:app --app-dir src --host 127.0.0.1 --port 8892
```

打开 `http://127.0.0.1:8892/dashboard` 可查看 run、报告、证据卡、Claim Graph、评估和 Timeline。

运行测试：

```powershell
python -m pip install pytest
python -m pytest -q
```

## 代码复用说明

上游文件、函数和复用级别见 [docs/code_reuse_map.md](docs/code_reuse_map.md)。该表明确区分保存在 `vendor_src/` 的快照、适配后的本地实现，以及仅用于参考的模式。
