# Code Reuse Map

本表以当前 `vendor_src/` 和 `src/evidencegraph_dr/` 为准。分类含义：

- **copied**：上游快照作为文件保存在本仓库；运行时代码不直接 import 这些快照。
- **adapted**：本地实现保留了上游函数/状态机的明确结构或控制流，但接口、数据模型或依赖已被替换。
- **referenced**：仅参考概念、接口或行为；没有把上游实现复制到运行时代码。

## Open Deep Research

仓库：`langchain-ai/open_deep_research`，commit `408da44`，MIT。

| 分类 | 本地位置 | 上游文件、函数或模式 | 实际情况 |
|---|---|---|---|
| copied | `vendor_src/open_deep_research/` | `state.py`、`configuration.py`、`deep_researcher.py`、`prompts.py`、`utils.py`、`LICENSE` | 上游调研快照保存在仓库，供审阅；当前 Python 包不 import 该目录。 |
| adapted | `runtime/state.py` | `state.py`: `AgentState`、`SupervisorState`、`ResearcherState` 与 reducer 思路 | 本地定义 `ResearchGraphState`、`ResearcherState`、`ResearchUnit` 和 reducer；加入本地来源身份、证据和 artifact 字段。 |
| adapted | `runtime/config.py` | `configuration.py`: 研究轮次、并发和工具调用限制配置 | 本地 `ResearchBudget` 实现 Supervisor、Researcher 和来源限制；`max_search_queries` 仅是未执行、未递增的配置字段，不是当前运行时强制执行的查询上限。它不是 `Configuration` 的复制。 |
| adapted | `runtime/supervisor.py` | `deep_researcher.py`: `ConductResearch`、`ResearchComplete`、`supervisor`、`supervisor_tools` 的工具调用循环 | 本地保留“规划 - 执行工具 - 继续或结束”的结构，使用本地模型、预算、稳定研究单元 ID 和 trace。并行 `Send("research_team", ...)` 是本地对 LangGraph API 的使用，不宣称来自 vendor 快照中的文件。 |
| adapted | `runtime/researcher.py` | `deep_researcher.py`: `researcher`、`researcher_tools`、`execute_tool_safely`、`compress_research` | 本地保留研究者工具循环、失败隔离和压缩终点；将搜索/MCP 工具替换为 `RuntimeTools.search/read`，并接入本地来源 reducer、预算、取消和 trace。 |
| referenced | `runtime/graph.py`、`pipeline.py` | `deep_researcher.py` 的“简报 - 研究 - 最终产物”整体分层 | 主图阶段和现有 EvidenceGraph 的证据、报告、评估产物结合；没有复制上游的主图实现。 |

## MiroThinker

仓库：`MiroMindAI/MiroThinker`，commit `1c4253f`，Apache-2.0。

| 分类 | 本地位置 | 上游文件、函数或模式 | 实际情况 |
|---|---|---|---|
| referenced | `models.py:TraceEvent`、`trace_timeline.py`、`runtime/researcher.py`、`runtime/supervisor.py` | `apps/miroflow-agent/src/logging/task_logger.py` 的结构化步骤/状态记录；`apps/miroflow-agent/src/core/orchestrator.py` 的 agent/tool 生命周期、工具耗时和有界循环模式 | 本仓库未保存 MiroThinker 源码，未复制或直接调用其函数。Trace 的字段、父子 span、耗时和本地预算终止均由当前项目自行实现。 |

## Agent-Reach

仓库：`Panniantong/Agent-Reach`，commit `e825f67`，MIT。

| 分类 | 本地位置 | 上游文件、函数或模式 | 实际情况 |
|---|---|---|---|
| copied | `vendor_src/agent_reach/` | `channels/exa_search.py`、`channels/web.py` 及其配套 channel 文件、`LICENSE` | 上游调研快照保存在仓库，供审阅；当前 Python 包不 import 该目录。 |
| referenced | `agent_reach_retriever.py`、`retriever.py` | `channels/exa_search.py` 的 Exa MCP / `mcporter` 接入约定 | 本地 `AgentReachRetriever` 直接调用 `mcporter exa.web_search_exa` 并解析其文本结果；没有调用或复制 vendor channel 类。 |
| referenced | `web_extract.py`、`runtime/tools.py` | `channels/web.py` 的 Jina Reader URL 读取约定 | 本地 `read_page` 调用 Jina Reader，失败时降级 HTML/摘要；`RuntimeTools` 只异步包装本地检索和读页函数。 |

没有其他上游运行时、Redis/Celery worker、向量数据库或自动恢复服务被引入本项目。
