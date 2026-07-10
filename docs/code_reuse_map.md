# Code Reuse Map

| Local module | Upstream repository | Upstream file | Commit | License | Reuse |
|---|---|---|---|---|---|
| runtime/state.py | langchain-ai/open_deep_research | src/open_deep_research/state.py | 408da44 | MIT | state schemas and reducers adapted |
| runtime/config.py | langchain-ai/open_deep_research | src/open_deep_research/configuration.py | 408da44 | MIT | iteration and concurrency configuration adapted |
| runtime/researcher.py | langchain-ai/open_deep_research | src/open_deep_research/deep_researcher.py | 408da44 | MIT | `researcher`, `researcher_tools`, `execute_tool_safely`, and `compress_research` adapted; retained three-node Command loop, parallel safe tool execution, and bounded three-attempt compression, replaced Tavily/MCP discovery with injected `RuntimeTools.search/read`, exposed cancellation as an explicit builder dependency, and mapped terminal results into local `ResearchUnit`/source state |
| runtime/supervisor.py | langchain-ai/open_deep_research | src/open_deep_research/deep_researcher.py; src/legacy/multi_agent.py | 408da44 | MIT | supervisor loop and Send dispatch adapted |
| models.py; trace_timeline.py | MiroMindAI/MiroThinker | apps/miroflow-agent/src/logging/task_logger.py | 1c4253f | Apache-2.0 | structured agent/tool event fields adapted |
| runtime/tools.py | Panniantong/Agent-Reach | agent_reach/channels/exa_search.py; agent_reach/channels/web.py | e825f67 | MIT | existing Exa and web-reading integration retained |
