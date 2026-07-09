from __future__ import annotations

from collections.abc import Callable

from evidencegraph_dr.agent_reach_retriever import AgentReachRetriever


def retrieve_sources(
    query: str,
    retriever: str,
    max_sources: int,
    command_runner: Callable[[list[str]], str] | None = None,
) -> list[dict[str, str]]:
    if retriever == "agent_reach":
        return AgentReachRetriever(command_runner=command_runner).search(query, max_sources)
    if retriever == "demo":
        return _demo_sources(query, max_sources)
    raise ValueError(f"未知 Retriever：{retriever}。当前支持 agent_reach 和 demo。")


def _demo_sources(query: str, max_sources: int) -> list[dict[str, str]]:
    samples = [
        (
            "校招岗位更看重可验证项目",
            "企业在筛选计算机岗位候选人时，更关注候选人是否能展示完整项目、工程能力、调试能力和真实产出，而不是只看课程作业。",
        ),
        (
            "就业竞争从学历转向工程证明",
            "当前计算机就业并不是完全没有机会，而是低区分度简历变得更难通过筛选，有真实项目和业务理解的候选人更容易进入面试。",
        ),
        (
            "AI 工具提高了岗位要求",
            "AI 编程工具降低了基础编码门槛，但同时提高了对系统设计、需求拆解、验证闭环和复杂问题排查的要求。",
        ),
        (
            "不要只用宏观就业难下结论",
            "计算机就业判断需要区分学历层次、城市、方向、项目质量和求职策略，不能只用单一宏观叙事得出结论。",
        ),
    ][:max_sources]
    return [
        {
            "source_id": f"src-demo-{index:03d}",
            "title": f"{query} - {title}",
            "url": f"https://example.local/open-deep-research/{index}",
            "snippet": summary,
            "content": summary,
            "retriever": "demo",
        }
        for index, (title, summary) in enumerate(samples, start=1)
    ]
