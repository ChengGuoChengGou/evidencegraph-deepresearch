import json

from evidencegraph_dr.agent_reach_retriever import AgentReachRetriever, parse_exa_search_text
from evidencegraph_dr.retriever import retrieve_sources
from evidencegraph_dr.source_identity import source_id_for_url


def test_parse_exa_search_text_extracts_results():
    text = """Title: Hard Tech Majors Outearn Software in China Job Shift, Report Says - Caixin Global
URL: https://www.caixinglobal.com/2026-07-01/example.html
Published: 2026-07-01T20:20:20.000Z
Highlights:
China's traditional tech jobs are losing their luster for new college graduates.

---

Title: China AI Labor Market 2026
URL: https://hellochinatech.com/p/china-ai-labor-market
Highlights:
AI engineer postings grew year-on-year while youth unemployment remains high.
"""

    results = parse_exa_search_text(text)

    assert results[0]["title"].startswith("Hard Tech Majors")
    assert results[0]["url"].startswith("https://www.caixinglobal.com")
    assert "traditional tech jobs" in results[0]["snippet"]
    assert results[1]["title"] == "China AI Labor Market 2026"


def test_agent_reach_retriever_uses_mcporter_exa_output():
    payload = {
        "content": [
            {
                "type": "text",
                "text": """Title: China AI Labor Market 2026
URL: https://hellochinatech.com/p/china-ai-labor-market
Highlights:
Graduate-targeted AI engineer postings grew 31.1% year-on-year.
""",
            }
        ]
    }

    calls = []

    def runner(args):
        calls.append(args)
        return json.dumps(payload)

    retriever = AgentReachRetriever(command_runner=runner)
    sources = retriever.search("研究当前计算机就业情况", max_sources=1)
    expected_url = "https://hellochinatech.com/p/china-ai-labor-market"

    assert "exa.web_search_exa" in calls[0]
    assert sources == [
        {
            "source_id": source_id_for_url(expected_url),
            "title": "China AI Labor Market 2026",
            "url": expected_url,
            "canonical_url": expected_url,
            "snippet": "Graduate-targeted AI engineer postings grew 31.1% year-on-year.",
            "content": "",
            "retriever": "agent_reach",
        }
    ]


def test_retrieve_sources_defaults_to_agent_reach():
    payload = {
        "content": [
            {
                "type": "text",
                "text": """Title: Source
URL: https://example.com
Highlights:
Useful evidence.
""",
            }
        ]
    }

    sources = retrieve_sources(
        "query",
        "agent_reach",
        1,
        command_runner=lambda args: json.dumps(payload),
    )

    assert sources[0]["retriever"] == "agent_reach"
