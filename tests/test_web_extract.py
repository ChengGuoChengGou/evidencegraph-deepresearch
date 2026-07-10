from evidencegraph_dr.web_extract import read_page


class FakeResponse:
    def __init__(self, text: str, content_type: str = "text/plain"):
        self.text = text
        self.headers = {"content-type": content_type}

    def raise_for_status(self):
        return None


def test_read_page_prefers_jina_reader():
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse("# Full article\nVerified evidence")

    result = read_page("https://example.com/article", http_get=fake_get)

    assert calls == ["https://r.jina.ai/https://example.com/article"]
    assert result.extraction_method == "jina_reader"
    assert "Verified evidence" in result.content


def test_read_page_falls_back_to_direct_html():
    responses = iter(
        [
            RuntimeError("jina unavailable"),
            FakeResponse("<html><body><main>Direct article text</main></body></html>", "text/html"),
        ]
    )

    def fake_get(url, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    result = read_page("https://example.com/article", http_get=fake_get)

    assert result.extraction_method == "direct_html"
    assert result.content == "Direct article text"


def test_read_page_returns_unavailable_when_all_readers_fail():
    def fake_get(url, **kwargs):
        raise RuntimeError("offline")

    result = read_page("https://example.com/article", http_get=fake_get)

    assert result.content == ""
    assert result.extraction_method == "unavailable"
