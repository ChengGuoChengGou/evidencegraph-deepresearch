import socket

import pytest

from evidencegraph_dr.runtime.url_safety import validate_public_http_url
from evidencegraph_dr.web_extract import read_page


class FakeResponse:
    def __init__(
        self,
        text: str,
        content_type: str = "text/plain",
        *,
        status_code: int = 200,
        location: str | None = None,
    ):
        self.text = text
        self.headers = {"content-type": content_type}
        if location is not None:
            self.headers["location"] = location
        self.status_code = status_code

    def raise_for_status(self):
        return None


def test_read_page_prefers_jina_reader():
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse("# Full article\nVerified evidence")

    result = read_page(
        "https://example.com/article",
        http_get=fake_get,
        url_validator=lambda url: None,
    )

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

    result = read_page(
        "https://example.com/article",
        http_get=fake_get,
        url_validator=lambda url: None,
    )

    assert result.extraction_method == "direct_html"
    assert result.content == "Direct article text"


def test_read_page_returns_unavailable_when_all_readers_fail():
    def fake_get(url, **kwargs):
        raise RuntimeError("offline")

    result = read_page(
        "https://example.com/article",
        http_get=fake_get,
        url_validator=lambda url: None,
    )

    assert result.content == ""
    assert result.extraction_method == "unavailable"


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http://localhost/admin",
        "http://127.0.0.1/admin",
        "http://10.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data",
        "http://224.0.0.1/",
        "http://0.0.0.0/",
        "http://240.0.0.1/",
        "http://[::1]/",
        "http://[fe80::1]/",
    ],
)
def test_url_safety_rejects_non_public_targets(url):
    with pytest.raises(ValueError, match="Unsafe URL"):
        validate_public_http_url(url, resolver=lambda *args, **kwargs: [])


def test_url_safety_rejects_hostname_resolving_to_private_address():
    def private_resolver(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.10", port))]

    with pytest.raises(ValueError, match="Unsafe URL"):
        validate_public_http_url("https://example.test/article", resolver=private_resolver)


def test_url_safety_accepts_public_http_target():
    def public_resolver(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    validate_public_http_url("https://example.test/article", resolver=public_resolver)


def test_read_page_degrades_unsafe_search_source_without_requesting_it():
    calls = []

    result = read_page(
        "http://127.0.0.1/admin",
        http_get=lambda url, **kwargs: calls.append(url),
        url_validator=lambda url: (_ for _ in ()).throw(ValueError("Unsafe URL target")),
    )

    assert calls == []
    assert result.content == ""
    assert result.extraction_method == "unavailable"


def test_direct_html_revalidates_redirect_before_following_it():
    calls = []
    responses = iter(
        [
            RuntimeError("jina unavailable"),
            FakeResponse("", status_code=302, location="http://127.0.0.1/admin"),
        ]
    )

    def fake_get(url, **kwargs):
        calls.append((url, kwargs["follow_redirects"]))
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    def validator(url):
        if url.startswith("http://127.0.0.1"):
            raise ValueError("Unsafe URL target")

    result = read_page(
        "https://example.com/article",
        http_get=fake_get,
        url_validator=validator,
    )

    assert calls == [
        ("https://r.jina.ai/https://example.com/article", True),
        ("https://example.com/article", False),
    ]
    assert result.extraction_method == "unavailable"
