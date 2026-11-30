"""Offline connector and retry contract tests."""
import json
from unittest.mock import Mock

import pytest
import requests

from sources import arxiv_source, http, semantic_scholar_source


def response(body: str, status: int = 200) -> requests.Response:
    """Create a real Requests response without a socket."""
    result = requests.Response()
    result.status_code = status
    result._content = body.encode()
    return result


@pytest.fixture(autouse=True)
def network(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace all HTTP access and waits for every connector test."""
    transport = Mock(side_effect=AssertionError("Unexpected request"))
    monkeypatch.setattr(requests, "get", transport)
    monkeypatch.setattr(http.time, "sleep", Mock())
    return transport


def test_arxiv_retries_and_maps_feed(network: Mock) -> None:
    feed = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/1</id>
    <title> A   study </title><author><name>Ada</name></author><published>2024-02-01</published>
    <summary>The abstract.</summary></entry></feed>"""
    network.side_effect = [requests.Timeout(), response(feed)]
    paper, = arxiv_source.search("topic", 3)
    assert (paper.title, paper.authors, paper.abstract, paper.year, paper.url, paper.source) == (
        "A study", ("Ada",), "The abstract.", 2024, "https://arxiv.org/abs/1", "arXiv")
    assert network.call_args.kwargs["params"]["max_results"] == 3
    assert network.call_count == 2


def test_scholar_rate_limit_then_success(network: Mock) -> None:
    limited = response("", 429)
    limited.headers["Retry-After"] = "6"
    row = {"title": "A study", "authors": [{"name": "Ada"}], "abstract": None,
           "year": 2025, "url": "https://example.org/paper"}
    network.side_effect = [limited, response(json.dumps({"data": [row, row]}))]
    paper, = semantic_scholar_source.search("topic", 1, "test-token")
    assert (paper.title, paper.year, paper.abstract, paper.authors, paper.url, paper.source) == (
        "A study", 2025, "", ("Ada",), row["url"], "Semantic Scholar")
    assert network.call_args.kwargs["headers"] == {"x-api-key": "test-token"}
    assert network.call_args.kwargs["params"]["limit"] == 1
    http.time.sleep.assert_called_with(6)


@pytest.mark.parametrize("status,attempts", [(401, 1), (503, 3)])
def test_http_errors_are_bounded(network: Mock, status: int, attempts: int) -> None:
    network.side_effect = [response("", status) for _ in range(attempts)]
    with pytest.raises(requests.HTTPError):
        semantic_scholar_source.search("query", 2)
    assert network.call_count == attempts


@pytest.mark.parametrize("connector", [arxiv_source.search, semantic_scholar_source.search])
def test_empty_request_skips_network(network: Mock, connector) -> None:
    assert connector(" ", 3) == connector("query", 0) == []
    network.assert_not_called()
