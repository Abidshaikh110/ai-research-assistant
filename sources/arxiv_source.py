
"""Search arXiv's Atom feed."""
import re
import threading
import time
import xml.etree.ElementTree as ET

from models import Paper
from sources.http import get

NS = {"a": "http://www.w3.org/2005/Atom"}
_LOCK = threading.Lock()
_next_request = 0.0


def search(query: str, max_results: int) -> list[Paper]:
    """Fetch up to 100 relevance-ranked records, spacing calls across sessions."""
    if not query.strip() or max_results < 1:
        return []

    limit = min(max_results, 100)
    terms = re.findall(r"[^\W_]+", query, flags=re.UNICODE)

    if not terms:
        return []

    params = {
        "search_query": " AND ".join(
            f'all:"{term}"' for term in terms
        ),
        "start": 0,
        "max_results": limit,
        "sortBy": "relevance"
    }

    global _next_request

    with _LOCK:
        time.sleep(max(0, _next_request - time.monotonic()))

        try:
            response = get(
                "https://export.arxiv.org/api/query",
                params,
                minimum_delay=3
            )
        finally:
            _next_request = time.monotonic() + 3

    papers = []

    for entry in ET.fromstring(response.content).findall(
        "a:entry", NS
    )[:limit]:

        def value(tag: str) -> str:
            return " ".join(
                entry.findtext("a:" + tag, "", NS).split()
            )

        title = value("title")
        url = value("id")
        year = value("published")[:4]

        if "arxiv.org/api/errors" in url:
            raise ValueError("arXiv rejected the search.")

        if title and url:
            authors = tuple(
                n.text.strip()
                for n in entry.findall("a:author/a:name", NS)
                if n.text
            )

            papers.append(
                Paper(
                    title,
                    authors,
                    value("summary"),
                    int(year) if year.isdigit() else None,
                    url,
                    "arXiv"
                )
            )

    return papers
