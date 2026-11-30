"""Search the Semantic Scholar Academic Graph."""
from models import Paper
from sources.http import get


def search(query: str, max_results: int, api_key: str = "") -> list[Paper]:
    """Fetch one relevance-search page with optional authenticated access."""
    if not query.strip() or max_results < 1:
        return []
    limit = min(max_results, 100)
    data = get("https://api.semanticscholar.org/graph/v1/paper/search",
               {"query": query, "limit": limit, "fields": "title,authors,abstract,year,url"},
               {"x-api-key": api_key} if api_key else {}).json()
    if not isinstance(data.get("data"), list):
        raise ValueError("Semantic Scholar returned an unexpected response.")
    papers = []
    for row in data["data"][:limit]:
        if row.get("title") and row.get("url"):
            authors = tuple(a["name"] for a in row.get("authors") or [] if a.get("name"))
            papers.append(Paper(row["title"].strip(), authors, (row.get("abstract") or "").strip(),
                                row.get("year"), row["url"], "Semantic Scholar"))
    return papers
