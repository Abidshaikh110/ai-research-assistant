"""Stable title-based deduplication."""
import unicodedata
from collections.abc import Iterable

from models import Paper


def deduplicate(papers: Iterable[Paper]) -> list[Paper]:
    """Ignore punctuation, case and spacing. Prefer the most complete abstract."""
    unique: dict[str, Paper] = {}
    for paper in papers:
        title = unicodedata.normalize("NFKC", paper.title).casefold()
        key = "".join(char for char in title if char.isalnum() or unicodedata.category(char) == "Sm")
        if key and (key not in unique or len(paper.abstract.strip()) > len(unique[key].abstract.strip())):
            unique[key] = paper
    return list(unique.values())
