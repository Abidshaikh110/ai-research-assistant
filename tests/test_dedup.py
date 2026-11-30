"""Regression tests for citation title matching."""
from dataclasses import replace

from models import Paper
from pipeline.dedup import deduplicate


def test_cross_source_duplicates_keep_richer_abstract_in_original_position() -> None:
    first = Paper("Graph-Based Retrieval", (), "", None, "a", "arXiv")
    other = replace(first, title="Graph-Based Generation")
    richer = replace(first, title=" GRAPH based  retrieval. ", abstract="Results.", source="Semantic Scholar")
    assert deduplicate([first, other, richer, first]) == [richer, other]


def test_unicode_and_stable_ties() -> None:
    paper = Paper("Ｃafé", (), "Text", None, "a", "arXiv")
    assert deduplicate([paper, replace(paper, title="CAFE\u0301")]) == [paper]
    assert deduplicate([]) == []
