"""Exercise ranking, cached retrieval and analysis without downloading models."""
import json
from unittest.mock import Mock

import numpy as np
import pytest
from langchain_core.runnables import RunnableLambda

from config import Settings
from models import Paper
from pipeline import embeddings, extractor, summarizer
from pipeline.search import search_papers
from sources import arxiv_source, semantic_scholar_source


def test_rank_and_warm_cache(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    papers = [Paper(str(i), (), t, 2024, "url", "source") for i, t in enumerate(["far", "near"])]
    basis = np.eye(2, 384, dtype=np.float32)
    fake = Mock()
    fake.encode.return_value = basis[[0, 1, 1]]
    monkeypatch.setattr(embeddings, "encoder", lambda: fake)
    for _ in range(2):
        assert embeddings.rank("topic", papers, 1, tmp_path) == [(papers[1], 1.0)]
    fake.encode.assert_called_once()


def test_analysis_retry_and_summary_limit(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings("local", "", "", "", tmp_path)
    data = dict.fromkeys(["claim", "dataset", "metric", "result", "limitations"])
    replies = iter(['{"claim":7}', json.dumps(data)])
    monkeypatch.setattr(extractor, "model_for", lambda *_: RunnableLambda(lambda _: next(replies)))
    assert extractor.extract("text", settings) == data
    monkeypatch.setattr(summarizer, "model_for", lambda *_: RunnableLambda(lambda _: "word " * 140))
    assert len(summarizer.summarize("text", settings).split()) == 119


def test_one_source_failure_preserves_results(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    paper = Paper("A study", (), "Abstract", 2024, "url", "Semantic Scholar")
    monkeypatch.setattr(arxiv_source, "search", Mock(side_effect=TimeoutError))
    monkeypatch.setattr(semantic_scholar_source, "search", Mock(return_value=[paper, paper]))
    ranker = Mock(return_value=[(paper, 0.8)])
    monkeypatch.setattr(embeddings, "rank", ranker)
    monkeypatch.setattr(summarizer, "summarize", Mock(return_value="Summary"))
    monkeypatch.setattr(extractor, "extract", Mock(side_effect=ValueError))
    report = search_papers("query", 1, Settings("local", "", "", "", tmp_path))
    ranker.assert_called_once_with("query", [paper], 1, tmp_path)
    assert report.results[0].summary == "Summary"
    assert report.results[0].errors and "arXiv" in report.warnings[0]
