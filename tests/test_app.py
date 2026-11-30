"""Verify the Streamlit form, result card and CSV with an offline search."""
import csv
import io
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from app import export_csv
from models import Paper, Result
from pipeline import search


def test_search_card_and_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    paper = Paper("One paper", ("Ada", "Li"), "Abstract", 2025, "https://example.org/p", "arXiv")
    item = Result(paper, 0.85, "Summary.", {"claim": "A, B", "dataset": None, "metric": None,
                                          "result": "Improved", "limitations": None})
    report = search.Report([item])
    mock_search = Mock(return_value=report)
    monkeypatch.setattr(search, "search_papers", mock_search)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    app.text_input[0].set_value("topic")
    app.slider[0].set_value(3)
    app.button[0].click().run()
    assert not app.exception
    assert app.expander[0].label == paper.title
    assert app.get("download_button")[0].label == "Export results as CSV"
    assert mock_search.call_args.args[:2] == ("topic", 3)
    row, = csv.DictReader(io.StringIO(export_csv(report).decode("utf-8-sig")))
    assert (row["authors"], row["claim"], row["dataset"], row["url"]) == (
        "Ada, Li", "A, B", "", paper.url)
