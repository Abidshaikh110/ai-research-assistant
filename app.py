"""Streamlit entry point for AI Research Assistant."""
import csv
import io
import logging

import streamlit as st

from config import load_settings
from pipeline.search import Report, search_papers

FIELDS = ("claim", "dataset", "metric", "result", "limitations")


def export_csv(report: Report) -> bytes:
    """Export the displayed papers with one column per finding."""
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["title", "authors", "year", "source", "url", "abstract", "cosine_similarity",
                     "summary", *FIELDS, "errors"])
    for item in report.results:
        p = item.paper
        row = [p.title, ", ".join(p.authors), p.year, p.source, p.url, p.abstract, item.score,
               item.summary, *(item.findings.get(f) for f in FIELDS), " ".join(item.errors)]
        writer.writerow(["'" + cell if isinstance(cell, str) and cell.lstrip().startswith(
            ("=", "+", "-", "@")) else cell for cell in row])
    return out.getvalue().encode("utf-8-sig")


def main() -> None:
    """Render the search form and preserve completed results across reruns."""
    logging.basicConfig(level=logging.INFO)
    st.set_page_config(page_title="AI Research Assistant", page_icon="📚")
    st.title("AI Research Assistant")
    st.caption("Search arXiv and Semantic Scholar")
    with st.form("search"):
        query = st.text_input("Research question or keywords", placeholder="Graph neural networks for traffic forecasting")
        count = st.slider("Number of results", 1, 25, 5)
        submitted = st.form_submit_button("Search papers", type="primary")
    if submitted:
        st.session_state.pop("research", None)
        if not query.strip():
            st.warning("Enter a research question or keywords.")
            return
        try:
            with st.spinner("Searching papers and analyzing the closest matches…"):
                report = search_papers(query, count, load_settings())
                st.session_state.research = (query.strip(), report)
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            logging.getLogger(__name__).warning("Search interrupted (%s)", type(exc).__name__)
            st.error(f"Search interrupted ({type(exc).__name__}). Check model access and the cache directory.")
    if "research" not in st.session_state:
        return
    topic, report = st.session_state.research
    for warning in report.warnings:
        st.warning(warning)
    if not report.results:
        st.info("No papers with abstracts were available for this search.")
        return
    st.subheader(topic)
    st.caption(f"{len(report.results)} papers ranked by abstract similarity")
    for item in report.results:
        p = item.paper
        with st.expander(p.title):
            st.caption(f"{p.source} · {p.year or 'Year unavailable'} · Cosine similarity {item.score:.3f}")
            st.text(", ".join(p.authors) or "Authors unavailable")
            if item.summary:
                st.markdown("**Summary**")
                st.write(item.summary)
            if item.findings:
                st.markdown("**Key findings**")
                for field in FIELDS:
                    st.write(f"**{field.capitalize()}** — {item.findings[field] or 'Unreported in abstract'}")
            for error in item.errors:
                st.warning(error)
            if p.url.startswith(("https://", "http://")):
                st.link_button("Open paper", p.url)
    st.download_button("Export results as CSV", export_csv(report), "research-results.csv", "text/csv")


if __name__ == "__main__":
    main()
