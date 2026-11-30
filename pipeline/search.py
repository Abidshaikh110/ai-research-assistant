
"""Orchestrate retrieval and concurrent analysis of top-ranked papers."""
import logging
from concurrent.futures import ThreadPoolExecutor

from dataclasses import dataclass, field

from config import Settings, load_settings
from models import Result
from pipeline.dedup import deduplicate
from sources import arxiv_source, semantic_scholar_source

LOG = logging.getLogger(__name__)

# Limit concurrency to avoid sending too many requests at once.
MAX_WORKERS = 4


@dataclass
class Report:
    """Ranked results and source-level status for interactive and scripted callers."""

    results: list[Result] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def search_papers(
    query: str,
    top_k: int = 5,
    settings: Settings | None = None
) -> Report:
    """Search sources concurrently, rank papers, and analyze them concurrently."""

    from pipeline.embeddings import rank
    from pipeline.extractor import extract
    from pipeline.summarizer import summarize

    query = query.strip()

    if not query or not 1 <= top_k <= 50:
        raise ValueError("Enter a query and choose between 1 and 50 results.")

    settings = settings or load_settings()

    if settings.backend == "openai" and not settings.openai_key:
        raise ValueError("Set OPENAI_API_KEY in .env or choose another backend.")

    if settings.backend == "groq" and not settings.groq_key:
        raise ValueError("Set GROQ_API_KEY in your .env file.")

    report = Report()
    limit = max(10, top_k * 2)

    # Stage 1: Search both sources simultaneously.
    sources = [
        ("arXiv", arxiv_source.search, {}),
        (
            "Semantic Scholar",
            semantic_scholar_source.search,
            {"api_key": settings.scholar_key}
        ),
    ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            (name, executor.submit(connector, query, limit, **kwargs))
            for name, connector, kwargs in sources
        ]

        for name, future in futures:
            try:
                report.results.extend([])  # Keep report initialization explicit.
                papers = future.result()
                if not hasattr(report, "_candidates"):
                    report._candidates = []
                report._candidates.extend(papers)
            except Exception as exc:
                LOG.exception("%s search failed: %s", name, exc)
                report.warnings.append(
                    f"{name} search failed ({type(exc).__name__})."
                )

    candidates = getattr(report, "_candidates", [])

    # Stage 2: Deduplicate and rank papers.
    unique = deduplicate(candidates)
    eligible = [paper for paper in unique if paper.abstract.strip()]

    if len(unique) > len(eligible):
        report.warnings.append(
            f"Skipped {len(unique) - len(eligible)} papers without an abstract."
        )

    ranked = rank(query, eligible, top_k, settings.cache_dir)

    # Create results in ranking order.
    report.results = [
        Result(paper, score)
        for paper, score in ranked
    ]

    # Stage 3: Generate summaries and findings concurrently.
    tasks = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for index, result in enumerate(report.results):
            tasks.append((
                index,
                "summary",
                result.paper.title,
                executor.submit(summarize, result.paper.abstract, settings)
            ))

            tasks.append((
                index,
                "findings",
                result.paper.title,
                executor.submit(extract, result.paper.abstract, settings)
            ))

        # Collect results while preserving the original ranking order.
        for index, task_type, title, future in tasks:
            try:
                value = future.result()

                if task_type == "summary":
                    report.results[index].summary = value
                else:
                    report.results[index].findings = value

            except Exception as exc:
                LOG.exception(
                    "%s failed for %s (%s)",
                    task_type.capitalize(),
                    title,
                    type(exc).__name__
                )

                if task_type == "summary":
                    report.results[index].errors.append(
                        f"Could not generate summary ({type(exc).__name__})."
                    )
                else:
                    report.results[index].errors.append(
                        f"Could not generate findings ({type(exc).__name__})."
                    )

    return report
