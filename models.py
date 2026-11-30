"""Shared records for search and analysis."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Paper:
    """Metadata supplied by a single academic index."""

    title: str
    authors: tuple[str, ...]
    abstract: str
    year: int | None
    url: str
    source: str


@dataclass
class Result:
    """A ranked paper and any available analysis."""

    paper: Paper
    score: float
    summary: str = ""
    findings: dict[str, str | None] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
