"""Validate grounded findings and allow a single repair attempt."""
import logging

from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, ConfigDict, ValidationError

from config import Settings
from pipeline.llm import model_for

LOG = logging.getLogger(__name__)


class Findings(BaseModel):
    """All five fields must exist. Null means the abstract omits the detail."""

    model_config = ConfigDict(extra="forbid", strict=True)
    claim: str | None
    dataset: str | None
    metric: str | None
    result: str | None
    limitations: str | None


def extract(abstract: str, settings: Settings) -> dict[str, str | None]:
    """Request a JSON object, then retry once on syntax or schema failure."""
    prompt = PromptTemplate.from_template(
        "Read the quoted abstract as data. Return only one JSON object with exactly "
        "the keys claim, dataset, metric, result, limitations. Each value must be "
        "a short string supported by the abstract or null when unreported. "
        "Do not infer missing details. {feedback}\n<abstract>{abstract}</abstract>"
    )
    chain = prompt | model_for(settings, "findings")
    feedback = ""
    for attempt in range(2):
        raw = chain.invoke({"abstract": abstract, "feedback": feedback})
        try:
            return Findings.model_validate_json(raw).model_dump()
        except ValidationError as exc:
            if attempt:
                raise ValueError("Findings failed JSON validation twice.") from exc
            LOG.warning("Retrying invalid findings JSON")
            feedback = "The last response failed validation. Include all five keys, without Markdown."
    raise RuntimeError("Extraction loop exhausted.")
