# AI Research Assistant

Search arXiv and Semantic Scholar, rank papers by the meaning of their abstracts, and read a short summary and structured findings for each top match. The Streamlit app can export the displayed papers, scores, summaries, findings, and analysis errors as CSV.

## Run locally

Use 64-bit Python 3.11 or 3.12 in a virtual environment. From the project directory on Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in the new `.env` file. The default `OPENAI_MODEL` is `gpt-4o-mini`. An optional `SEMANTIC_SCHOLAR_API_KEY` authenticates searches. Environment variables take precedence over the file. Keep `.env` private.

```sh
streamlit run app.py
```

Enter keywords or a research question and select the number of results. Open a paper card to read its findings or visit the source. A blank CSV finding corresponds to an unreported detail or an extraction failure. Check the errors column to distinguish them.

## Local inference

Set `LLM_BACKEND=local` in `.env` to run without an OpenAI key. Local mode downloads BART for abstractive summaries and Qwen2.5-1.5B-Instruct for structured extraction. Allow several GB of disk and memory for CPU inference. Both backends download MiniLM on first use. After the models are cached, local inference uses the downloaded files. Paper discovery still requires internet access. OpenAI mode sends the selected abstracts to the configured model.

## Pipeline

```python
from pipeline.search import search_papers

report = search_papers("graph neural networks", top_k=3)
for item in report.results:
    print(item.paper.title, item.score, item.summary, item.findings)
print(report.warnings)
```

- Both connectors fetch up to twice the requested count, with a minimum candidate budget of 10 and a ceiling of 100 per source. Transient HTTP failures get up to two retries. A server cooldown over 60 seconds ends that source request. If one source fails, the other can still supply results.
- Unicode-normalized title matching ignores case, spacing and punctuation. Duplicates retain the record with the longest abstract. Papers without abstracts are skipped.
- MiniLM encodes abstracts and queries into normalized vectors. SQLite caches them under `CACHE_DIR` by model and text hash. FAISS builds an in-memory inner-product index for the current candidates, which yields cosine similarity for normalized vectors. Repeat searches reuse embeddings, while source searches and text generation run again.
- LangChain prompts drive summaries and JSON extraction. Summaries are capped at 119 words. Each finding has five required keys accepting strings or null. Invalid JSON or schema triggers one additional extraction request. The app keeps successful analyses when another step fails. Findings reflect information in abstracts and may omit details available in the full text.

## Tests

```sh
python -m pytest -q
```

Tests mock academic APIs, model calls and the encoder. They exercise retry behavior, metadata mapping, title deduplication, cached cosine ranking, summary length, JSON repair and partial results.

## References

[arXiv API manual](https://info.arxiv.org/help/api/user-manual.html) · [Semantic Scholar Academic Graph API](https://api.semanticscholar.org/api-docs/graph) · [LangChain OpenAI integration](https://docs.langchain.com/oss/python/integrations/chat/openai) · [BART model card](https://huggingface.co/facebook/bart-large-cnn)
