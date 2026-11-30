
"""LangChain model adapters for hosted or local inference."""

from functools import lru_cache
from importlib import import_module

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI

from config import Settings


@lru_cache(maxsize=2)
def local_model(task: str) -> Runnable:
    """Load BART for summaries or Qwen for JSON extraction."""
    from transformers import pipeline

    if task == "summary":
        generator = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=-1
        )

        def generate(prompt: PromptValue) -> str:
            result = generator(
                prompt.to_string(),
                truncation=True,
                max_length=145,
                min_length=5,
                do_sample=False
            )
            return result[0]["summary_text"]

    else:
        generator = pipeline(
            "text-generation",
            model="Qwen/Qwen2.5-1.5B-Instruct",
            device=-1
        )

        def generate(prompt: PromptValue) -> str:
            messages = [
                {"role": "user", "content": prompt.to_string()}
            ]

            output = generator(
                messages,
                max_new_tokens=300,
                do_sample=False,
                return_full_text=False
            )

            return output[0]["generated_text"]

    return RunnableLambda(generate)


def model_for(settings: Settings, task: str) -> Runnable:
    """Return a LangChain runnable with a plain text response."""

    if settings.backend == "local":
        return local_model(task)

    if settings.backend == "groq":
        ChatGroq = import_module("langchain_groq").ChatGroq
        model = ChatGroq(
            model=settings.model,
            api_key=settings.groq_key,
            temperature=0,
            timeout=45,
            max_retries=2
        )

        return model | StrOutputParser()

    if settings.backend == "openai":
        model = ChatOpenAI(
            model=settings.model,
            api_key=settings.openai_key,
            timeout=45,
            max_retries=2
        )

        return model | StrOutputParser()

    raise ValueError(f"Unsupported AI backend: {settings.backend}")
