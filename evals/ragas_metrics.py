"""RAGAS-based answer quality metrics, version-adaptive.

Supports both RAGAS APIs:

* ``ragas >= 0.4`` - the collections API (``EvaluationDataset`` + metric classes)
* ``ragas 0.2 / 0.3`` - the legacy dataset API (``datasets.Dataset`` + metric instances)

The judge LLM is Groq (via ``langchain-groq``) and embeddings come from
sentence-transformers, wrapped so RAGAS can call them.

If RAGAS, the judge or the embeddings are unavailable, ``evaluate_samples``
returns an empty dict. The runner reports those metrics as "not evaluated"
instead of silently substituting a cosine-similarity proxy that looks like a
RAGAS score but is not one.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_MODEL = "llama-3.3-70b-versatile"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# RAGAS metric/column name -> canonical name used in this project's reports.
_METRIC_ALIASES = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevance",
    "answer_relevance": "answer_relevance",
    "context_precision": "context_precision",
    "llm_context_precision_without_reference": "context_precision",
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
    "answer_correctness": "answer_correctness",
    "factual_correctness": "factual_correctness",
}


@dataclass
class Sample:
    """One evaluated question/answer pair."""

    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    ground_truth: str = ""


def ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on the environment
        logger.warning("RAGAS unavailable: %s", exc)
        return False
    return True


def ragas_version() -> tuple[int, ...]:
    """RAGAS major/minor version without importing the package."""
    try:
        from importlib.metadata import version

        parts = version("ragas").split(".")[:2]
    except Exception:
        return (0, 0)
    numbers = []
    for part in parts:
        digits = "".join(ch for ch in part if ch.isdigit())
        numbers.append(int(digits) if digits else 0)
    return tuple(numbers) or (0, 0)


def get_judge_llm(model: str | None = None):
    """Groq chat model for RAGAS, or None when it cannot be configured."""
    try:
        from langchain_groq import ChatGroq
    except ImportError:
        logger.warning("langchain-groq is not installed; cannot build the RAGAS judge")
        return None

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        logger.warning("GROQ_API_KEY is not set; skipping RAGAS scoring")
        return None

    return ChatGroq(
        groq_api_key=api_key,
        model=model or os.getenv("EVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
        temperature=0.0,
        max_tokens=1024,
    )


def get_embeddings(model_name: str | None = None):
    """LangChain-compatible embeddings backed by sentence-transformers."""
    try:
        from langchain_core.embeddings import Embeddings
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        logger.warning("Embeddings unavailable for RAGAS: %s", exc)
        return None

    class _SentenceTransformerEmbeddings(Embeddings):
        def __init__(self, name: str) -> None:
            self._model = SentenceTransformer(name)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[float(x) for x in vec] for vec in self._model.encode(list(texts))]

        def embed_query(self, text: str) -> list[float]:
            return [float(x) for x in self._model.encode(text)]

    return _SentenceTransformerEmbeddings(
        model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )


def _normalize_frame(frame) -> dict[str, float]:
    """Map a RAGAS result dataframe to canonical metric name -> mean score."""
    buckets: dict[str, list[float]] = {}
    for column in frame.columns:
        raw_name = str(column).split("[")[0].strip().lower()
        canonical = _METRIC_ALIASES.get(raw_name)
        if canonical is None:
            continue
        for value in frame[column].tolist():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if number == number:  # drop NaN
                buckets.setdefault(canonical, []).append(number)
    return {
        name: round(sum(values) / len(values), 4)
        for name, values in buckets.items()
        if values
    }


def _evaluate_collections(samples: list[Sample], llm, embeddings) -> dict[str, float]:
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithoutReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    rows = [
        SingleTurnSample(
            user_input=sample.question,
            retrieved_contexts=sample.contexts or None,
            response=sample.answer,
            reference=sample.ground_truth or None,
        )
        for sample in samples
    ]
    dataset = EvaluationDataset(samples=rows)

    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithoutReference()]
    if any(sample.ground_truth for sample in samples):
        metrics.extend([LLMContextRecall(), FactualCorrectness()])

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        show_progress=False,
        raise_exceptions=False,
    )
    return _normalize_frame(result.to_pandas())


def _evaluate_legacy(samples: list[Sample], llm, embeddings) -> dict[str, float]:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    data = {
        "question": [sample.question for sample in samples],
        "answer": [sample.answer for sample in samples],
        "contexts": [sample.contexts for sample in samples],
    }
    metrics = [faithfulness, answer_relevancy, context_precision]

    if any(sample.ground_truth for sample in samples):
        data["ground_truth"] = [sample.ground_truth for sample in samples]
        metrics.extend([context_recall, answer_correctness])

    result = evaluate(
        Dataset.from_dict(data),
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
    )
    return _normalize_frame(result.to_pandas())


def evaluate_samples(samples: list[Sample], judge_model: str | None = None) -> dict[str, float]:
    """Score samples with RAGAS. Returns {} when evaluation is not possible."""
    samples = [s for s in samples if s.question.strip() and s.answer.strip()]
    if not samples:
        return {}
    if not ragas_available():
        return {}

    llm = get_judge_llm(judge_model)
    if llm is None:
        return {}
    embeddings = get_embeddings()
    if embeddings is None:
        return {}

    try:
        if ragas_version() >= (0, 4):
            return _evaluate_collections(samples, llm, embeddings)
        return _evaluate_legacy(samples, llm, embeddings)
    except Exception as exc:  # pragma: no cover - needs live judge
        logger.error("RAGAS evaluation failed: %s", exc)
        return {}


def overall_score(scores: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted mean over the metrics that are actually present."""
    total = 0.0
    weight_sum = 0.0
    for name, weight in weights.items():
        value = scores.get(name)
        if value is None:
            continue
        total += float(value) * float(weight)
        weight_sum += float(weight)
    return round(total / weight_sum, 4) if weight_sum else 0.0
