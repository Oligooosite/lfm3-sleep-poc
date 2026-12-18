"""Evaluation metrics, LTI similarity rewards, text helpers, and Slow-LoRA MemoryRouter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
MARKDOWN_EMPH_RE = re.compile(r"(\*\*|__|`)")
EDGE_PUNCT = ".,;:!?\"'()[]{}"
MATCH_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "in", "on", "at", "to",
        "for", "with", "by", "during", "using", "is", "are", "was", "were", "be",
    }
)


def strip_thinking(text: str) -> str:
    """Remove LFM3 <think>...</think> reasoning traces before scoring."""
    cleaned = THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned:
        # Handle orphan closing tag when <think> was in the prompt or emitted mid-response
        after = cleaned.rsplit("</think>", 1)[-1].strip()
        cleaned = after if after else cleaned.split("</think>", 1)[0]
    if "<think>" in cleaned:
        # Handle truncated reasoning trace without closing tag
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def normalize_text(text: str) -> str:
    text = strip_thinking(text).lower().strip()
    text = MARKDOWN_EMPH_RE.sub("", text)
    text = UNICODE_DASH_RE.sub("-", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _content_tokens(text: str) -> set[str]:
    tokens = [tok.strip(EDGE_PUNCT) for tok in text.split()]
    return {tok for tok in tokens if tok and tok not in MATCH_STOPWORDS}


def substring_match(prediction: str, reference: str) -> float:
    """1.0 if normalized reference appears inside prediction, or all multi-fact content tokens match."""
    pred = normalize_text(prediction)
    ref = normalize_text(reference)
    if not ref:
        return 0.0
    if ref in pred:
        return 1.0
    ref_content = _content_tokens(ref)
    if len(ref_content) >= 2:
        pred_tokens = {tok.strip(EDGE_PUNCT) for tok in pred.split()}
        if ref_content.issubset(pred_tokens):
            return 1.0
    return 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = {}
    for tok in pred_tokens:
        if tok in ref_tokens:
            common[tok] = min(pred_tokens.count(tok), ref_tokens.count(tok))
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def levenshtein_similarity(prediction: str, reference: str) -> float:
    """Normalized [0, 1] Levenshtein similarity used in Sleep's LTI imitation signal."""
    pred = normalize_text(prediction)
    ref = normalize_text(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    return float(Levenshtein.normalized_similarity(pred, ref))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class MemoryRouter:
    """Lightweight TF-IDF router mapping queries to frozen Slow LoRA experts."""

    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.records: list[dict[str, Any]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        if index_path.exists():
            self.records = json.loads(index_path.read_text(encoding="utf-8"))
            self._fit()

    def _fit(self) -> None:
        if not self.records:
            return
        corpus = [r["prototype_text"] for r in self.records]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), lowercase=True, stop_words="english"
        )
        self._matrix = self._vectorizer.fit_transform(corpus)

    def register(self, adapter_name: str, task_id: int, domain: str, prototype_text: str) -> None:
        self.records = [r for r in self.records if r["adapter_name"] != adapter_name]
        self.records.append(
            {
                "adapter_name": adapter_name,
                "task_id": task_id,
                "domain": domain,
                "prototype_text": prototype_text,
            }
        )
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._fit()

    def route(self, query: str, min_similarity: float = 0.15) -> tuple[str | None, float]:
        """Return (adapter_name, score) or (None, score) if query looks like general knowledge."""
        if not self.records or self._vectorizer is None or self._matrix is None:
            return None, 0.0
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix)[0]
        best_idx = int(sims.argmax())
        best_score = float(sims[best_idx])
        if best_score < min_similarity:
            return None, best_score
        return self.records[best_idx]["adapter_name"], best_score
