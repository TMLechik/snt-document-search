from collections.abc import Callable
from functools import cache
from math import isfinite

from snt_search.search import Search, SearchResult


RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_TOP_N = 20
RERANK_BATCH_SIZE = 4
RERANK_MAX_TOKENS = 512
PairScorer = Callable[[str, list[str]], list[float]]


class BGEReranker:
    def __init__(self, device: str, batch_size: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна для reranker.")
        self._torch = torch
        self._device = torch.device(device)
        self._batch_size = batch_size
        dtype = torch.float16 if device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(
            RERANKER_MODEL, use_fast=True, local_files_only=True, trust_remote_code=False
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            RERANKER_MODEL, dtype=dtype, use_safetensors=True,
            local_files_only=True, trust_remote_code=False,
        ).to(self._device).eval()

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        scores: list[float] = []
        with self._torch.inference_mode():
            for start in range(0, len(passages), self._batch_size):
                batch = passages[start:start + self._batch_size]
                tokens = self._tokenizer(
                    [query] * len(batch), batch, padding=True, truncation=True,
                    max_length=RERANK_MAX_TOKENS, return_tensors="pt",
                ).to(self._device)
                logits = self._model(**tokens).logits.squeeze(-1)
                scores.extend(logits.float().cpu().tolist())
        return scores


def make_bge_scorer(device: str, batch_size: int) -> PairScorer:
    if device not in ("cpu", "cuda") or batch_size < 1:
        raise ValueError("Для reranker нужны устройство cpu или cuda и положительный батч.")

    @cache
    def load_model() -> BGEReranker:
        return BGEReranker(device, batch_size)

    def score_pairs(query: str, passages: list[str]) -> list[float]:
        return load_model().score_pairs(query, passages) if passages else []

    return score_pairs


def make_reranked_search(
    retrieve: Search, score_pairs: PairScorer, top_n: int = RERANK_TOP_N
) -> Search:
    if top_n < 1:
        raise ValueError("top_n должен быть положительным целым числом")

    def search(query: str, top_k: int = 5, source: str | None = None) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k должен быть положительным целым числом")
        candidates = retrieve(query, top_k=top_n, source=source)[:top_n]
        if not candidates:
            return []

        scores = score_pairs(query, [hit["text"] for hit in candidates])
        if len(scores) != len(candidates) or not all(isfinite(score) for score in scores):
            raise ValueError("Reranker должен вернуть одну конечную оценку на фрагмент.")
        results: list[SearchResult] = [
            {**hit, "score": float(score)} for hit, score in zip(candidates, scores, strict=True)
        ]
        results.sort(key=lambda hit: -hit["score"])
        return results[:top_k]

    return search
