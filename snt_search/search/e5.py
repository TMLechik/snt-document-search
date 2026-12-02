from __future__ import annotations

from collections.abc import Callable
from functools import cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


DEFAULT_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_TOKENS = 512
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def resolve_model(model: str) -> tuple[Path, str]:
    local_path = Path(model)
    if local_path.is_dir():
        # A local directory can change without changing its name.
        fingerprint = sha256()
        for path in sorted(local_path.iterdir()):
            if not path.is_file() or path.suffix not in {
                ".json", ".safetensors", ".model", ".txt", ".tiktoken", ".vocab"
            }:
                continue
            file_hash = sha256()
            with path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    file_hash.update(block)
            fingerprint.update(path.name.encode("utf-8") + b"\0" + file_hash.digest())
        return local_path.resolve(), f"sha256:{fingerprint.hexdigest()}"

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot = Path(snapshot_download(model, local_files_only=True))
    except LocalEntryNotFoundError as error:
        raise FileNotFoundError(
            f"Модель {model!r} отсутствует в локальном кэше. "
            "Скачай веса отдельно или укажи локальный каталог модели."
        ) from error
    return snapshot, f"revision:{snapshot.name}"


def prepare_encoder(
    model: str, device: str, batch_size: int, max_tokens: int
) -> tuple[dict[str, int | str], Callable[[], E5Encoder]]:
    model_path, fingerprint = resolve_model(model)
    settings = {
        "model": model,
        "model_fingerprint": fingerprint,
        "device": device,
        "batch_size": batch_size,
        "max_tokens": max_tokens,
        "torch": version("torch"),
        "transformers": version("transformers"),
    }

    @cache
    def load_encoder() -> E5Encoder:
        return E5Encoder(
            model_path, device=device, batch_size=batch_size, max_tokens=max_tokens
        )

    return settings, load_encoder


class E5Encoder:
    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "cpu",
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if batch_size < 1 or max_tokens < 1:
            raise ValueError("Размер батча и предел токенов должны быть положительными.")
        if device not in ("cpu", "cuda"):
            raise ValueError("Устройство должно быть cpu или cuda.")

        import torch
        from transformers import AutoModel, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна в установленном PyTorch.")
        self._torch = torch
        self._device = torch.device(device)
        self._batch_size = batch_size
        self._max_tokens = max_tokens
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, use_fast=True, local_files_only=True, trust_remote_code=False
        )
        self._model = AutoModel.from_pretrained(
            model_path, use_safetensors=True, local_files_only=True, trust_remote_code=False
        )
        model_limit = min(
            self._tokenizer.model_max_length, self._model.config.max_position_embeddings
        )
        prefix_ids = self._tokenizer([QUERY_PREFIX, PASSAGE_PREFIX])["input_ids"]
        min_tokens = max(map(len, prefix_ids)) + 1
        if not min_tokens <= max_tokens <= model_limit:
            raise ValueError(f"Предел токенов модели должен быть от {min_tokens} до {model_limit}.")
        self._model.to(device=self._device, dtype=torch.float32).eval()

    def encode_queries(self, texts: list[str]) -> tuple[np.ndarray, int]:
        return self._encode(texts, QUERY_PREFIX)

    def encode_passages(self, texts: list[str]) -> tuple[np.ndarray, int]:
        return self._encode(texts, PASSAGE_PREFIX)

    def _encode(self, texts: list[str], prefix: str) -> tuple[np.ndarray, int]:
        import numpy as np

        torch = self._torch
        vectors = np.empty((len(texts), self._model.config.hidden_size), dtype=np.float32)
        truncated_count = 0
        with torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                batch = [prefix + text for text in texts[start:start + self._batch_size]]
                full_tokens = self._tokenizer(batch, truncation=False, verbose=False)
                truncated_count += sum(
                    len(tokens) > self._max_tokens for tokens in full_tokens["input_ids"]
                )
                encoded = self._tokenizer(
                    batch, padding=True, truncation=True, max_length=self._max_tokens,
                    return_tensors="pt",
                ).to(self._device)
                hidden = self._model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).bool()
                pooled = hidden.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors[start:start + len(batch)] = normalized.cpu().numpy()
        return vectors, truncated_count
