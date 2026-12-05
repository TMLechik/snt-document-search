from dataclasses import dataclass
from math import isfinite
from urllib.parse import urlsplit


DEFAULT_CONTEXT_CHUNKS = 4


@dataclass(frozen=True)
class RagSettings:
    model: str = "qwen3:4b"
    base_url: str = "http://localhost:11434"
    timeout: float = 120.0
    context_tokens: int = 4096
    context_chunks: int = DEFAULT_CONTEXT_CHUNKS

    def __post_init__(self) -> None:
        url = urlsplit(self.base_url)
        compose_ollama = url.scheme == "http" and url.netloc == "ollama:11434"
        if (
            url.scheme not in ("http", "https")
            or (url.hostname not in ("localhost", "127.0.0.1", "::1") and not compose_ollama)
            or url.username is not None
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("Укажи адрес Ollama на loopback или http://ollama:11434 в Docker Compose.")
        if url.port == 0:
            raise ValueError("Порт Ollama должен быть положительным.")
        if not self.model.strip() or self.model.strip().casefold().endswith(("-cloud", ":cloud")):
            raise ValueError("Укажи имя локальной модели Ollama.")
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Тайм-аут Ollama должен быть положительным конечным числом.")
        if self.context_tokens < 1 or self.context_chunks < 1:
            raise ValueError("Размер окна и количество фрагментов должны быть положительными.")
