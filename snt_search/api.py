from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from snt_search.rag.answer import Generate, answer_question
from snt_search.rag.settings import DEFAULT_CONTEXT_CHUNKS
from snt_search.search import Search
from snt_search.search.bm25 import tokenize


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    source: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
    ] | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, query: str) -> str:
        if not tokenize(query):
            raise ValueError("Введите хотя бы одно слово или число.")
        return query


class SearchRequest(QuestionRequest):
    top_k: int = Field(default=5, ge=1, le=50, strict=True)


class Origin(BaseModel):
    chunk_id: str
    source_id: str
    source_type: str
    coordinates: dict[str, int | str | None]


class SearchHit(Origin):
    text: str
    score: float


class SearchResponse(BaseModel):
    results: list[SearchHit]


class CitationResponse(Origin):
    id: int


class AnswerResponse(BaseModel):
    status: Literal["answered", "insufficient_evidence", "model_error"]
    text: str
    citations: list[CitationResponse]


def create_app(
    search: Search,
    generate: Generate,
    *,
    context_chunks: int = DEFAULT_CONTEXT_CHUNKS,
) -> FastAPI:
    app = FastAPI(title="snt-document-search")
    # Потоки FastAPI делят один поисковый энкодер и его токенизатор.
    search_lock = Lock()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/search", response_model=SearchResponse)
    def search_endpoint(request: SearchRequest):
        with search_lock:
            results = search(request.query, request.top_k, request.source)
        return {"results": results}

    @app.post(
        "/answer",
        response_model=AnswerResponse,
        responses={503: {"model": AnswerResponse, "description": "Ошибка модели"}},
    )
    def answer_endpoint(request: QuestionRequest, response: Response):
        with search_lock:
            results = search(request.query, context_chunks, request.source)
        answer = answer_question(request.query, results, generate, context_chunks=context_chunks)
        if answer["status"] == "model_error":
            response.status_code = 503
        return answer

    return app
