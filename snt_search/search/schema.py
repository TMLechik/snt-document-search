from pydantic import BaseModel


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
