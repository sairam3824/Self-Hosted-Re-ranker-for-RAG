from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    passages: list[str] = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, query: str) -> str:
        if not query.strip():
            raise ValueError("query must not be blank")
        return query

    @field_validator("passages")
    @classmethod
    def passages_must_not_be_blank(cls, passages: list[str]) -> list[str]:
        if any(not passage.strip() for passage in passages):
            raise ValueError("passages must not contain blank strings")
        return passages

    def model_post_init(self, __context: object) -> None:
        if self.top_k is not None and self.top_k > len(self.passages):
            raise ValueError("top_k must be less than or equal to the number of passages")


class RerankedPassage(BaseModel):
    rank: int
    index: int
    passage: str
    score: float


class RerankResponse(BaseModel):
    query: str
    results: list[RerankedPassage]
