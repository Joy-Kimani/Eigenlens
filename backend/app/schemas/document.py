from pydantic import BaseModel, Field
from uuid import UUID



class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20000)


class DocumentResponse(BaseModel):
    id: UUID
    title: str
    content: str


class SimilarityRequest(BaseModel):
    vector_a: list[float]
    vector_b: list[float]


class EigenRequest(BaseModel):
    matrix: list[list[float]]