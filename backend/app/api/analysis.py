from fastapi import APIRouter, HTTPException

from app.schemas.document import (
    SimilarityRequest,
    EigenRequest
)

from app.engine.similarity import cosine_similarity
from app.engine.eigen import calculate_eigen

router = APIRouter(
    prefix="/analysis",
    tags=["Mathematical Analysis"]
)


@router.post("/similarity")
def compare_vectors(payload: SimilarityRequest):

    try:
        score = cosine_similarity(
            payload.vector_a,
            payload.vector_b
        )

        return {
            "similarity": score
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@router.post("/eigen")
def eigen_analysis(payload: EigenRequest):

    try:
        result = calculate_eigen(payload.matrix)

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )