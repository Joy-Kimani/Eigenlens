from fastapi import FastAPI

from app.api import documents, analysis

app = FastAPI(
    title="LatentSpace AI",
    description=(
        "An explainable intelligence engine "
        "powered by linear algebra and machine learning."
    ),
    version="0.1.0"
)


@app.get("/")
def root():
    return {
        "name": "LatentSpace AI",
        "version": "0.1.0",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


app.include_router(documents.router)
app.include_router(analysis.router)