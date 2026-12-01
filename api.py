
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag import RAGPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.pipeline = RAGPipeline()

    yield


app = FastAPI(
    title="Research Paper Intelligence",
    version="0.1.0",
    lifespan=lifespan
)


class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    source: str | None = None


@app.get("/health")
def health():

    return {"status": "ok"}


@app.post("/api/ask")
def ask(request: QuestionRequest):

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    return app.state.pipeline.ask(
        question=request.question,
        source=request.source
    )
