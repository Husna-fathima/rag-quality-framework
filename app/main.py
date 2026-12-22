import os
import secrets
import time
import logging

from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv(override=True)

from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.observability import (
    create_openai_client,
    configure_logging
)

from app.core import (
    load_docs,
    QdrantRetriever,
    Pipeline,
    OpenAIGenerator,
    create_embedder
)

from    uuid import uuid4
from app.observability import log_event

logger = logging.getLogger(__name__)


class Query(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=500
    )

    @field_validator("question")
    @classmethod
    def clean(cls, value):

        if not value.strip():
            raise ValueError("Question cannot be blank")

        return value.strip()


class Answer(BaseModel):

    answer: str
    citations: list[str]
    abstained: bool
    latency_ms: float
    run_id: str
    mode: str


@asynccontextmanager
async def lifespan(app):
    configure_logging()

    mode = os.getenv("APP_MODE", "local")

    if mode not in {"local", "live"}:
        raise ValueError("Invalid APP_MODE")

    docs = load_docs()

    client = None
    retriever = None

    try:

        if mode == "live":


            # client = OpenAI(
            #     timeout=25,
            #     max_retries=1
            # )
            client = create_openai_client()

            embed = create_embedder(
                client,
                os.getenv(
                    "EMBEDDING_MODEL",
                    "text-embedding-3-small"
                )
            )

            retriever = QdrantRetriever(
                docs,
                embed=embed
            )

            generator = OpenAIGenerator(
                client,
                os.getenv(
                    "OPENAI_MODEL",
                    "gpt-4.1-mini"
                )
            )

        else:

            retriever = QdrantRetriever(docs)
            generator = None

        app.state.mode = mode
        app.state.pipeline = Pipeline(
            retriever=retriever,
            generator=generator,
            threshold=0.30 if mode == "live" else 0.20
        )

        yield

    finally:

        if retriever is not None:
            retriever.close()

        if client is not None:
            client.close()


app = FastAPI(
    title="RAG Quality Lab",
    version="0.1.0",
    lifespan=lifespan
)

@app.middleware("http")
async def monitor_requests(request, call_next):

    request.state.request_id = uuid4()

    start = time.perf_counter()

    response = await call_next(request)

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    request_id = str(
        request.state.request_id
    )

    response.headers["X-Request-ID"] = (
        request_id
    )

    log_event(
        "http_request",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=round(latency_ms, 2)
    )

    return response


@app.get("/health")
def health(request: Request):

    return {
        "status": "ok",
        "mode": getattr(
            request.app.state,
            "mode",
            os.getenv("APP_MODE", "local")
        )
    }


@app.get("/ready")
def ready(request: Request):

    if getattr(request.app.state, "pipeline", None) is None:
        raise HTTPException(
            status_code=503,
            detail="Service not ready"
        )

    return {
        "status": "ready",
        "mode": getattr(
            request.app.state,
            "mode",
            os.getenv("APP_MODE", "local")
        )
    }


@app.post("/ask", response_model=Answer)
def ask(query: Query, request: Request):

    expected_key = os.getenv("APP_API_KEY", "")
    if expected_key:
        provided_key = request.headers.get("x-api-key", "")
        if not secrets.compare_digest(provided_key, expected_key):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized"
            )

    try:

        result = request.app.state.pipeline.invoke(
            query.question,
            run_id=request.state.request_id,
            source="api"
        )

    except Exception as exc:

        logger.warning(
            "rag_failure type=%s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=503,
            detail="RAG service temporarily unavailable"
        ) from None

    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "abstained": result["abstained"],
        "latency_ms": result["latency_ms"],
        "run_id": result["run_id"],
        "mode": getattr(
            request.app.state,
            "mode",
            os.getenv("APP_MODE", "local")
        )
    }