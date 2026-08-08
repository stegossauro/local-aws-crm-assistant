"""FastAPI interface.

Typed request/response contracts, so the UI and any future client share one
definition of an answer. Every response carries its sources, its trace id, its
timings, and -- in Bedrock mode -- its token usage and cost, so the API is the
observability surface as well as the query surface.

Mode is chosen per request rather than per process. One server can therefore
answer the same question both ways without a restart, which is what makes the
mode switch demonstrable rather than merely configured.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from crm_assistant.assistant import Assistant
from crm_assistant.config import settings
from crm_assistant.generation import (
    MODES,
    CostLedger,
    GenerationError,
    make_provider,
)
from crm_assistant.generation.pricing import UnpricedModelError
from crm_assistant.logging import configure_logging, get_logger

log = get_logger(__name__)

_state: dict[str, Any] = {}
_views: dict[str, Assistant] = {}

Mode = Literal["local", "bedrock"]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load the index once at startup rather than per request.

    The embedding model and FAISS index cost seconds to load; doing it per
    request would dominate latency. Both modes then share that single load.
    """
    configure_logging(settings.log_level)
    try:
        assistant = Assistant.create(make_provider(settings.mode))
        _state["assistant"] = assistant
        _views[settings.mode] = assistant
        log.info("api_ready", chunks=len(assistant.index), mode=settings.mode)
    except FileNotFoundError as exc:
        # Start anyway so /health can explain what is wrong instead of the
        # process dying with a traceback the reviewer has to interpret.
        _state["error"] = str(exc)
        log.error("api_start_failed", error=str(exc))
    yield
    if loaded := _state.get("assistant"):
        loaded.close()  # views share this connection; closing once is correct
    _views.clear()


app = FastAPI(
    title="CRM Assistant",
    version="0.2.0",
    description="Grounded RAG assistant over internal CRM data. Local or AWS Bedrock.",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=40)
    mode: Mode | None = Field(
        default=None, description="Generation mode; defaults to the server's CRM_MODE."
    )


class SourceOut(BaseModel):
    ref: str
    source_type: str
    record_id: str
    origin: str
    title: str = ""
    excerpt: str = ""


class ConflictOut(BaseModel):
    kind: str
    topic: str
    positions: list[dict[str, str]]
    quotes: list[str] = []


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceOut]
    mode: str
    model: str
    intent: str
    trace_id: str
    refused: bool
    exact: bool
    invalid_citations: list[str]
    # Which retrieved sources the answer used, and the disagreements and
    # instruction-like content found in them. Detected before generation, so
    # these are populated whether or not the answer text mentions them.
    cited_refs: list[str] = []
    source_types: list[str] = []
    conflicts: list[ConflictOut] = []
    flagged_sources: list[str] = []
    error: str = ""
    timings_ms: dict[str, float]
    usage: dict[str, float]
    notes: list[str]


class ModeHealth(BaseModel):
    available: bool
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    detail: str
    chunks: int = 0
    default_mode: str = settings.mode
    modes: dict[str, ModeHealth] = {}


class CostResponse(BaseModel):
    spent_usd: float
    ceiling_usd: float
    remaining_usd: float
    budget_eur: float
    summary: str


def _base() -> Assistant:
    if "assistant" not in _state:
        raise HTTPException(
            status_code=503,
            detail=_state.get("error", "index not loaded; run `make ingest && make index`"),
        )
    return _state["assistant"]  # type: ignore[no-any-return]


def _for_mode(mode: str | None) -> Assistant:
    """An assistant for `mode`, reusing the one loaded index.

    Providers are built lazily and cached, so a server whose AWS credentials are
    absent still serves local mode perfectly -- Bedrock only fails when someone
    actually asks for it.
    """
    resolved = mode or settings.mode
    base = _base()
    if resolved not in _views:
        try:
            _views[resolved] = base.with_provider(make_provider(resolved))
        except (UnpricedModelError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _views[resolved]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if "assistant" not in _state:
        return HealthResponse(status="degraded", detail=_state.get("error", "not loaded"))
    base = _state["assistant"]

    modes: dict[str, ModeHealth] = {}
    for mode in MODES:
        try:
            provider = _views[mode].provider if mode in _views else make_provider(mode)
            available, detail = provider.health()
        except Exception as exc:  # noqa: BLE001 - health must never raise
            available, detail = False, str(exc)
        modes[mode] = ModeHealth(available=available, detail=detail)

    default_ok = modes[settings.mode].available
    return HealthResponse(
        status="ok" if default_ok else "degraded",
        detail=modes[settings.mode].detail,
        chunks=len(base.index),
        default_mode=settings.mode,
        modes=modes,
    )


@app.get("/cost", response_model=CostResponse)
def cost() -> CostResponse:
    """Measured Bedrock spend, from the same ledger that enforces the ceiling."""
    ledger = CostLedger()
    return CostResponse(
        spent_usd=round(ledger.total_usd(), 6),
        ceiling_usd=round(ledger.ceiling_usd, 4),
        remaining_usd=round(ledger.remaining_usd(), 6),
        budget_eur=settings.bedrock_budget_eur,
        summary=ledger.summary(),
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    assistant = _for_mode(request.mode)
    try:
        answer = assistant.ask(request.question, top_k=request.top_k)
    except GenerationError as exc:
        # 502: an upstream dependency failed, not a bad request.
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AskResponse(**answer.to_dict())


@app.get("/sources/{source_type}/{record_id}")
def source_detail(source_type: str, record_id: str) -> dict[str, str]:
    """Fetch the full text behind a citation, so an answer can be audited.

    Lookup is by opaque record id against the indexed chunks -- never by a
    filesystem path from the caller, so this cannot be used to read arbitrary
    local files.
    """
    assistant = _base()
    wanted = f"{source_type}:{record_id}"
    for chunk in assistant.index.chunks:
        if chunk.chunk_id == wanted or chunk.record_id == record_id:
            return {
                "ref": chunk.citation(),
                "source_path": chunk.source_path,
                "title": chunk.title,
                "text": chunk.text,
            }
    raise HTTPException(status_code=404, detail=f"no source {wanted}")
