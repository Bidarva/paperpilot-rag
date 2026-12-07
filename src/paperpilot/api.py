"""FastAPI service.

Run:  uvicorn paperpilot.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .rag import PaperPilot

app = FastAPI(title="PaperPilot API", version=__version__,
              description="Ask questions about research papers and get answers with citations.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000,
                          examples=["How does conformal prediction quantify uncertainty?"])
    k: int | None = Field(None, ge=1, le=20, description="Number of passages to retrieve")


class SourceOut(BaseModel):
    id: int
    source: str
    page: int | None
    score: float
    snippet: str
    label: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceOut]
    cited: list[int]
    mode: str


@lru_cache
def get_pilot() -> PaperPilot:
    return PaperPilot()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, pilot: PaperPilot = Depends(get_pilot)) -> dict:
    try:
        return pilot.ask(req.question, k=req.k).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
