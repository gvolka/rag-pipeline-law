"""The web app, for this computer only, and the phone line, which Twilio reaches from outside."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import answer, config, index, search, voice
from .errors import KNOWN_ERRORS

PAGE = Path(__file__).with_name("static") / "index.html"


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    type: Literal["contract", "opinion"] | None = None
    document: str | None = None


@asynccontextmanager
async def lifespan(app):
    with index.connect() as client:
        app.state.index = client
        yield


class LocalOnly:
    """Refuse requests from outside, except to the phone line, which checks Twilio's signature itself."""

    def __init__(self, app):
        self.app = app
        self.local = TrustedHostMiddleware(app, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        phone = path == "/voice" or path.startswith("/voice/")
        await (self.app if phone else self.local)(scope, receive, send)


app = FastAPI(title="lawrag", lifespan=lifespan)
app.add_middleware(LocalOnly)
app.include_router(voice.router)


@app.get("/")
def page():
    return FileResponse(PAGE)


@app.get("/api/documents")
def documents():
    return config.sources()


@app.get("/files/{doc_id}.pdf")
def pdf(doc_id: str):
    if doc_id not in {doc["id"] for doc in config.sources()}:
        raise HTTPException(404)
    return FileResponse(config.DOCUMENTS / f"{doc_id}.pdf", content_disposition_type="inline")


@app.post("/api/ask")
def ask(body: Question):
    return StreamingResponse(events(body), media_type="application/x-ndjson")


def events(body):
    """One JSON object per line: the passages first, then the answer as Claude writes it."""
    def line(kind, value):
        return json.dumps({"kind": kind, "value": value}) + "\n"

    try:
        with search.one_at_a_time:
            hits = search.search(app.state.index, body.question, doc_type=body.type, doc_id=body.document)
        yield line("passages", [describe(hit) for hit in hits])
        for kind, value in answer.stream(body.question, hits):
            if kind == "done":
                value = {"found": value.found, "truncated": value.truncated, "model": value.model}
            yield line(kind, value)
    except KNOWN_ERRORS as e:
        yield line("error", str(e))


def describe(hit):
    chunk = hit.chunk
    return {
        "doc_id": chunk.doc_id, "title": chunk.title, "type": chunk.type, "section": chunk.section,
        "page": chunk.page, "blocks": chunk.blocks, "ranks": hit.ranks,
    }
