import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import cache, config, llm, verifier

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with httpx.AsyncClient(headers={"User-Agent": "claim-verifier/1.0"}) as client:
        app.state.client = client
        yield


log = logging.getLogger("uvicorn.error")
app = FastAPI(title="AI-Powered Scholarly Claim Verifier", lifespan=lifespan)


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=8, max_length=500)
    max_papers: int = Field(12, ge=4, le=25)


@app.get("/api/health")
async def health():
    return {"ok": True, "model": config.LLM_MODEL, "llm_key_set": bool(config.LLM_API_KEY)}


@app.post("/api/verify")
async def verify_claim(req: VerifyRequest):
    key = cache.make_key(req.claim, req.max_papers)
    hit = cache.get(key)
    if hit:
        hit["meta"]["cached"] = True
        return hit
    try:
        result = await verifier.verify(app.state.client, req.claim.strip(), req.max_papers)
    except llm.LLMError as e:
        log.error("Verification failed: %s", e)
        raise HTTPException(status_code=503, detail=str(e))
    result["meta"]["cached"] = False
    cache.put(key, result)
    return result


@app.get("/")
async def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)
