from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from app.core.config import settings
from app.core.logger import logger
from app.agent.extractor_agent import ExtractorAgent
from app.model.extraction_request import ExtractionRequest, BatchExtractionRequest
from app.model.extraction_response import ExtractionResponse, BatchExtractionResponse, ExtractedEntity
import uvicorn
import time


# Avoid SSL verification
import truststore
truststore.inject_into_ssl()


# Global references
extractor_agent: ExtractorAgent | None = None


# Async app lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    global extractor_agent
    logger.info("Initializing agent")
    extractor_agent = ExtractorAgent(settings.SPACY_MODEL)
    logger.info("Agent initialized")

    # Pause, waiting for shutdown
    yield

    # Shutdown
    logger.info("Shutdown complete")


# App init
app = FastAPI(
    title=settings.APP_NAME,
    description=settings.APP_DESC,
    version=settings.APP_VERSION,
    lifespan=lifespan
)


# Healthcheck API
@app.get("/")
async def health():
    return {
        "status": "ok",
        "model": settings.SPACY_MODEL
    }


# Extraction API
@app.post("/extract", response_model=ExtractionResponse)
async def extract(request: ExtractionRequest):
    if not extractor_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    try:
        result = extractor_agent.extract(
            text=request.text,
            known_entity_names=request.known_entity_names,
            language=request.language,
        )
        return result

    except Exception as e:
        logger.error(f"Extract API error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Extraction API - Batch
@app.post("/extract/batch", response_model=BatchExtractionResponse)
async def extract_batch(request: BatchExtractionRequest):
    t0 = time.perf_counter()
    results = []
    for item in request.items:
        result = extractor_agent.extract(
            text=item.text,
            known_entity_names=item.known_entity_names,
            language=item.language,
        )
        results.append(result)

    elapsed = (time.perf_counter() - t0) * 1000
    return BatchExtractionResponse(results=results, total_processing_time_ms=round(elapsed, 2))


# Extract entities API
@app.post("/extract/entities", response_model=list[ExtractedEntity])
async def extract_entities(request: ExtractionRequest):
    result = extractor_agent.extract(
        text=request.text,
        known_entity_names=request.known_entity_names,
        language=request.language,
    )
    return result.entities


# App launch if invoked directly
if __name__ == "__main__":
    uvicorn.run("app.main:app", host=settings.APP_HOST, port=settings.APP_PORT, log_level="warning")
