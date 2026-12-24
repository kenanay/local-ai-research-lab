"""
Backend API Ana Modülü

FastAPI uygulamasının giriş noktası.
Local-First AI Systems Research & Learning Platform.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.core.config import settings
from backend.routers import (
    atlas_serving,
    core_ml,
    data,
    multimodal,
    production,
    rag,
    system,
    systems,
    tokenizer,
    training,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Uygulama yaşam döngüsü (başlatma / kapatma)."""
    logger.info("Local AI Research Lab API başlatılıyor...")
    logger.info("Guided Journey, Simulator, Workspace & Lab API rotaları hazır.")
    yield
    logger.info("Local AI Research Lab API kapatılıyor...")


app = FastAPI(
    title=settings.app_title,
    description=settings.app_description,
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Güvenli CORS yapılandırması (wildcard '*' + credentials birleşimi kaldırıldı)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for _router in (
    system.router,
    data.router,
    tokenizer.router,
    core_ml.router,
    training.router,
    rag.router,
    multimodal.router,
    systems.router,
    atlas_serving.router,
    production.router,
):
    app.include_router(_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
