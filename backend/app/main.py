"""
main.py — FastAPI entrypoint del Smart Real Estate Agent.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import pathlib

from app.core.config import TITULO_APLICACION, DESCRIPCION_APLICACION, VERSION_APLICACION
from app.routers.valuacion import enrutador as enrutador_valuacion

# ─── Instancia de la aplicación ───────────────────────────────────────────────
aplicacion = FastAPI(
    title=TITULO_APLICACION,
    description=DESCRIPCION_APLICACION,
    version=VERSION_APLICACION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── CORS (permite peticiones desde el frontend) ──────────────────────────────
aplicacion.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routers ──────────────────────────────────────────────────────────────────
aplicacion.include_router(enrutador_valuacion)

# ─── Servir frontend estático ─────────────────────────────────────────────────
DIRECTORIO_FRONTEND = pathlib.Path(__file__).parent.parent.parent / "frontend"

if DIRECTORIO_FRONTEND.exists():
    aplicacion.mount("/static", StaticFiles(directory=str(DIRECTORIO_FRONTEND)), name="static")

    @aplicacion.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(str(DIRECTORIO_FRONTEND / "index.html"))


# ─── Health check ─────────────────────────────────────────────────────────────
@aplicacion.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "app": TITULO_APLICACION, "version": VERSION_APLICACION}
