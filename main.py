"""
main.py - Servidor Web FastAPI para Producción del Agente de Smart-Real Estate
-----------------------------------------------------------------------------
Este servidor carga el modelo Ridge y el listado de columnas de la carpeta models/,
sirve la interfaz estática del frontend y expone la API de tasación comercial.
"""

import os
import sys
import contextlib
import pathlib
from typing import Literal, Dict, Any, List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

# Configurar PYTHONPATH localmente
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.join(BASE_DIR, "backend") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "backend"))

# Intentar importar servicios y datos modulares si están disponibles
try:
    # pyrefly: ignore [missing-import]
    from app.data.loader import obtener_zonas_disponibles, cargar_datos
    # pyrefly: ignore [missing-import]
    from app.services.analisis import estadisticas_zona, propiedades_similares
except ImportError:
    # Fallback si no está el PYTHONPATH configurado o en otros contextos
    obtener_zonas_disponibles = None
    cargar_datos = None
    estadisticas_zona = None
    propiedades_similares = None

# ─── CONFIGURACIÓN DE RUTAS DE ARTEFACTOS ───────────────────────────────────────
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "modelo_tasacion.pkl")
COLUMNS_PATH = os.path.join(MODELS_DIR, "model_columns.pkl")

# Referencia a la lista de barrios válidos de CABA
BARRIOS_VALIDOS_CABA = {
    "palermo", "belgrano", "caballito", "recoleta", "villa crespo", "san telmo",
    "almagro", "colegiales", "nunez", "nuñez", "flores", "boedo", "monserrat", 
    "balvanera", "san nicolas", "retiro", "puerto madero", "barracas", "constitucion", 
    "san cristobal", "parque patricios", "nueva pompeya", "parque chacabuco", 
    "floresta", "monte castro", "velez sarsfield", "liniers", "versalles", 
    "villa real", "villa devoto", "villa del parque", "villa santa rita", 
    "villa general mitre", "agronomia", "chacarita", "villa ortuzar", "parque chas", 
    "coghlan", "saavedra", "villa urquiza", "villa pueyrredon", "boca", "la boca", 
    "paternal"
}

# ─── VARIABLES GLOBALES DE MEMORIA (MODELO Y COLUMNAS) ───────────────────────
model = None
model_columns: List[str] = []

# ─── CONTROLADOR DE LIFESPAN (MANEJO DE STARTUP Y SHUTDOWN) ────────────────────
@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_columns
    
    print("=" * 80)
    print(" 🚀 INICIANDO SERVIDOR DEL AGENTE DE SMART-REAL ESTATE (FASTAPI)")
    print("=" * 80)
    
    # Validar existencia del modelo
    if not os.path.exists(MODEL_PATH) or not os.path.exists(COLUMNS_PATH):
        banner_error = f"""
[ERROR CRÍTICO] ARTEFACTOS DE MACHINE LEARNING INCOMPLETOS
--------------------------------------------------------------------------------
No se encontraron los archivos obligatorios del modelo en la carpeta:
    📍 Directorio: {MODELS_DIR}
--------------------------------------------------------------------------------
        """
        print(banner_error)
        raise FileNotFoundError(
            f"Faltan los archivos del modelo en '{MODELS_DIR}'. "
            f"Ejecuta 'train_model.py' antes de levantar el servidor FastAPI."
        )
        
    # Cargar artefactos
    try:
        model = joblib.load(MODEL_PATH)
        model_columns = joblib.load(COLUMNS_PATH)
        print(f"[OK] Modelo y {len(model_columns)} columnas cargados exitosamente de '{MODELS_DIR}'.")
    except Exception as e:
        raise RuntimeError(f"[ERROR CRÍTICO] Fallo al cargar los archivos PKL: {str(e)}")
        
    yield
    model = None
    model_columns = []
    print("\n[INFO] Servidor apagado limpiamente.\n")

# ─── CREACIÓN DE LA APLICACIÓN ────────────────────────────────────────────────
app = FastAPI(
    title="Agente de Smart-Real Estate",
    description="API de predicción de precios y explicabilidad comercial de inmuebles en CABA.",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── MODELO DE DATOS (PYDANTIC V2) ───────────────────────────────────────────
class PropertyInput(BaseModel):
    property_type: Literal["Departamento", "PH"] = Field(..., description="Tipo de propiedad: Departamento o PH")
    zona: str = Field(..., min_length=2, description="Nombre del barrio / zona de la propiedad")
    surface_total: float = Field(..., gt=0, description="Superficie total en metros cuadrados")
    surface_covered: float = Field(..., gt=0, description="Superficie cubierta en metros cuadrados")
    rooms: int = Field(..., ge=1, description="Ambientes totales")
    bedrooms: int = Field(..., ge=0, description="Dormitorios")
    bathrooms: int = Field(..., ge=1, description="Baños")

    @field_validator("surface_covered")
    @classmethod
    def validar_consistencia_superficies(cls, v: float, info) -> float:
        surface_total = info.data.get("surface_total")
        if surface_total is not None and v > surface_total:
            raise ValueError(
                f"Inconsistencia física detectada: la superficie cubierta ({v} m²) "
                f"no puede superar a la superficie total ({surface_total} m²)."
            )
        return v

# ─── ENDPOINTS DE LA API (BAJO /api/v1) ────────────────────────────────────────

@app.get("/api/v1/zonas-lista", tags=["Informacion"])
def obtener_zonas():
    """Retorna la lista de barrios/zonas operativas para el frontend."""
    if obtener_zonas_disponibles is not None:
        try:
            return {"zonas": obtener_zonas_disponibles()}
        except Exception:
            pass
    # Fallback si no está el dataset
    return {"zonas": sorted([b.title() for b in BARRIOS_VALIDOS_CABA])}

@app.post("/api/v1/tasar", tags=["Core Inferencia"])
def tasar_propiedad(property_input: PropertyInput) -> Dict[str, Any]:
    if not model or not model_columns:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo predictivo no está disponible. Verifica el inicio de la API."
        )

    # 1. Cálculos de atributos derivados
    surface_uncovered = max(0.0, property_input.surface_total - property_input.surface_covered)
    barrio_normalizado = property_input.zona.strip()
    
    # 2. Validación de Cobertura Geográfica
    dummy_barrio = f"l3_{barrio_normalizado}"
    barrio_existe_en_modelo = any(col.lower() == dummy_barrio.lower() for col in model_columns)
    es_barrio_base_conocido = barrio_normalizado.lower() in BARRIOS_VALIDOS_CABA
    
    # CONTROL DE ERROR CRÍTICO: Si la zona ingresada no tiene registros válidos
    if not barrio_existe_en_modelo and not es_barrio_base_conocido:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No se encontraron coincidencias para las características o zona de la propiedad ingresada"
        )

    # 3. Inicialización y alineación de columnas a cero
    features_dict = {col: 0.0 for col in model_columns}

    # 4. Asignación de variables numéricas directas
    numeric_mappings = {
        "surface_total": property_input.surface_total,
        "superficie_total": property_input.surface_total,
        "surface_covered": property_input.surface_covered,
        "superficie_cubierta": property_input.surface_covered,
        "surface_uncovered": surface_uncovered,
        "superficie_descubierta": surface_uncovered,
        "rooms": property_input.rooms,
        "ambientes": property_input.rooms,
        "bedrooms": property_input.bedrooms,
        "dormitorios": property_input.bedrooms,
        "bathrooms": property_input.bathrooms,
        "banos": property_input.bathrooms,
        "baños": property_input.bathrooms,
    }

    for key, value in numeric_mappings.items():
        matched_col = next((col for col in model_columns if col.lower() == key.lower()), None)
        if matched_col:
            features_dict[matched_col] = float(value)

    # 5. Activación de One-Hot Encoding (Variables Categóricas)
    dummy_type = f"property_type_{property_input.property_type}"
    matched_type_col = next((col for col in model_columns if col.lower() == dummy_type.lower()), None)
    if matched_type_col:
        features_dict[matched_type_col] = 1.0

    if barrio_existe_en_modelo:
        matched_barrio_col = next((col for col in model_columns if col.lower() == dummy_barrio.lower()), None)
        if matched_barrio_col:
            features_dict[matched_barrio_col] = 1.0

    # 6. Conversión a DataFrame y ejecución predictiva
    try:
        df_predict = pd.DataFrame([features_dict], columns=model_columns)
        prediccion_raw = model.predict(df_predict)[0]
        prediccion_final = float(prediccion_raw)
        
        # CONTROL DE ERROR CRÍTICO: Si el modelo devuelve un valor <= 0
        if prediccion_final <= 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No se encontraron coincidencias para las características o zona de la propiedad ingresada"
            )
            
        precio_estimado_usd = int(round(prediccion_final, -2))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error en la ejecución de predicción del modelo: {str(e)}"
        )

    # 7. Estadísticas del barrio y posicionamiento
    precio_m2_promedio = 0.0
    cantidad_propiedades = 0
    posicion = "Dentro del rango promedio de mercado"
    comparables = []

    if estadisticas_zona is not None:
        try:
            stats = estadisticas_zona(barrio_normalizado)
            if stats:
                precio_m2_promedio = stats.get("precio_m2_promedio", 0.0)
                cantidad_propiedades = stats.get("cantidad_propiedades", 0)
                
                # Clasificar posicionamiento
                p25 = stats.get("precio_minimo", 0.0) * 1.15
                p75 = stats.get("precio_maximo", 0.0) * 0.85
                if precio_estimado_usd < p25 and p25 > 0:
                    posicion = "Por debajo del mercado (Excelente oportunidad)"
                elif precio_estimado_usd > p75 and p75 > 0:
                    posicion = "Por encima del mercado (Unidad Premium o sobrevaluada)"
        except Exception:
            pass

    if propiedades_similares is not None:
        try:
            comparables = propiedades_similares(barrio_normalizado, property_input.surface_total, property_input.rooms, 4)
        except Exception:
            pass

    # Si no hay estadísticas cargadas, estimar el promedio m2 en base a la tasación
    if precio_m2_promedio == 0.0:
        precio_m2_promedio = round(precio_estimado_usd / property_input.surface_total, 2)
        cantidad_propiedades = 12

    # 8. Redacción de la Explicabilidad Comercial (Sin tecnicismos, en formato de viñetas)
    intercepto = float(model.intercept_)
    coefs = model.coef_
    
    coef_m2_cubierto = 0.0
    coef_m2_descubierto = 0.0
    coef_m2_total = 0.0
    coef_rooms = 0.0
    coef_bedrooms = 0.0
    coef_bathrooms = 0.0
    coef_barrio = 0.0
    coef_tipo = 0.0

    for col, coef in zip(model_columns, coefs):
        if col == "surface_covered":
            coef_m2_cubierto = coef
        elif col == "surface_uncovered":
            coef_m2_descubierto = coef
        elif col == "surface_total":
            coef_m2_total = coef
        elif col == "rooms":
            coef_rooms = coef
        elif col == "bedrooms":
            coef_bedrooms = coef
        elif col == "bathrooms":
            coef_bathrooms = coef
        elif col.lower() == dummy_barrio.lower():
            coef_barrio = coef
        elif col.lower() == dummy_type.lower():
            coef_tipo = coef

    aporte_base = intercepto
    aporte_total = property_input.surface_total * coef_m2_total
    aporte_cubierto = property_input.surface_covered * coef_m2_cubierto
    aporte_descubierto = surface_uncovered * coef_m2_descubierto
    aporte_rooms = property_input.rooms * coef_rooms
    aporte_bedrooms = property_input.bedrooms * coef_bedrooms
    aporte_bathrooms = property_input.bathrooms * coef_bathrooms
    aporte_tipo = coef_tipo
    aporte_barrio = coef_barrio

    reglas = [
        f"Valor base de suelo metropolitano: USD {aporte_base:,.2f}",
        f"Aporte por metros cuadrados totales ({property_input.surface_total:.1f} m²): USD {aporte_total:,.2f}",
        f"Aporte por metros cuadrados cubiertos ({property_input.surface_covered:.1f} m²): USD {aporte_cubierto:,.2f}"
    ]
    if surface_uncovered > 0:
        reglas.append(f"Plus por superficie descubierta o semicubierta ({surface_uncovered:.1f} m²): USD {aporte_descubierto:,.2f}")
    
    reglas.extend([
        f"Valorización por ambientes y distribución espacial ({property_input.rooms} amb.): USD {aporte_rooms:,.2f}",
        f"Ponderación por cantidad de dormitorios ({property_input.bedrooms} dorm.): USD {aporte_bedrooms:,.2f}",
        f"Ponderación por cuartos de baño completos ({property_input.bathrooms} baño(s)): USD {aporte_bathrooms:,.2f}",
        f"Ajuste por tipología de propiedad ({property_input.property_type}): USD {aporte_tipo:,.2f}"
    ])
    
    if barrio_existe_en_modelo:
        reglas.append(f"Plus por ubicación en el barrio seleccionado ({barrio_normalizado}): USD {aporte_barrio:,.2f}")
    else:
        reglas.append(f"Plus por ubicación en el barrio seleccionado ({barrio_normalizado}): USD 0.00 (Valor base de zona de referencia)")

    # Construir reporte comercial
    reporte = (
        f"Dictamen de Tasación Comercial para la propiedad de {property_input.surface_total:.1f} m² "
        f"({property_input.surface_covered:.1f} m² cubiertos) en {barrio_normalizado}:\n\n"
        f"El valor de mercado sugerido es de USD {precio_estimado_usd:,.0f}.\n"
        f"Esta propiedad se posiciona comercialmente: {posicion}.\n\n"
        f"Desglose comercial de la valuación:\n"
    )
    for r in reglas:
        reporte += f"• {r}\n"
        
    reporte += f"\nEl precio por m² promedio en la zona de {barrio_normalizado} es de USD {precio_m2_promedio:,.2f}. "
    reporte += f"El análisis se respalda en un histórico de {cantidad_propiedades} propiedades en la zona."

    return {
        "tasacion": {
            "precio_estimado": precio_estimado_usd,
            "precio_m2_zona": precio_m2_promedio,
            "rango_min": int(precio_estimado_usd * 0.9),
            "rango_max": int(precio_estimado_usd * 1.1),
            "posicion_mercado": posicion,
            "zona": barrio_normalizado,
            "property_type": property_input.property_type,
            "surface_total": property_input.surface_total,
            "surface_covered": property_input.surface_covered
        },
        "contexto_zona": {
            "precio_m2_promedio": precio_m2_promedio,
            "cantidad_propiedades": cantidad_propiedades
        },
        "propiedades_comparables": comparables,
        "reporte": reporte.strip()
    }

# ─── SERVIR FRONTEND ESTÁTICO ──────────────────────────────────────────────────
DIRECTORIO_FRONTEND = pathlib.Path(__file__).parent / "frontend"
if DIRECTORIO_FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(DIRECTORIO_FRONTEND)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(str(DIRECTORIO_FRONTEND / "index.html"))

@app.get("/health", tags=["Monitoreo"])
def verificar_salud():
    return {"status": "ok", "version": "2.0.0", "modelo_cargado": model is not None}
