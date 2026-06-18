"""
routers/valuacion.py — Endpoints de la API REST para tasación inmobiliaria.
Sincronizado con el dataset buenos_aires_properties_cleaned_ml.csv (96 features).
"""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, model_validator
from typing import Literal

from app.agents.real_estate_agent import AgenteInmobiliario
from app.services.analisis import estadisticas_zona, resumen_todas_zonas
from app.data.loader import obtener_zonas_disponibles

enrutador = APIRouter(prefix="/api/v1", tags=["Valuación Inmobiliaria"])

# Instancia singleton del agente
agente = AgenteInmobiliario()


# ─── Schemas Pydantic ─────────────────────────────────────────────────────────

class EntradaPropiedad(BaseModel):
    """
    Esquema de entrada para tasación de una propiedad.
    Alineado 1:1 con las variables del modelo Ridge entrenado.
    """
    property_type: Literal["Departamento", "PH"] = Field(
        ...,
        examples=["Departamento"],
        description="Tipo de propiedad: Departamento o PH"
    )
    zona: str = Field(
        ...,
        examples=["Palermo"],
        description="Barrio / zona de la propiedad (debe existir en el dataset)"
    )
    surface_total: float = Field(
        ...,
        gt=0,
        examples=[75.0],
        description="Superficie total en m² (cubierta + descubierta)"
    )
    surface_covered: float = Field(
        ...,
        gt=0,
        examples=[65.0],
        description="Superficie cubierta en m²"
    )
    rooms: int = Field(
        ...,
        ge=1,
        examples=[3],
        description="Cantidad de ambientes"
    )
    bedrooms: int = Field(
        ...,
        ge=0,
        examples=[2],
        description="Cantidad de dormitorios"
    )
    bathrooms: int = Field(
        ...,
        ge=1,
        examples=[1],
        description="Cantidad de baños"
    )
    n_similares: int = Field(
        3,
        ge=1,
        le=10,
        description="Cantidad de propiedades comparables a retornar"
    )

    @model_validator(mode="after")
    def validar_superficies(self):
        """Verifica que la superficie cubierta no supere la total."""
        if self.surface_covered > self.surface_total:
            raise ValueError(
                f"La superficie cubierta ({self.surface_covered} m²) no puede ser "
                f"mayor que la superficie total ({self.surface_total} m²)."
            )
        return self


# ─── Endpoints ────────────────────────────────────────────────────────────────

@enrutador.get(
    "/zonas",
    summary="Listado de zonas disponibles",
    description="Retorna todas las zonas con estadísticas de precio por m².",
)
def listar_zonas():
    """Resumen de precio_m2 para todas las zonas del dataset."""
    zonas_resumen = resumen_todas_zonas()
    return {
        "zonas": zonas_resumen,
        "total": len(zonas_resumen),
    }


@enrutador.get(
    "/zonas/{zona}",
    summary="Estadísticas de zona",
    description="Retorna estadísticas detalladas de mercado para una zona específica.",
)
def detalle_zona(zona: str):
    """Precio m² promedio, mínimo, máximo y más datos de la zona."""
    estadisticas = estadisticas_zona(zona)
    if not estadisticas:
        raise HTTPException(
            status_code=404,
            detail=f"Zona '{zona}' no encontrada en el catálogo de tasación.",
        )
    return estadisticas


@enrutador.post(
    "/tasar",
    summary="Tasar una propiedad",
    description=(
        "El agente recibe los datos de una propiedad y retorna el precio estimado "
        "usando el modelo Ridge de ML con explicabilidad XAI completa."
    ),
)
def tasar_propiedad(propiedad: EntradaPropiedad):
    """
    Tasación completa: precio estimado, rango de confianza,
    contexto de mercado, explicabilidad XAI y propiedades comparables.
    """
    resultado = agente.tasar(
        property_type=propiedad.property_type,
        zona=propiedad.zona,
        surface_total=propiedad.surface_total,
        surface_covered=propiedad.surface_covered,
        rooms=propiedad.rooms,
        bedrooms=propiedad.bedrooms,
        bathrooms=propiedad.bathrooms,
        n_similares=propiedad.n_similares,
    )

    if "error" in resultado:
        raise HTTPException(status_code=404, detail=resultado["error"])

    return resultado


@enrutador.get(
    "/zonas-lista",
    summary="Lista plana de barrios disponibles",
    description="Retorna un array con los nombres de todos los barrios para el desplegable del frontend.",
)
def lista_zonas_plana():
    """Devuelve solo los nombres de los barrios ordenados alfabéticamente."""
    return {"zonas": obtener_zonas_disponibles()}


@enrutador.get(
    "/precio-m2",
    summary="Precio por m² de una zona",
    description="Consulta rápida del precio promedio por m² de un barrio.",
)
def precio_m2_zona(
    zona: str = Query(..., examples=["Palermo"], description="Nombre del barrio"),
):
    """Devuelve solo el precio promedio por m² de la zona solicitada."""
    estadisticas = estadisticas_zona(zona)
    if not estadisticas:
        raise HTTPException(
            status_code=404,
            detail=f"Zona '{zona}' no encontrada.",
        )
    return {
        "zona": estadisticas["zona"],
        "precio_m2_promedio": estadisticas["precio_m2_promedio"],
        "precio_m2_mediana": estadisticas["precio_m2_mediana"],
        "precio_m2_minimo": estadisticas["precio_m2_minimo"],
        "precio_m2_maximo": estadisticas["precio_m2_maximo"],
        "cantidad_propiedades": estadisticas["cantidad_propiedades"],
    }
