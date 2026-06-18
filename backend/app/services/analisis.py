"""
services/analisis.py — Estadísticas de mercado y propiedades comparables.
Sincronizado con el dataset buenos_aires_properties_cleaned_ml.csv.
"""
import pandas as pd
from app.data.loader import cargar_datos


def estadisticas_zona(zona: str) -> dict:
    """
    Retorna estadísticas de mercado (Conocimiento Estadístico) para una zona.
    """
    df_datos = cargar_datos()
    df_zona = df_datos[df_datos["zona"].str.lower() == zona.lower()]

    if df_zona.empty:
        return {}

    return {
        "zona": zona,
        "cantidad_propiedades": int(len(df_zona)),
        "precio_m2_promedio": round(float(df_zona["precio_m2"].mean()), 2),
        "precio_m2_mediana": round(float(df_zona["precio_m2"].median()), 2),
        "precio_m2_minimo": round(float(df_zona["precio_m2"].min()), 2),
        "precio_m2_maximo": round(float(df_zona["precio_m2"].max()), 2),
        "precio_promedio": round(float(df_zona["precio_venta"].mean()), 2),
        "precio_minimo": round(float(df_zona["precio_venta"].min()), 2),
        "precio_maximo": round(float(df_zona["precio_venta"].max()), 2),
        "m2_promedio": round(float(df_zona["m2"].mean()), 2),
        "ambientes_promedio": round(float(df_zona["ambientes"].mean()), 2),
        "dormitorios_promedio": round(float(df_zona["dormitorios"].mean()), 2),
        "banos_promedio": round(float(df_zona["banos"].mean()), 2),
    }


def resumen_todas_zonas() -> list[dict]:
    """
    Retorna un resumen comparativo de todas las zonas disponibles.
    """
    df_datos = cargar_datos()
    resultado = []
    for zona, grupo in df_datos.groupby("zona"):
        resultado.append({
            "zona": zona,
            "precio_m2_promedio": round(float(grupo["precio_m2"].mean()), 2),
            "precio_m2_mediana": round(float(grupo["precio_m2"].median()), 2),
            "cantidad_propiedades": int(len(grupo)),
        })
    return sorted(resultado, key=lambda x: x["precio_m2_promedio"], reverse=True)


def propiedades_similares(zona: str, m2: float, ambientes: int, cantidad: int = 5) -> list[dict]:
    """
    Busca las N propiedades más similares basándose en la distancia de atributos.
    Retorna las columnas reales del nuevo dataset.
    """
    df_datos = cargar_datos()
    df_zona = df_datos[df_datos["zona"].str.lower() == zona.lower()].copy()

    if df_zona.empty:
        return []

    # Calcular distancia compuesta (Heurística de similitud)
    df_zona["distancia"] = (
        abs(df_zona["m2"] - m2) / m2 +
        abs(df_zona["ambientes"] - ambientes) / max(ambientes, 1)
    )
    propiedades_encontradas = df_zona.nsmallest(cantidad, "distancia")

    # Columnas actualizadas para el nuevo dataset
    columnas = [
        "zona", "property_type",
        "m2", "m2_cubiertos", "m2_descubiertos",
        "ambientes", "dormitorios", "banos",
        "precio_venta", "precio_m2",
    ]

    # Filtrar solo las columnas que existen para evitar errores
    columnas_existentes = [c for c in columnas if c in propiedades_encontradas.columns]

    return propiedades_encontradas[columnas_existentes].to_dict(orient="records")
