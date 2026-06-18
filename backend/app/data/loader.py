import pandas as pd
from functools import lru_cache

from app.core.config import RUTA_DATOS


@lru_cache(maxsize=1)
def cargar_datos() -> pd.DataFrame:
    """
    Carga el CSV de propiedades curado para Machine Learning y lo devuelve como DataFrame.
    Reconstruye dinámicamente las variables categóricas ('zona', 'property_type')
    a partir de sus codificaciones One-Hot para alimentar los servicios de
    análisis, estadísticas y comparables.
    """
    df_datos = pd.read_csv(RUTA_DATOS)

    # 1. Alias de columnas del formato ML al formato de negocio
    if "price" in df_datos.columns:
        df_datos["precio_venta"] = pd.to_numeric(df_datos["price"], errors="coerce")
    if "surface_total" in df_datos.columns:
        df_datos["m2"] = pd.to_numeric(df_datos["surface_total"], errors="coerce")
    if "rooms" in df_datos.columns:
        df_datos["ambientes"] = pd.to_numeric(df_datos["rooms"], errors="coerce")

    # 2. Reconstrucción de la columna 'zona' a partir de las columnas One-Hot 'l3_'
    l3_cols = [col for col in df_datos.columns if col.startswith("l3_")]
    if l3_cols:
        # idxmax devuelve la columna que tiene el valor 1.0 para cada fila
        dummy_max_col = df_datos[l3_cols].idxmax(axis=1)
        # Limpiamos el prefijo 'l3_' para obtener el nombre del barrio original
        df_datos["zona"] = dummy_max_col.str.replace("l3_", "", regex=False)
    else:
        df_datos["zona"] = "Desconocida"

    # 3. Reconstrucción de 'property_type' a partir del One-Hot encoding
    type_cols = [col for col in df_datos.columns if col.startswith("property_type_")]
    if type_cols:
        dummy_type_col = df_datos[type_cols].idxmax(axis=1)
        df_datos["property_type"] = dummy_type_col.str.replace("property_type_", "", regex=False)
    else:
        df_datos["property_type"] = "Departamento"

    # 4. Alias adicionales para campos del nuevo dataset
    if "surface_covered" in df_datos.columns:
        df_datos["m2_cubiertos"] = pd.to_numeric(df_datos["surface_covered"], errors="coerce")
    if "surface_uncovered" in df_datos.columns:
        df_datos["m2_descubiertos"] = pd.to_numeric(df_datos["surface_uncovered"], errors="coerce")
    if "bedrooms" in df_datos.columns:
        df_datos["dormitorios"] = pd.to_numeric(df_datos["bedrooms"], errors="coerce")
    if "bathrooms" in df_datos.columns:
        df_datos["banos"] = pd.to_numeric(df_datos["bathrooms"], errors="coerce")

    # 5. Limpieza de nulos en columnas esenciales
    df_datos = df_datos.dropna(subset=["precio_venta", "m2"])

    # 6. Derivar precio por metro cuadrado de referencia
    df_datos["precio_m2"] = df_datos["precio_venta"] / df_datos["m2"]

    return df_datos


@lru_cache(maxsize=1)
def obtener_zonas_disponibles() -> list[str]:
    """Retorna la lista ordenada de barrios/zonas disponibles en el dataset."""
    df = cargar_datos()
    return sorted(df["zona"].unique().tolist())


def invalidar_cache() -> None:
    """Limpia la caché del motor para forzar una re-lectura del CSV."""
    cargar_datos.cache_clear()
    obtener_zonas_disponibles.cache_clear()
