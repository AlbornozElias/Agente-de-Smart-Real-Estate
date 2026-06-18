from pathlib import Path

# ─── Rutas del proyecto ─────────────────────────────────────────────────────
DIRECTORIO_BASE = Path(__file__).resolve().parent.parent.parent  # /backend
RUTA_DATOS = DIRECTORIO_BASE / "app" / "data" / "buenos_aires_properties_cleaned_ml.csv"
RUTA_MODELO = DIRECTORIO_BASE.parent / "models" / "modelo_tasacion.pkl"
RUTA_COLUMNAS = DIRECTORIO_BASE.parent / "models" / "model_columns.pkl"

# ─── Metadatos de la API ─────────────────────────────────────────────────────
TITULO_APLICACION = "Agente de Smart-Real Estate"
DESCRIPCION_APLICACION = (
    "Agente de valuación inmobiliaria impulsado por IA y Machine Learning (Ridge Regression). "
    "Predice precios de propiedades en CABA y GBA basándose en 96 variables del dataset curado."
)
VERSION_APLICACION = "2.0.0"

# ─── Tipos de propiedad soportados ───────────────────────────────────────────
TIPOS_PROPIEDAD = ["Departamento", "PH"]
