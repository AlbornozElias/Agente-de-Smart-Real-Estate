"""
services/valuacion.py — Motor de inferencia de ML y explicabilidad XAI.
Sincronizado con el dataset buenos_aires_properties_cleaned_ml.csv (96 features).
"""
import os
import joblib
import pandas as pd
from typing import Dict, Any, List

from app.data.loader import cargar_datos
from app.core.config import RUTA_MODELO, RUTA_COLUMNAS

# Variables globales para cachear el modelo en memoria
_model = None
_model_columns: List[str] = []


def _cargar_modelo_y_columnas():
    """
    Carga en memoria global los artefactos serializados de ML si no están cargados.
    """
    global _model, _model_columns
    if _model is None or not _model_columns:
        if not os.path.exists(RUTA_MODELO) or not os.path.exists(RUTA_COLUMNAS):
            raise FileNotFoundError(
                f"No se encontraron los artefactos de Machine Learning en:\n"
                f"  - Modelo: {RUTA_MODELO}\n"
                f"  - Columnas: {RUTA_COLUMNAS}\n"
                f"Por favor, asegúrese de ejecutar primero 'train_model.py'."
            )

        _model = joblib.load(RUTA_MODELO)
        _model_columns = joblib.load(RUTA_COLUMNAS)

    return _model, _model_columns


def valuar_propiedad(
    property_type: str,
    zona: str,
    surface_total: float,
    surface_covered: float,
    rooms: int,
    bedrooms: int,
    bathrooms: int,
) -> dict:
    """
    Realiza la tasación de la propiedad utilizando el modelo Ridge regularizado de ML.
    Reconstruye el vector de 96 features a partir de los parámetros directos del usuario,
    ejecuta la predicción del modelo y genera explicabilidad XAI completa.

    Parámetros alineados 1:1 con el schema Pydantic EntradaPropiedad.
    """
    # 1. Cargar el modelo predictivo de ML
    model, model_columns = _cargar_modelo_y_columnas()

    # 2. Calcular superficie descubierta por diferencia
    surface_uncovered = max(0.0, surface_total - surface_covered)

    # 3. Inicialización del vector de 96 features (todo en 0)
    features_dict = {col: 0.0 for col in model_columns}

    # 4. Seteo de variables numéricas físicas
    feature_mappings = {
        "surface_total": surface_total,
        "surface_covered": surface_covered,
        "surface_uncovered": surface_uncovered,
        "rooms": rooms,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
    }

    for key, val in feature_mappings.items():
        matched_col = next((col for col in model_columns if col.lower() == key.lower()), None)
        if matched_col:
            features_dict[matched_col] = float(val)

    # 5. Codificación One-Hot para tipo de propiedad
    dummy_type = f"property_type_{property_type}"
    matched_type_col = next((col for col in model_columns if col.lower() == dummy_type.lower()), None)
    if matched_type_col:
        features_dict[matched_type_col] = 1.0

    # 6. Codificación One-Hot para barrio (localización)
    dummy_barrio = f"l3_{zona.strip()}"
    barrio_existe_en_modelo = False

    for col in model_columns:
        if col.lower() == dummy_barrio.lower():
            features_dict[col] = 1.0
            barrio_existe_en_modelo = True
            break

    # 7. Ejecutar predicción
    df_predict = pd.DataFrame([features_dict], columns=model_columns)
    precio_raw = model.predict(df_predict)[0]
    precio_estimado = float(precio_raw)
    
    # Validar error crítico de precio <= 0 o inexistente
    if precio_estimado <= 0 or pd.isna(precio_estimado):
        raise ValueError("No se encontraron coincidencias para las características o zona de la propiedad ingresada")
        
    precio_final = round(precio_estimado, 2)

    # 8. Posicionamiento en el Mercado (usando el CSV del loader)
    df_datos = cargar_datos()
    df_zona = df_datos[df_datos["zona"].str.lower() == zona.strip().lower()]

    if not df_zona.empty:
        precio_m2_promedio = float(df_zona["precio_m2"].mean())
        p25 = float(df_zona["precio_venta"].quantile(0.25))
        p75 = float(df_zona["precio_venta"].quantile(0.75))
    else:
        precio_m2_promedio = 0.0
        p25 = 0.0
        p75 = 0.0

    if p25 > 0 and p75 > 0:
        if precio_final < p25:
            posicion = "Por debajo del mercado (Excelente oportunidad)"
        elif precio_final > p75:
            posicion = "Por encima del mercado (Unidad Premium o sobrevaluada)"
        else:
            posicion = "Dentro del rango promedio de mercado"
    else:
        posicion = "Sin suficiente muestra histórica para clasificar"

    # 9. Explicabilidad basada en coeficientes reales (XAI) comercializada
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
    aporte_total = surface_total * coef_m2_total
    aporte_cubierto = surface_covered * coef_m2_cubierto
    aporte_descubierto = surface_uncovered * coef_m2_descubierto
    aporte_rooms = rooms * coef_rooms
    aporte_bedrooms = bedrooms * coef_bedrooms
    aporte_bathrooms = bathrooms * coef_bathrooms
    aporte_tipo = coef_tipo
    aporte_barrio = coef_barrio

    explicacion_pasos = [
        f"Valor base de suelo metropolitano: USD {aporte_base:,.2f}",
        f"Aporte por metros cuadrados totales ({surface_total:.1f} m²): USD {aporte_total:,.2f}",
        f"Aporte por metros cuadrados cubiertos ({surface_covered:.1f} m²): USD {aporte_cubierto:,.2f}",
    ]

    if surface_uncovered > 0:
        explicacion_pasos.append(
            f"Plus por superficie descubierta o semicubierta ({surface_uncovered:.1f} m²): USD {aporte_descubierto:,.2f}"
        )

    explicacion_pasos.extend([
        f"Valorización por ambientes y distribución espacial ({rooms} amb.): USD {aporte_rooms:,.2f}",
        f"Ponderación por cantidad de dormitorios ({bedrooms} dorm.): USD {aporte_bedrooms:,.2f}",
        f"Ponderación por cuartos de baño completos ({bathrooms} baño(s)): USD {aporte_bathrooms:,.2f}",
        f"Ajuste por tipología de propiedad ({property_type}): USD {aporte_tipo:,.2f}"
    ])

    if barrio_existe_en_modelo:
        explicacion_pasos.append(
            f"Plus por ubicación en el barrio seleccionado ({zona}): USD {aporte_barrio:,.2f}"
        )
    else:
        explicacion_pasos.append(
            f"Plus por ubicación en el barrio seleccionado ({zona}): USD 0.00 (Valor base de zona de referencia)"
        )

    # Retorno estructurado
    return {
        "zona": zona,
        "property_type": property_type,
        "surface_total": surface_total,
        "surface_covered": surface_covered,
        "surface_uncovered": round(surface_uncovered, 2),
        "rooms": rooms,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "precio_estimado": precio_final,
        "rango_min": round(precio_final * 0.9, 2),
        "rango_max": round(precio_final * 1.1, 2),
        "posicion_mercado": posicion,
        "precio_m2_zona": round(precio_m2_promedio, 2),
        "reglas_aplicadas": explicacion_pasos,
    }
