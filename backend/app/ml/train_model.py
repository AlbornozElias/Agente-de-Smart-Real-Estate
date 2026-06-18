#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Machine Learning Training Pipeline: Buenos Aires Real Estate Valuation
Author: Senior Data Scientist & ML Architect
Description: Este script carga el dataset curado por el proceso ETL,
             separa predictores y target, realiza la división train/test,
             entrena un modelo de Regresión Ridge (Scikit-Learn), evalúa
             sus métricas bajo el dominio inmobiliario y lo serializa
             junto a sus columnas para su despliegue en producción con FastAPI.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

def load_processed_data(file_path: str):
    """
    Carga el dataset procesado y separa la variable target 'price' de los predictores.
    """
    print(f"\n[DATA PREPARATION] Cargando dataset curado desde: {file_path}...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"El archivo {file_path} no existe. Por favor ejecute primero el script etl_pipeline.py.")
        
    df = pd.read_csv(file_path)
    print(f"[DATA PREPARATION] Dataset cargado. Estructura: {df.shape[0]:,} filas, {df.shape[1]} columnas.")
    
    # Separar variables independientes (X) y objetivo (y)
    X = df.drop(columns=['price'])
    y = df['price']
    
    return X, y

def save_model_columns(columns: list, output_dir: str):
    """
    Guarda el orden y listado de columnas en un archivo pkl.
    Requisito crítico para garantizar consistencia en el backend de FastAPI.
    """
    os.makedirs(output_dir, exist_ok=True)
    columns_path = os.path.join(output_dir, 'model_columns.pkl')
    print(f"[SERIALIZATION] Guardando columnas del modelo para producción en: {columns_path}...")
    joblib.dump(columns, columns_path)
    print("[SERIALIZATION] Columnas guardadas exitosamente.")

def train_and_evaluate(X, y):
    """
    Realiza la partición de datos, entrena el modelo de Regresión Ridge
    y evalúa el rendimiento en el conjunto de prueba (Test) imprimiendo
    las métricas clave de tasación inmobiliaria.
    """
    print("\n[SPLIT] Dividiendo dataset en entrenamiento (80%) y prueba (20%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  -> Tamaño de Entrenamiento: {X_train.shape[0]:,} propiedades")
    print(f"  -> Tamaño de Prueba: {X_test.shape[0]:,} propiedades")
    
    # 2. Inicialización y entrenamiento de la Regresión Ridge
    # Se utiliza Ridge (Regularización L2) para manejar la colinealidad potencial entre los 89 barrios (dummies).
    # Alpha=1.0 es el valor estándar de regularización para estabilizar pesos sin perder poder predictivo.
    print("\n[TRAINING] Ajustando modelo de Regresión Ridge (L2 Regularization)...")
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    print("[TRAINING] Entrenamiento del modelo finalizado.")
    
    # 3. Predicción y Evaluación
    print("\n[EVALUATION] Calculando métricas sobre el conjunto de test...")
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # 4. Reporte en Consola
    print("\n" + "="*50)
    print("      REPORTE DE RENDIMIENTO DEL MODELO (ML)")
    print("="*50)
    print(f"  R² Score (Explicabilidad):     {r2:.4f} ({r2:.2%})")
    print(f"  Error Medio Absoluto (MAE):    ${mae:,.2f} USD")
    print("="*50)
    
    # 5. Análisis de Transparencia: Coeficientes de variables físicas
    print("\n[TRANSPARENCY] Análisis de coeficientes (Pesos de tasación):")
    feature_names = X.columns
    coefs = model.coef_
    
    # Filtrar las variables físicas principales
    physical_vars = ['surface_covered', 'surface_uncovered', 'surface_total', 'rooms', 'bedrooms', 'bathrooms']
    print("  * Impacto de características físicas:")
    for var in physical_vars:
        if var in feature_names:
            idx = list(feature_names).index(var)
            print(f"    - {var:<18}: ${coefs[idx]:,.2f} USD de impacto por unidad")
            
    # Mostrar el Top 3 de barrios que más aumentan el valor de tasación (dummies más altas)
    barrio_coefs = [(name, val) for name, val in zip(feature_names, coefs) if name.startswith('l3_')]
    if barrio_coefs:
        barrio_coefs_sorted = sorted(barrio_coefs, key=lambda x: x[1], reverse=True)
        print("\n  * Top 3 de Barrios con mayor prima de tasación (frente al barrio base):")
        for i, (name, val) in enumerate(barrio_coefs_sorted[:3]):
            barrio_limpio = name.replace('l3_', '')
            print(f"    {i+1}. {barrio_limpio:<20}: +${val:,.2f} USD")
            
        print("\n  * Top 3 de Barrios con mayor descuento de tasación:")
        for i, (name, val) in enumerate(barrio_coefs_sorted[-3:]):
            barrio_limpio = name.replace('l3_', '')
            print(f"    {i+1}. {barrio_limpio:<20}: ${val:,.2f} USD")
            
    return model

def serialize_model(model, output_dir: str):
    """
    Serializa el modelo entrenado en un archivo pickle en la ruta especificada.
    """
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, 'modelo_tasacion.pkl')
    print(f"\n[SERIALIZATION] Serializando el modelo Ridge entrenado en: {model_path}...")
    joblib.dump(model, model_path)
    print("[SERIALIZATION] Modelo guardado correctamente.")

def main():
    # Rutas relativas al directorio del script
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    INPUT_FILE = os.path.join(BASE_DIR, "..", "data", "buenos_aires_properties_cleaned_ml.csv")
    MODELS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "..", "models"))
    
    # 1. Cargar datos procesados
    X, y = load_processed_data(INPUT_FILE)
    
    # 2. Guardar columnas para la consistencia del Backend
    save_model_columns(X.columns.tolist(), MODELS_DIR)
    
    # 3. Entrenar y evaluar el modelo
    model = train_and_evaluate(X, y)
    
    # 4. Serializar el modelo entrenado
    serialize_model(model, MODELS_DIR)
    
    print("\n" + "="*50)
    print("      PROCESO DE MACHINE LEARNING COMPLETADO")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
