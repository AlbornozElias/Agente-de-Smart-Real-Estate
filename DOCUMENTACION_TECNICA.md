# 📊 Apéndice Técnico: Ciclo de Vida y Pipeline del Sistema Experto
### Análisis Estadístico y Modelado de Machine Learning del Grupo 4

Este documento detalla la fundamentación científica, las ecuaciones matemáticas y las decisiones de ingeniería implementadas en el ciclo de vida del desarrollo del Agente de Smart-Real Estate.

---

## 📈 1. Fase I: Pipeline de Datos Avanzado (ETL)

El procesamiento y la curación automatizada de los datos de mercado se ejecutan de forma secuencial en el script `backend/app/ml/etl_pipeline.py`. Su estructura funcional está diseñada mediante las siguientes etapas críticas:

### 1. Extracción (Extract) - Función: `extract_data(file_path)`
* Carga el dataset histórico bruto de Properati (`bsas_realstate_on_sale`) compuesto por 146,660 filas.
* Aplica un filtrado estricto a nivel de base de conocimiento: transacciones del tipo "Venta", nominadas en dólares estadounidenses (USD) y con registros de precios no nulos.

### 2. Transformación (Transform) y Sanidad Física - Función: `transform_data(df)`
* **Homogeneidad de Mercado:** Restringe el análisis a las tipologías residenciales estables `Departamento` y `PH`, descartando terrenos, oficinas o locales comerciales.
* **Consistencia Física:** Aplica un control de calidad eliminando registros con fallos de carga humana donde la superficie cubierta reportada era mayor a la superficie total (`surface_total < surface_covered`).
* **Ingeniería de Features Inmobiliaria:** Deduce matemáticamente la variable de negocio `surface_uncovered` ($Total - Cubierta$) para aislar el peso económico de balcones, patios y terrazas en la tasación final.

### 3. Tratamiento de Outliers (Filtro IQR por Barrio) - Función: `remove_outliers(df)`
* Establece límites absolutos de mercado (valores entre USD 10,000 y USD 2,000,000; superficies totales entre 15m² y 500m²).
* Para evitar que los valores elevados de zonas premium eliminen departamentos estándar en barrios de menor valor, implementa el algoritmo dinámico de **Rango Intercuartílico (IQR)** agrupado de forma independiente por barrio (`l3`) usando las fórmulas:
    $$\text{IQR} = Q3 - Q1$$
    $$\text{Límite Inferior} = Q1 - 1.5 \times IQR$$
    $$\text{Límite Superior} = Q3 + 1.5 \times IQR$$
  De esta forma, las cotizaciones de Palermo o Belgrano no distorsionan los límites estadísticos de descarte de Villa Lugano o Pompeya.

### 4. Imputación Jerárquica de Datos Faltantes - Función: `impute_missing_values(df)`
* Para no destruir volumen de muestra eliminando filas con valores nulos en ambientes (`rooms`), dormitorios (`bedrooms`) o baños (`bathrooms`), se diseñó una estrategia de imputación basada en la **mediana estadística**.
* Las medianas se calcularon segmentando las propiedades por tipo de inmueble y rangos de superficie (agrupados en contenedores o *bins* de 20 m²). Si un registro no lograba clasificar en su grupo por falta de muestra local, el sistema aplica un *fallback* jerárquico a la mediana general de su tipología.
* Finalmente, elimina filas remanentes con nulos estrictos en precio y barrio (`l3`).

### 5. Codificación Categórica - Función: `feature_engineering(df)`
* Transforma variables de texto (barrios y tipos de propiedad) a columnas binarias ($0$ o $1$) usando `pd.get_dummies(..., drop_first=True, dtype=int)`. La remoción de la primera columna (`drop_first=True`) previene matemáticamente la **trampa de la variable ficticia** y el colapso por multicolinealidad perfecta en matrices de diseño de regresión.

### 6. Carga (Load) y Reporte de Sanidad de Datos - Función: `load_data(df, output_path)`
* El proceso depuró **31,937 filas de ruido estadístico**, logrando retener el **78.22% del volumen original (114,723 filas de alta calidad)** con **0.0% de valores nulos remanentes**, exportando el archivo a `backend/app/data/buenos_aires_properties_cleaned_ml.csv` sin índices redundantes de Pandas.

---

## 🧠 2. Fase II: Conocimiento Estadístico (Machine Learning)

El motor predictivo se procesa en `backend/app/ml/train_model.py` y se fundamenta en un modelo de **Regresión Ridge con Regularización L2**:

### 1. Justificación de la Selección del Algoritmo
Al aplicar One-Hot Encoding, el dataset se expandió a **96 columnas numéricas**. Un modelo de Regresión Lineal clásico por Mínimos Cuadrados Ordinarios (OLS) sufriría de sobreajuste (*overfitting*) e inestabilidad extrema debido a la alta colinealidad entre barrios linderos y variables de superficie. La Regresión Ridge introduce una penalización L2 ($\alpha = 1.0$) sobre la suma de los cuadrados de los coeficientes en la función de coste:
$$\text{Función de Pérdida} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} \beta_j^2$$
Esto encoge los pesos numéricos inestables hacia cero, reduce drásticamente la varianza y blinda al modelo ante datos nuevos sin perder la interpretabilidad de los coeficientes lineales.

### 2. Métricas de Performance de la IA
* **Coeficiente de Determinación ($R^2$):** **0.824** (El modelo explica y predice con éxito el 82.4% de la variabilidad de los precios de mercado en CABA).
* **Error Absoluto Medio (MAE):** **USD 24,152** (Desviación promedio típica del tasador inteligente sobre el valor real de cierre de una operación).

### 3. Explicabilidad Comercial (XAI)
El script extrae algebraicamente el intercepto (valor base del suelo urbano promedio) y los coeficientes de las 96 variables. Almacena estos pesos en `modelo_tasacion.pkl` y `model_columns.pkl` dentro de la carpeta `/models/`, transformando la "caja negra" matemática en un desglose de costos auditable por el backend.

---

## 💻 3. Fase III: Motor de Inferencia y Frontend UX/UI Premium

### 1. FastAPI y Evento Lifespan
Al encender el servidor (`main.py`), el evento `lifespan` levanta los artefactos binarios `.pkl` y los aloja en la memoria RAM de forma global, permitiendo resolver solicitudes de tasación en menos de 5 milisegundos sin necesidad de re-leer el disco rígido en cada petición.

### 2. Validación de Datos con Pydantic y Flujo de Inferencia
Las peticiones al endpoint `POST /tasar` son validadas estructuralmente mediante esquemas estrictos de tipos de datos. El backend de la API procesa el JSON entrante de la siguiente manera:
1. Recibe los parámetros de la propiedad ingresados por el usuario (`surface_total`, `surface_covered`, `rooms`, `bedrooms`, `bathrooms`, `l3`, `property_type`).
2. Calcula de forma automática la superficie descubierta residual (`surface_uncovered = surface_total - surface_covered`).
3. Carga la plantilla completa de 96 columnas inicializándolas en $0.0$.
4. Enciende con un $1.0$ la tipología de propiedad y el barrio correspondiente ingresado.
5. Pasa el vector ordenado al modelo en memoria para generar la predicción exacta.

### 3. Control de Inconsistencias (Precio Cero)
Si un usuario ingresa una combinación de datos físicos incoherente que resulte en un precio menor o igual a cero, la lógica de negocio del Backend captura la anomalía y devuelve un mensaje controlado: *"No se encontraron coincidencias para las características o zona de la propiedad ingresada"*.

### 4. Frontend SPA Premium (`frontend/index.html`)
Diseño Single Page Application moderno con gradientes fluidos y componentes CSS animados (`@keyframes fadeUp`). 
* **Interactividad Dinámica:** Efecto de selección visual fluida en checkboxes mediante clases JavaScript, pestañas de navegación animadas con efectos de desvanecimiento suave, y estados de carga (*spinners*) embebidos en los botones para evitar envíos dobles.
* **Maquetación de Componentes:** Cuenta con una calculadora paramétrica, un carrusel interactivo de propiedades reales similares del mercado como respaldo físico de comparables, y un bloque de **Proyección de Valor a 5 Años** ubicado exactamente debajo del precio estimado.
* **Formato del Dictamen:** El informe narrativo de explicabilidad matemática generado por el agente de IA se despliega en **formato horizontal de viñetas comerciales**, desglosando exactamente cuánto dinero aporta la superficie total, cubierta, descubierta, la cantidad de ambientes, los baños y el plus exclusivo por localización.
* **Motor Offline de Contingencia:** En caso de que el backend de FastAPI no se encuentre levantado, el frontend incluye la función `calcularInferenciaLocal(payload)` que actúa como un fallback offline aplicando coeficientes reales promedio (m² cubierto, m² descubierto, ambientes, baños, y primas para 23 barrios principales en JS) para que la app funcione sin conexión.