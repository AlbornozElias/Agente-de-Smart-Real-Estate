# 🏠 Agente de Smart-Real Estate

## Descripción

Proyecto de un **Sistema Experto Híbrido** para la valuación, análisis y tasación automatizada de propiedades residenciales (departamentos y PH) en la Provincia de Buenos Aires y la Ciudad Autónoma de Buenos Aires (CABA).

Este sistema combina:
- Razonamiento basado en reglas explicables (SI-ENTONCES)
- Modelos estadísticos predictivos con Machine Learning

El objetivo es generar una tasación más objetiva, auditable y explicable para el usuario final.

## Tecnologías

- Python 3
- FastAPI
- Uvicorn
- scikit-learn
- pandas
- joblib
- Docker / Docker Compose

## Estructura del proyecto

```
Agente de Smart-Real Estate/
├── backend/
│   └── app/
│       ├── agents/               # Motor de inferencia y lógica del agente
│       ├── core/                 # Configuración y constantes de la aplicación
│       ├── data/                 # Carga del dataset y procesamiento básico
│       ├── logic/                # Lógica adicional del negocio
│       ├── ml/                   # Entrenamiento del modelo predictivo
│       ├── routers/              # Endpoints REST de la API
│       ├── services/             # Servicios de valuación y análisis
│       └── main.py               # Aplicación FastAPI interna
├── frontend/                     # Interfaz web estática
│   └── index.html
├── models/                       # Modelos serializados usados en producción
├── main.py                       # Servidor FastAPI principal expuesto
├── requirements.txt              # Dependencias del proyecto
├── docker-compose.yml            # Configuración de contenedores Docker
├── Dockerfile                    # Imagen Docker del backend
├── iniciar_local.bat             # Script de arranque local en Windows
├── iniciar_con_docker.bat        # Script de arranque con Docker en Windows
├── DOCUMENTACION_TECNICA.md      # Documentación técnica del proyecto
└── README.md                     # Este documento
```

## Requisitos

- Python 3.11+ instalado
- `pip` instalado
- En Windows: PowerShell o CMD
- Para Docker: Docker Desktop activo

## Instalación y ejecución local

1. Crear y activar el entorno virtual:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
2. Instalar dependencias:
   ```powershell
   pip install -r requirements.txt
   ```
3. Ejecutar la aplicación:
   ```powershell
   python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
   ```
4. Abrir en el navegador:
   - Frontend: `http://127.0.0.1:8000`
   - Swagger: `http://127.0.0.1:8000/docs`
   - ReDoc: `http://127.0.0.1:8000/redoc`

> Alternativa: ejecutar `iniciar_local.bat` desde la raíz del proyecto.

## Ejecución con Docker

1. Asegúrate de que Docker Desktop esté en ejecución.
2. Ejecuta desde la raíz del proyecto:
   ```powershell
   docker-compose up --build
   ```
3. Accede a la aplicación en:
   - `http://127.0.0.1:8000`

> Alternativa: ejecutar `iniciar_con_docker.bat`.

## Notas importantes

- Se recomienda mantener `models/` en el repositorio solo si se desea ejecutar la app sin entrenar de nuevo. De lo contrario, puede regenerarse con `backend/app/ml/train_model.py`.

## Endpoints útiles

- API principal: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Health check: `http://127.0.0.1:8000/health`

## Equipo y Linkedin

- Elias Albornoz. https://www.linkedin.com/in/elias-albornoz/
- Matias Espindola. https://www.linkedin.com/in/espindolamd88/
- Antonela Scotto. https://www.linkedin.com/in/scottoantonela/

## Créditos

Proyecto desarrollado como entrega para el Centro Politécnico Superior "Malvinas Argentinas". 

## Profesor

- Ing. Horacio Bogarin.