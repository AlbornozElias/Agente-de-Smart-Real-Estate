# ─── ETAPA 1: Imagen Base Oficial de Python ───────────────────────────────────
# Usamos la imagen oficial de Python 3.9-slim por ser liviana y segura. 
# Esto mantiene la imagen del contenedor pequeña y reduce los tiempos de descarga.
FROM python:3.9-slim

# Evita que Python escriba archivos .pyc en el disco del contenedor (mantiene el sistema limpio).
ENV PYTHONDONTWRITEBYTECODE=1

# Evita que Python almacene en búfer las salidas estándar (stdout) y de error (stderr).
# Esto nos permite ver los logs de FastAPI y Uvicorn en tiempo real en la consola de Docker.
ENV PYTHONUNBUFFERED=1

# ─── ETAPA 2: Directorio de Trabajo ──────────────────────────────────────────
# Definimos el directorio raíz de la aplicación dentro del contenedor.
WORKDIR /workspace

# ─── ETAPA 3: Instalación de Dependencias (Caché de Capas) ────────────────────
# Copiamos primero únicamente el requirements.txt. 
# Esto aprovecha el sistema de capas y caché de Docker: si los requisitos no cambian,
# Docker saltará la reinstalación de librerías científicas pesadas como Pandas en futuras compilaciones.
COPY requirements.txt /workspace/backend/requirements.txt

# Actualizamos pip e instalamos las dependencias directo en el contenedor sin guardar la caché local.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /workspace/backend/requirements.txt

# ─── ETAPA 4: Copiar el Código de la Aplicación ──────────────────────────────
# Copiamos la estructura completa del proyecto al contenedor.
# Es de vital importancia mantener las carpetas relativas para que la línea
# 'DIRECTORIO_FRONTEND = pathlib.Path(__file__).parent.parent.parent / "frontend"'
# en main.py resuelva el index.html sin arrojar errores.
COPY backend /workspace/backend
COPY frontend /workspace/frontend

# ─── ETAPA 5: Configuración de Rutas de Python (PYTHONPATH) ───────────────────
# DevOps Tip Pro: Dado que los imports del proyecto se estructuraron a nivel del módulo
# 'app' (ej: from app.core.config import ...), configuramos el PYTHONPATH apuntando a
# '/workspace/backend'. Esto le permite a Python resolver de forma perfecta los imports
# del proyecto sin importar desde dónde se invoque el comando de ejecución.
ENV PYTHONPATH=/workspace/backend

# ─── ETAPA 6: Exponer Puerto ──────────────────────────────────────────────────
# Informamos a Docker que el contenedor escuchará en el puerto 8000 de forma interna.
EXPOSE 8000

# ─── ETAPA 7: Comando de Arranque ─────────────────────────────────────────────
# Ejecutamos la aplicación con Uvicorn de forma nativa.
# --host 0.0.0.0: permite que el servidor reciba peticiones desde fuera del contenedor.
# --port 8000: define el puerto de escucha.
CMD ["uvicorn", "backend.app.main:aplicacion", "--host", "0.0.0.0", "--port", "8000"]
