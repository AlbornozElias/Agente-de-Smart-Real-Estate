@echo off
TITLE Sistema Experto Local - Agente de Smart-Real Estate
COLOR 0A

echo =======================================================================
echo          INICIANDO ENTORNO DEL AGENTE DE SMART-REAL ESTATE
echo =======================================================================
echo.

:: 1. Configurar rutas relativas y PYTHONPATH dinámico apuntando a la raíz y backend
set BASE_DIR=%~dp0
cd /d %BASE_DIR%
set PYTHONPATH=%BASE_DIR%;%BASE_DIR%backend;%BASE_DIR%backend\app
echo [OK] Ruta base configurada en: %BASE_DIR%

:: 2. Verificar o crear el entorno virtual de Python
if not exist "%BASE_DIR%venv\Scripts\activate.bat" (
    echo [ALERTA] No se detecto la carpeta 'venv'. Creando entorno virtual...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Python no esta instalado en el sistema o no esta en el PATH.
        pause
        exit
    )
    echo [OK] Entorno virtual creado exitosamente.
)

:: 3. Activar el entorno virtual local de trabajo
echo [OK] Activando entorno virtual...
call "%BASE_DIR%venv\Scripts\activate.bat"

:: 4. Sincronizar librerías usando el requirements.txt UBICADO EN LA RAÍZ EXTERNA
echo [PROCESO] Sincronizando librerias desde el archivo de la raiz...
if exist "%BASE_DIR%requirements.txt" (
    python -m pip install -r "%BASE_DIR%requirements.txt" --quiet
    echo [OK] Dependencias alineadas y verificadas con exito.
) else (
    echo [ALERTA] No se encontro 'requirements.txt' en la raiz externa. 
    echo          Se procedera con la instalacion de paquetes basicos...
    python -m pip install fastapi uvicorn pandas numpy scikit-learn joblib --quiet
)

echo.
echo =======================================================================
echo          VERIFICANDO INTELIGENCIA ARTIFICIAL (SISTEMA EXPERTO)
echo =======================================================================
echo.

:: 5. VERIFICACIÓN AUTOMÁTICA: Buscar el cerebro en la carpeta models de la raíz
if not exist "%BASE_DIR%models\modelo_tasacion.pkl" (
    echo [ALERTA] No se detecto el modelo entrenado o es inconsistente.
    echo [PROCESO] Iniciando entrenamiento automatico con el Python unificado...
    echo.
    
    :: Nos movemos temporalmente a la carpeta del script de ML
    cd /d "%BASE_DIR%backend\app\ml"
    
    :: Ejecutamos usando el ejecutable de Python del VENV activo para evitar fallos de Pickle
    python train_model.py
    
    if errorlevel 1 (
        echo.
        echo [ERROR] El entrenamiento fallo. Verifica que el archivo CSV este
        echo         correctamente ubicado en 'backend/app/data/'.
        pause
        exit
    )
    
    :: Volvemos a la raíz del proyecto para continuar con el flujo
    cd /d %BASE_DIR%
    echo.
    echo [OK] ¡Entrenamiento completado exitosamente con Python unificado!
) else (
    echo [OK] Cerebro de IA detectado correctamente en la carpeta /models.
)

echo.
echo =======================================================================
echo          LEVANTANDO SERVIDOR BACKEND (FASTAPI VIA UVICORN)
echo =======================================================================
echo.
echo URL de la API local:  http://127.0.0.1:8000
echo Panel de Pruebas (Swagger Docs): http://127.0.0.1:8000/docs
echo.
echo [PROCESO] Abriendo el Agente de Smart-Real Estate en tu navegador...
timeout /t 2 >nul
start http://127.0.0.1:8000
echo -----------------------------------------------------------------------
echo.

:: 6. Ejecutar Uvicorn llamando directamente a main:app en la raíz externa
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000

pause