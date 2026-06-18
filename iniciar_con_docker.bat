@echo off
title Agente de Smart-Real Estate - Servidor Docker
echo =======================================================================
echo   🐳 INICIANDO EL AGENTE DE SMART-REAL ESTATE CON DOCKER COMPOSE
echo =======================================================================

:: Pararse en la raiz del proyecto
cd /d "%~dp0"

echo [+] Ejecutando Docker Compose (Construyendo y levantando en segundo plano)...
docker-compose up --build -d
if errorlevel 1 (
    echo =======================================================================
    echo   ❌ ERROR CRITICO: No se pudo levantar Docker Compose.
    echo =======================================================================
    echo   Por favor, verifique lo siguiente:
    echo   1. Docker Desktop esta abierto e iniciado ^(icono verde en barra de tareas^).
    echo   2. Cuenta con los permisos necesarios para ejecutar comandos de Docker.
    echo   3. El puerto 8000 esta libre en su sistema local.
    echo =======================================================================
    pause
    exit /b 1
)

echo [OK] Contenedor levantado exitosamente en segundo plano.
echo [+] Esperando 3 segundos para la estabilizacion de la API...
timeout /t 3 /nobreak >nul

echo [+] Abriendo aplicacion en el navegador predeterminado...
start http://127.0.0.1:8000

echo =======================================================================
echo   🎉 ¡LISTO! APLICACION OPERATIVA BAJO CONTENEDORES DOCKER
echo =======================================================================
echo   - Para monitorear logs en vivo:  docker-compose logs -f
echo   - Para detener y apagar todo:    docker-compose down
echo =======================================================================
pause
