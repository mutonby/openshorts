@echo off
chcp 65001 >nul
REM ============================================================
REM  OpenShorts em Portugues - gera o executavel (OpenShortsPT.exe)
REM  Basta dar duplo clique neste arquivo no Windows.
REM  Requer: Python instalado (python.org) com "Add to PATH".
REM ============================================================
cd /d "%~dp0"

echo.
echo  ================================================
echo   OpenShorts em Portugues - gerando o programa
echo  ================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERRO] Python nao encontrado.
    echo  Instale em https://www.python.org/downloads marcando
    echo  a opcao "Add python.exe to PATH" na primeira tela.
    echo.
    pause
    exit /b 1
)

echo  Instalando o empacotador (PyInstaller)...
python -m pip install --upgrade pyinstaller
if errorlevel 1 (
    echo  [ERRO] Nao consegui instalar o PyInstaller. Verifique sua internet.
    pause
    exit /b 1
)

echo.
echo  Gerando o executavel... (pode levar 1-2 minutos)
python -m PyInstaller --onefile --windowed --name OpenShortsPT --add-data "..\demo-openshorts.mp4;." openshorts_desktop.py
if errorlevel 1 (
    echo  [ERRO] A geracao falhou. Veja as mensagens acima.
    pause
    exit /b 1
)

echo.
echo  ================================================
echo   PRONTO! O programa esta em:
echo     dist\OpenShortsPT.exe
echo.
echo   Copie esse arquivo para onde quiser e de duplo
echo   clique para abrir. Nao precisa de navegador!
echo  ================================================
echo.
start "" "%~dp0dist"
pause
