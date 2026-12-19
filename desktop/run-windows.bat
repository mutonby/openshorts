@echo off
chcp 65001 >nul
REM Abre o programa SEM empacotar (para testar rapido, sem gerar .exe).
cd /d "%~dp0"
python openshorts_desktop.py
pause
