#!/usr/bin/env bash
# OpenShorts em Português — gera o executável no Mac/Linux.
# Uso:  bash build.sh
set -e
cd "$(dirname "$0")"

echo "Instalando o empacotador (PyInstaller)..."
python3 -m pip install --upgrade pyinstaller

echo "Gerando o executável..."
python3 -m PyInstaller --onefile --windowed --name OpenShortsPT \
  --add-data "../demo-openshorts.mp4:." openshorts_desktop.py

echo ""
echo "PRONTO! O programa está em: dist/OpenShortsPT"
echo "Copie esse arquivo para onde quiser e abra com duplo clique."
