#!/bin/zsh

echo "Virtual Environment wird erstellt..."
uv venv

echo "Environment wird aktiviert..."
source .venv/bin/activate

echo "requirements.in wird kompiliert..."
uv pip compile requirements.in -o requirements.txt

echo "Abhängigkeiten werden installiert..."
uv pip install -r requirements.txt
