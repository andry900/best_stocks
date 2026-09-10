#!/usr/bin/env bash
# Avvia l'app dalla sua directory, indipendentemente da dove viene chiamato lo script.
cd "$(dirname "$0")"
.venv/bin/python app.py "$@"
