#!/usr/bin/env python3
"""
Script wrapper per _1_evaluation.py con timeout aumentati per evitare interruzioni.

Configura:
- litellm timeout a 3 ore (10800 secondi) per singola chiamata
- Gestione errori e retry su timeout specifici
"""

import os
import sys
import litellm

# AUMENTA IL TIMEOUT a 3 ore (abbondante per 10-30 minuti per articolo)
litellm.request_timeout = 10800  # 3 ore in secondi

print("=" * 70)
print("BENCHMARK MINE - Configurazione con timeout estesi")
print("=" * 70)
print(f"✅ Timeout litellm impostato a: {litellm.request_timeout} secondi")
print(f"   = {litellm.request_timeout/60:.0f} minuti")
print(f"   = {litellm.request_timeout/3600:.1f} ore")
print("=" * 70)
print()

# Importa e esegui il main di _1_evaluation.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "experiments/MINE"))
from _1_evaluation import main

if __name__ == "__main__":
    import typer
    typer.run(main)
