#!/usr/bin/env python3
"""Test rapido per verificare che kg-gen funzioni con Ollama"""

import os
from kg_gen import KGGen

print("🔍 Test configurazione Ollama + kg-gen")
print("=" * 60)

# Configurazione dal istruzioni.md
config = {
    "model": "ollama_chat/qwen3:14b-q4_K_M",
    "temperature": 0.0,
    "api_base": "http://127.0.0.1:11434",
}

print(f"Modello: {config['model']}")
print(f"API Base: {config['api_base']}")
print(f"Temperature: {config['temperature']}")
print()

try:
    print("📦 Istanziando KGGen...")
    kg = KGGen(
        model=config["model"],
        temperature=config["temperature"],
        api_base=config["api_base"],
        retrieval_model="all-MiniLM-L6-v2",
    )
    print("✅ KGGen istanziato correttamente")
    
    # Test semplice
    print("\n🧪 Test con un breve testo...")
    test_text = "Albert Einstein was a theoretical physicist who developed the theory of relativity."
    
    graph = kg.generate(
        input_data=test_text,
        context="Simple test",
        chunk_size=1000,
    )
    
    print(f"✅ Grafo generato con successo!")
    print(f"   - Nodi: {len(graph.nodes)}")
    print(f"   - Edges: {len(graph.edges)}")
    
    if len(graph.nodes) > 0:
        print(f"\n📊 Primi nodi:")
        for i, node in enumerate(list(graph.nodes)[:3]):
            print(f"   {i+1}. {node}")
    
except Exception as e:
    print(f"❌ Errore: {e}")
    import traceback
    traceback.print_exc()
