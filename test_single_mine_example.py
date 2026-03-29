#!/usr/bin/env python3
"""Test su UN SOLO esempio del benchmark MINE per stimare i tempi"""

import os
import sys
import time
from datasets import load_dataset
from kg_gen import KGGen
from kg_gen.steps._3_deduplicate import DeduplicateMethod

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "experiments/MINE"))

print("=" * 70)
print("TEST SINGOLO ESEMPIO MINE - Stima tempi")
print("=" * 70)

# Carica solo il primo esempio
print("\n📦 Caricamento dataset...")
dataset = load_dataset("josancamon/kg-gen-MINE-evaluation-dataset")["train"]
data_list = dataset.to_list()

essay_content = data_list[0]["essay_content"]
queries = data_list[0]["generated_queries"]

print(f"✅ Esempio caricato:")
print(f"   - Lunghezza testo: {len(essay_content)} caratteri")
print(f"   - Numero query: {len(queries)}")

# Inizializza KGGen
print("\n🔧 Inizializzazione KGGen con Ollama...")
start_init = time.time()

kggen = KGGen(
    retrieval_model="all-MiniLM-L6-v2",
    temperature=0.0,
    model="ollama_chat/qwen3:14b-q4_K_M",
    api_base="http://127.0.0.1:11434",
    max_tokens=64000,
)

init_time = time.time() - start_init
print(f"✅ KGGen inizializzato in {init_time:.1f} secondi")

# Genera il grafo
print(f"\n🧠 Generazione del grafo (questo può richiedere tempo)...")
start_gen = time.time()

try:
    graph = kggen.generate(
        essay_content, 
        deduplication_method=DeduplicateMethod.SEMHASH,
        no_dspy=False
    )
    gen_time = time.time() - start_gen
    
    print(f"✅ Grafo generato in {gen_time:.1f} secondi ({gen_time/60:.1f} minuti)")
    print(f"   - Nodi: {len(graph.nodes)}")
    print(f"   - Edges: {len(graph.edges)}")
    
    # Converti in networkx e genera embeddings
    print(f"\n🔗 Conversione e generazione embeddings...")
    start_embed = time.time()
    
    nxGraph = kggen.to_nx(graph)
    node_embeddings, _ = kggen.generate_embeddings(nxGraph)
    
    embed_time = time.time() - start_embed
    print(f"✅ Embeddings generati in {embed_time:.1f} secondi")
    
    # Valutazione query
    print(f"\n🔍 Valutazione {len(queries)} query...")
    start_eval = time.time()
    
    for i, query in enumerate(queries[:3], 1):  # Solo prime 3 per test veloce
        *_, context_text = kggen.retrieve(query, node_embeddings, nxGraph)
        print(f"   Query {i}: OK (context length: {len(context_text)} chars)")
    
    eval_time = time.time() - start_eval
    print(f"✅ Valutazione completata in {eval_time:.1f} secondi")
    
    # Stima totale
    total_time = time.time() - start_init
    print(f"\n" + "=" * 70)
    print(f"TEMPO TOTALE per 1 esempio: {total_time:.1f} secondi ({total_time/60:.1f} minuti)")
    print(f"STIMA per 101 esempi: {total_time * 101 / 3600:.1f} ore")
    print(f"=" * 70)
    
except Exception as e:
    print(f"\n❌ ERRORE: {e}")
    import traceback
    traceback.print_exc()
