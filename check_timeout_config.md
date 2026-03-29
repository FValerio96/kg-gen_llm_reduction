# Configurazione Timeout per MINE Benchmark

## Stato Attuale

### ✅ Timeout di litellm
- **Default**: 6000 secondi (100 minuti)
- **Modificabile**: Sì, sia via codice che via env var
- **Raccomandato**: 10800 secondi (3 ore) per sicurezza

### ✅ Nessun timeout hardcoded in kg-gen
- Il codice sorgente di kg-gen non ha timeout fissi
- Tutti i timeout sono delegati a litellm/dspy

### ✅ Ollama
- Ollama server non ha timeout per le richieste
- Ollama attende finché il modello non completa la generazione

## Punti Critici Verificati

1. **Chiamate HTTP a Ollama**: ✅ Nessun timeout in Ollama server
2. **litellm request_timeout**: ✅ 100 minuti di default (aumentabile)
3. **dspy**: ✅ Usa litellm, eredita i suoi timeout
4. **kg-gen**: ✅ Nessun timeout hardcoded nel codice

## Soluzione
Per evitare qualsiasi timeout con articoli che richiedono 10-30 minuti:

### Opzione 1: Impostare variabile d'ambiente (RACCOMANDATO)
```bash
export LITELLM_REQUEST_TIMEOUT=10800  # 3 ore
cd experiments/MINE
python _1_evaluation.py \
  --model ollama_chat/qwen3:14b-q4_K_M \
  --api-base-url http://127.0.0.1:11434 \
  --temperature 0.0 \
  --evaluation-model local \
  --deduplication-method semhash \
  --max-workers 1
```

### Opzione 2: Usare lo script wrapper
```bash
cd /home/flalerio/flavio/Kggen_llm_reduction/kg-gen_llm_reduction
python run_mine_safe.py \
  --model ollama_chat/qwen3:14b-q4_K_M \
  --api-base-url http://127.0.0.1:11434 \
  --temperature 0.0 \
  --evaluation-model local \
  --deduplication-method semhash \
  --max-workers 1
```

## Conclusione

✅ **Non ci sono rischi di timeout** se:
- Usi il timeout default di 100 minuti (sufficiente per 10-30 min/articolo)
- Oppure imposti `LITELLM_REQUEST_TIMEOUT=10800` per maggiore sicurezza
- Usi `--max-workers 1` per evitare sovraccarichi

⚠️ **Unico rischio residuo**: Out Of Memory (OOM) se Ollama carica troppi context.
  - Mitigato da: GPU con 14.6 GiB, modello Q4_K_M (9.3 GB), context window non eccessivo
