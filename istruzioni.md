# CLAUDE.md — kg-gen fork: MINE baseline con modello locale

## Obiettivo del progetto

Riprodurre la baseline del benchmark **MINE** (Measure of Information in Nodes and Edges)
del paper KGGen [NeurIPS '25] usando un modello **locale via Ollama** invece delle API cloud.

Il paper originale usa `openai/gpt-4o`. Questa fork replica lo stesso comportamento
con `ollama_chat/qwen3:14b-q4_K_M` su hardware condiviso.

---

## Modello installato

```
Modello : qwen3:14b-q4_K_M
Dimensione pesi : ~9.3 GB (Q4_K_M)
Installato con : ollama pull qwen3:14b-q4_K_M
Endpoint Ollama : http://127.0.0.1:11434
```

---

## Hardware: GPU condivise (NVIDIA A16)

Il server ha **7 GPU A16** da 14.6 GiB ciascuna, condivise con altri utenti.
**Non fissare mai una GPU specifica** — selezionarla dinamicamente in base alla VRAM libera.

### Script di selezione GPU (da usare prima di ogni run)

```python
import subprocess, json, os

def pick_free_gpu(min_free_gib=11.0):
    """Seleziona la GPU con più VRAM libera, sopra la soglia minima."""
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.total,name",
            "--format=csv,noheader,nounits"
        ]).decode()
        best_idx, best_free = None, 0
        for line in out.strip().split("\n"):
            idx, free, total, name = [x.strip() for x in line.split(",")]
            free_gib = int(free) / 1024
            if free_gib > best_free and free_gib >= min_free_gib:
                best_idx, best_free = idx, free_gib
        if best_idx is None:
            raise RuntimeError(f"Nessuna GPU con >= {min_free_gib} GiB liberi")
        print(f"GPU selezionata: {best_idx} ({best_free:.1f} GiB liberi)")
        return best_idx
    except FileNotFoundError:
        print("nvidia-smi non trovato, uso CPU fallback")
        return None

gpu = pick_free_gpu()
if gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
```

### Budget VRAM per Qwen3 14B Q4_K_M

| Componente            | VRAM         |
|-----------------------|--------------|
| Pesi modello          | ~9.3 GB      |
| KV cache @ 4K ctx     | ~0.9 GB      |
| KV cache @ 8K ctx     | ~1.8 GB      |
| KV cache @ 16K ctx    | ~3.5 GB      |
| Overhead CUDA/runtime | ~0.7 GB      |
| **Totale @ 8K ctx**   | **~11.8 GB** |
| Headroom su 14.6 GiB  | ~2.8 GB      |

> ⚠️ Non superare 16K context su questa GPU — si va oltre i 14.6 GiB.
> La soglia sicura per `pick_free_gpu` è 11 GiB liberi.

---

## Configurazione kg-gen per il benchmark MINE

```python
from kg_gen import KGGen

# Seleziona GPU libera prima di istanziare il modello
gpu = pick_free_gpu()
if gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu

kg = KGGen(
    model="ollama_chat/qwen3:14b-q4_K_M",
    temperature=0.0,          # Determinismo: necessario per confronto con baseline
    base_url="http://127.0.0.1:11434"
)
```

### Parametri per replicare la baseline MINE

```python
# Articoli MINE: ~1000 token ciascuno (~4000-5000 caratteri)
graph = kg.generate(
    input_data=article_text,
    context="Wikipedia-style article",
    chunk_size=5000,      # Allineato alla lunghezza degli articoli MINE
    cluster=True          # Il paper usa clustering — necessario per la metrica MINE
)
```

---

## Struttura cartelle del fork

```
kg-gen_llm_reduction/
├── CLAUDE.md                    ← questo file
├── experiments/
│   └── MINE/                    ← benchmark ufficiale (non modificare)
├── src/
│   └── kg_gen/                  ← sorgente del pacchetto
├── tests/
├── results/                     ← output dei run locali (creare se manca)
│   ├── graphs/                  ← grafi JSON prodotti
│   └── scores/                  ← punteggi MINE calcolati
├── .env                         ← variabili d'ambiente (non committare)
└── .venv/                       ← virtual environment attivo
```

---

## Differenze rispetto alla baseline ufficiale del paper

| Aspetto             | Baseline paper       | Questa fork             |
|---------------------|----------------------|-------------------------|
| Modello             | `openai/gpt-4o`      | `ollama_chat/qwen3:14b-q4_K_M` |
| Provider            | OpenAI API           | Ollama locale           |
| Context window      | 128K                 | 8K sicuro (16K max)     |
| Temperature         | 0.0                  | 0.0 (identica)          |
| Thinking mode       | n/a                  | disabilitato (`/no_think`) per velocità |
| chunk_size          | n/a (testo breve)    | 5000 (precauzionale)    |

> Per disabilitare il thinking mode di Qwen3 e velocizzare il processing batch,
> aggiungere `/no_think` come primo token del prompt di sistema, oppure impostare
> `temperature=0.0` che lo inibisce implicitamente nella modalità chat.

---

## Avvio del server Ollama

```bash
# Il server si avvia automaticamente con ollama pull/run,
# ma se serve avviarlo manualmente:
ollama serve &

# Verifica che il modello sia caricato:
ollama list
# Deve mostrare: qwen3:14b-q4_K_M

# Test rapido:
curl http://127.0.0.1:11434/api/generate \
  -d '{"model":"qwen3:14b-q4_K_M","prompt":"test","stream":false}'
```

---

## Note sul driver CUDA

Il log di Ollama mostra `old CUDA driver detected (version 12.8)`.
Questo non blocca il funzionamento ma può ridurre le prestazioni.
Se noti inferenza lenta, segnalarlo all'amministratore del server.

Il modello usa `compute=8.6` (Ampere) — compatibile con l'A16.

---

## Comandi frequenti

```bash
# Attiva l'ambiente virtuale
source .venv/bin/activate

# Esegui i test base di kg-gen
python tests/test_basic.py

# Avvia un run del benchmark MINE (path da verificare nel fork)
python experiments/MINE/run_mine.py --model ollama_chat/qwen3:14b-q4_K_M

# Monitora la GPU in uso
watch -n 2 nvidia-smi
```
