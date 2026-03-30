# Piano Sperimentale: Riduzione dei Costi LLM in KGGen

## Executive Summary

**Stato attuale**: Baseline Qwen3 14B Q4_K_M raggiunge **44.79%** di accuracy su MINE-1 (vs ~70% stimato GPT-4o)

**Obiettivo**: Dimostrare che è possibile ottenere text-to-KG di qualità comparabile al paper KGGen senza dipendere da modelli cloud costosi.

**Due direzioni di ricerca**:
1. **Baseline Forte + Post-processing**: Migliorare l'output di modelli leggeri con raffinamento intelligente
2. **Riduzione Uso LLM**: Sostituire step LLM-heavy con modelli specializzati più efficienti

---

## 1. Mappa Completa degli Usi dell'LLM nella Pipeline KGGen

### 1.1 Step 1: Estrazione Entità (`_1_get_entities.py`)

| Aspetto | Dettaglio |
|---------|-----------|
| **Funzione** | Estrarre entità chiave (soggetti/oggetti) da testo |
| **LLM Call** | 1 chiamata per chunk di testo |
| **Criticità** | ⭐⭐⭐⭐⭐ ALTA - Step fondamentale, errori qui si propagano |
| **Input** | Testo sorgente |
| **Output** | Lista di stringhe (entità) |
| **Prompt** | `prompts/entities.txt` - istruzioni dettagliate per estrazione NER-style |

**Alternative allo stato dell'arte**:
- **SpaCy NER** (en_core_web_trf): Modello transformer per NER, accuratezza ~90% su benchmark standard
- **Flair NER**: Embeddings contestuali, ottimo per entità complesse
- **GLiNER**: Modello zero-shot per NER generalizzato
- **REBEL**: T5 fine-tuned per relation extraction end-to-end
- **Sentence-BERT + clustering**: Per entity linking post-extraction

**Stima effort sostituzione**: 🔴 Alto (2-3 giorni implementazione, 1 settimana tuning)

---

### 1.2 Step 2: Estrazione Relazioni (`_2_get_relations.py`)

| Aspetto | Dettaglio |
|---------|-----------|
| **Funzione** | Estrarre triple (soggetto, predicato, oggetto) dato testo e entità |
| **LLM Call** | 1-2 chiamate per chunk (normale + fallback con fix) |
| **Criticità** | ⭐⭐⭐⭐⭐ ALTA - Core della pipeline |
| **Input** | Testo sorgente + lista entità |
| **Output** | Lista di tuple (s, p, o) |
| **Prompt** | `prompts/relations.txt` - chain-of-thought per relazioni accurate |

**Logica di fallback**:
```
1. Prova estrazione strict con typing Pydantic
2. Se fallisce → fallback senza typing strict
3. Se ancora impreciso → FixedRelations LLM call per correggere
```

**Alternative allo stato dell'arte**:
- **REBEL (Hugging Face)**: T5 fine-tuned specificamente per relation extraction
- **OpenIE 6**: Stanford NLP, rule-based ma veloce
- **DeepKE**: Framework cinese per KG extraction, supporta RE
- **UniRE**: Unified model per entity + relation extraction
- **mREBEL**: Multilingual REBEL

**Stima effort sostituzione**: 🔴 Alto (richiede dataset di training o prompt engineering)

---

### 1.3 Step 3a: Deduplicazione SemHash (`utils/deduplicate.py`)

| Aspetto | Dettaglio |
|---------|-----------|
| **Funzione** | Deduplicare entità/edge simili usando semantic hashing |
| **LLM Call** | ❌ NESSUNA - completamente algoritmico |
| **Criticità** | ⭐⭐⭐ MEDIA |
| **Algoritmo** | Normalizzazione Unicode → Singolarizzazione → SemHash similarity |
| **Soglia** | 0.95 (configurabile) |

**Questa è già LLM-free** ✅

---

### 1.4 Step 3b: Deduplicazione LLM-Based (`utils/llm_deduplicate.py`)

| Aspetto | Dettaglio |
|---------|-----------|
| **Funzione** | Clustering KNN + deduplicazione intra-cluster via LLM |
| **LLM Call** | 🔴 **MOLTE** - 1 per ogni item nel cluster (potenzialmente centinaia) |
| **Criticità** | ⭐⭐⭐⭐ ALTA per qualità, ma molto costosa |
| **Algoritmo** | KMeans clustering → BM25+embedding retrieval → LLM deduplica |
| **Parallelismo** | ThreadPoolExecutor con 64 workers |

**Flusso dettagliato**:
```
1. Embedding di tutte le entità/edge con SentenceTransformer
2. KMeans clustering (128 items per cluster)
3. Per ogni cluster:
   a. Pop item
   b. Recupera 16 item più simili (BM25 + cosine)
   c. LLM identifica duplicati esatti
   d. LLM sceglie alias canonico
   e. Rimuovi duplicati dal cluster
   f. Ripeti finché cluster vuoto
4. Aggiorna relations con alias canonici
```

**Alternative allo stato dell'arte**:
- **Entity Linking con Wikidata/DBpedia**: SentenceTransformer + FAISS per lookup
- **Levenshtein + Soundex clustering**: Per varianti ortografiche
- **Dedupe (Python library)**: ML-based deduplication
- **py-stringmatching**: Algoritmi di matching tradizionali
- **RecordLinkage**: Probabilistic record linkage

**Stima effort sostituzione**: 🟡 Medio (1-2 giorni, molte librerie pronte)

---

### 1.5 Step 4: Valutazione MINE (`_1_evaluation.py`)

| Aspetto | Dettaglio |
|---------|-----------|
| **Funzione** | Valutare se il contesto recuperato contiene la risposta corretta |
| **LLM Call** | 🔴 **MOLTE** - 16 chiamate per essay (1 per query) |
| **Criticità** | ⭐⭐⭐ MEDIA - solo per benchmark, non per produzione |
| **Modulo DSPy** | `ChainOfThought(EvaluateResponse)` |

**Alternative allo stato dell'arte**:
- **Sentence-BERT similarity**: Cosine similarity tra answer e context
- **BERTScore**: Precision/Recall/F1 basato su embeddings
- **ROUGE/BLEU**: Metriche tradizionali per NLG
- **NLI Models**: Natural Language Inference per entailment
- **Exact/Fuzzy string matching**: Per casi semplici

**Stima effort sostituzione**: 🟢 Basso (1 giorno, metriche standard disponibili)

---

### 1.6 Retrieval (`kg_gen.py` - metodi retrieve_*)

| Aspetto | Dettaglio |
|---------|-----------|
| **Funzione** | Recuperare nodi rilevanti e contesto da KG |
| **LLM Call** | ❌ NESSUNA |
| **Algoritmo** | SentenceTransformer embedding → cosine similarity → graph traversal |

**Già LLM-free** ✅

---

## 2. Tabella Riassuntiva Uso LLM

| Step | Chiamate LLM | Criticità | Sostituibile? | Difficoltà |
|------|-------------|-----------|---------------|------------|
| Entity Extraction | 1/chunk | ⭐⭐⭐⭐⭐ | ✅ SpaCy/GLiNER/REBEL | 🔴 Alta |
| Relation Extraction | 1-2/chunk | ⭐⭐⭐⭐⭐ | ✅ REBEL/OpenIE | 🔴 Alta |
| SemHash Dedup | 0 | ⭐⭐⭐ | ❌ Già LLM-free | - |
| LLM Dedup | N/cluster | ⭐⭐⭐⭐ | ✅ Fuzzy matching | 🟡 Media |
| MINE Evaluation | 16/essay | ⭐⭐⭐ | ✅ BERTScore/NLI | 🟢 Bassa |
| Retrieval | 0 | ⭐⭐ | ❌ Già LLM-free | - |

**Costo stimato per 100 essays MINE con GPT-4o**:
- Entity: ~100 chiamate
- Relations: ~100-200 chiamate
- LLM Dedup (FULL): ~500-1000 chiamate (dipende da cluster size)
- Evaluation: ~1600 chiamate
- **Totale**: ~2300-2900 chiamate = ~$5-15 (dipende da token)

---

## 3. Piano Sperimentale - Direzione 1: Baseline Forte + Post-processing

**Tesi**: "Partendo da un modello leggero si può migliorare il KG con raffinamento intelligente"

### Exp 1.1: Prompt Engineering Ottimizzato
**Ipotesi**: I prompt attuali sono generici; prompt specializzati per Qwen3 possono migliorare l'accuracy.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Riscrivere `entities.txt` e `relations.txt` per modelli < 30B params |
| **Baseline** | 44.79% (Qwen3 14B Q4_K_M) |
| **Metrica** | MINE-1 accuracy |
| **Effort** | 4-8 ore |
| **Priorità** | 🟢 ALTA - Quick win potenziale |

**Specifiche prompt**:
- Aggiungere few-shot examples
- Semplificare chain-of-thought
- Usare formato output più rigido
- Testare con/senza `<analysis>` tags

---

### Exp 1.2: Quantizzazione Superiore
**Ipotesi**: Q4_K_M perde troppa precisione; Q5_K_M o Q6_K migliorerebbe accuracy.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Usare `qwen3:14b-q5_K_M` o `qwen3:14b-q6_K` |
| **Baseline** | 44.79% (Q4_K_M) |
| **Metrica** | MINE-1 accuracy |
| **Effort** | 2-4 ore (solo cambio modello) |
| **VRAM** | Q5: ~11.5 GB, Q6: ~14 GB (al limite su A16) |
| **Priorità** | 🟢 ALTA - Minimo sforzo |

---

### Exp 1.3: Modello Più Grande (Qwen3 32B)
**Ipotesi**: Modello più grande = accuracy più alta, anche se quantizzato.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Usare `qwen3:32b-q4_K_M` |
| **Baseline** | 44.79% |
| **Metrica** | MINE-1 accuracy |
| **Effort** | 4 ore setup + 48 ore run |
| **VRAM** | ~20 GB (richiede 2x A16 o offload) |
| **Priorità** | 🟡 MEDIA - Richiede più risorse |

---

### Exp 1.4: Post-processing con Entity Linking
**Ipotesi**: Collegare entità estratte a knowledge base esistente (Wikidata) migliora qualità.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Aggiungere step di entity linking dopo extraction |
| **Baseline** | 44.79% |
| **Metrica** | MINE-1 accuracy + # entità linkate |
| **Effort** | 1-2 giorni |
| **Tool** | BLINK (Facebook), REL, spaCy-entity-linker |
| **Priorità** | 🟡 MEDIA |

---

### Exp 1.5: Ensemble di Modelli Leggeri
**Ipotesi**: Combinare output di più modelli small aumenta precision.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Run con Qwen3 14B + Llama 3.2 8B + Gemma 2 9B, voting |
| **Baseline** | 44.79% (single model) |
| **Metrica** | MINE-1 accuracy |
| **Effort** | 2-3 giorni |
| **Priorità** | 🟠 BASSA - Alto costo computazionale |

---

### Exp 1.6: Fine-tuning su KG Extraction
**Ipotesi**: Fine-tune di Qwen3 su dataset KG extraction migliora drasticamente.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | LoRA fine-tune su WebNLG, NYT-RE, o synthetic data |
| **Baseline** | 44.79% |
| **Metrica** | MINE-1 accuracy |
| **Effort** | 1 settimana |
| **Dataset** | WebNLG (DBpedia), NYT10-RE, DocRED |
| **Priorità** | 🟠 BASSA - Alto effort |

---

## 4. Piano Sperimentale - Direzione 2: Riduzione Uso LLM

**Tesi**: "L'LLM dovrebbe intervenire solo dove è insostituibile"

### Exp 2.1: NER con SpaCy/GLiNER invece di LLM
**Ipotesi**: Modelli NER specializzati sono più veloci e comparabili in accuracy.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Sostituire `_1_get_entities.py` con SpaCy/GLiNER |
| **Step Modificato** | Entity Extraction |
| **LLM Calls Risparmiate** | 1/chunk → 0 |
| **Baseline** | 44.79% con Qwen3 per entities |
| **Metrica** | MINE-1 accuracy + tempo esecuzione |
| **Effort** | 1-2 giorni |
| **Priorità** | 🟢 ALTA |

**Implementazione**:
```python
# SpaCy approach
import spacy
nlp = spacy.load("en_core_web_trf")
doc = nlp(text)
entities = [ent.text for ent in doc.ents]

# GLiNER approach (zero-shot)
from gliner import GLiNER
model = GLiNER.from_pretrained("urchade/gliner_multi")
entities = model.predict_entities(text, labels=["person", "org", "loc", ...])
```

---

### Exp 2.2: REBEL per Relation Extraction End-to-End
**Ipotesi**: REBEL (T5 fine-tuned) può fare entity + relation extraction in un solo step.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Sostituire step 1+2 con REBEL |
| **Step Modificato** | Entity + Relation Extraction |
| **LLM Calls Risparmiate** | 2-3/chunk → 0 |
| **Baseline** | 44.79% |
| **Metrica** | MINE-1 accuracy + tempo |
| **Effort** | 2-3 giorni |
| **Model** | `Babelscape/rebel-large` (HuggingFace) |
| **Priorità** | 🟢 ALTA - Potenziale game changer |

**Nota**: REBEL è stato addestrato su Wikipedia/Wikidata, potrebbe generalizzare bene.

---

### Exp 2.3: Deduplicazione Puramente Algoritmica
**Ipotesi**: SemHash + fuzzy matching può sostituire LLM dedup senza perdita significativa.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Usare solo `DeduplicateMethod.SEMHASH`, eliminare `LM_BASED` |
| **Step Modificato** | Deduplication |
| **LLM Calls Risparmiate** | Centinaia per essay |
| **Baseline** | 44.79% (già usa SEMHASH) |
| **Metrica** | MINE-1 accuracy (conferma che SEMHASH è sufficiente) |
| **Effort** | 2 ore (già implementato, solo test) |
| **Priorità** | 🟢 ALTA - Già disponibile! |

---

### Exp 2.4: Fuzzy Matching Avanzato per Dedup
**Ipotesi**: Algoritmi di record linkage possono eguagliare LLM dedup.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Aggiungere Levenshtein, Jaro-Winkler, Soundex al dedup |
| **Step Modificato** | Deduplication |
| **LLM Calls Risparmiate** | Tutte quelle del `LM_BASED` |
| **Baseline** | SemHash-only results |
| **Metrica** | MINE-1 accuracy + # duplicati trovati |
| **Effort** | 1 giorno |
| **Tool** | `py-stringmatching`, `dedupe`, `recordlinkage` |
| **Priorità** | 🟡 MEDIA |

---

### Exp 2.5: Valutazione con BERTScore invece di LLM
**Ipotesi**: BERTScore può valutare se il context contiene l'answer senza LLM.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Sostituire `ResponseEvaluator` DSPy con BERTScore |
| **Step Modificato** | MINE Evaluation |
| **LLM Calls Risparmiate** | 16/essay → 0 |
| **Baseline** | Current evaluation methodology |
| **Metrica** | Correlazione con valutazione LLM-based |
| **Effort** | 4-6 ore |
| **Priorità** | 🟡 MEDIA (solo benchmark, non produzione) |

**Implementazione**:
```python
from bert_score import score
P, R, F1 = score([context], [correct_answer], lang="en")
evaluation = 1 if F1 > threshold else 0
```

---

### Exp 2.6: NLI Model per Valutazione
**Ipotesi**: Natural Language Inference può verificare entailment context→answer.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | Usare `roberta-large-mnli` per evaluation |
| **Step Modificato** | MINE Evaluation |
| **LLM Calls Risparmiate** | 16/essay → 0 |
| **Baseline** | LLM evaluation |
| **Metrica** | Correlazione con LLM evaluation |
| **Effort** | 4-6 ore |
| **Model** | `roberta-large-mnli`, `deberta-v3-large-mnli` |
| **Priorità** | 🟡 MEDIA |

---

### Exp 2.7: Pipeline Ibrida Ottimizzata
**Ipotesi**: Combinare i migliori risultati degli esperimenti precedenti.

| Aspetto | Dettaglio |
|---------|-----------|
| **Modifica** | GLiNER/SpaCy + REBEL + SemHash + BERTScore |
| **LLM Calls** | 0 (completamente LLM-free) oppure minimal |
| **Baseline** | 44.79% + risultati esperimenti precedenti |
| **Metrica** | MINE-1 accuracy + costo totale |
| **Effort** | 3-5 giorni (integrazione) |
| **Priorità** | 🟢 ALTA - Obiettivo finale |

---

## 5. Prioritizzazione Complessiva

### Quick Wins (< 1 giorno, alto impatto potenziale)

| # | Esperimento | Effort | Impatto Atteso | Rischio |
|---|-------------|--------|----------------|---------|
| 1 | **Exp 2.3**: Conferma SEMHASH-only | 2 ore | Validare baseline | Basso |
| 2 | **Exp 1.2**: Quantizzazione Q5/Q6 | 4 ore | +2-5% accuracy | Basso |
| 3 | **Exp 1.1**: Prompt Engineering | 8 ore | +3-8% accuracy | Medio |

### Medium Term (1-3 giorni, buon ROI)

| # | Esperimento | Effort | Impatto Atteso | Rischio |
|---|-------------|--------|----------------|---------|
| 4 | **Exp 2.1**: SpaCy/GLiNER NER | 2 giorni | -100% LLM calls NER | Medio |
| 5 | **Exp 2.2**: REBEL E2E | 3 giorni | -100% LLM calls extraction | Medio |
| 6 | **Exp 2.5**: BERTScore evaluation | 1 giorno | -100% LLM calls eval | Basso |

### Long Term (1 settimana+, alto effort)

| # | Esperimento | Effort | Impatto Atteso | Rischio |
|---|-------------|--------|----------------|---------|
| 7 | **Exp 1.3**: Qwen3 32B | 3 giorni | +10-15% accuracy | Medio |
| 8 | **Exp 1.4**: Entity Linking | 2 giorni | +qualità KG | Medio |
| 9 | **Exp 1.6**: Fine-tuning | 1 settimana | +15-25% accuracy | Alto |

---

## 6. Dipendenze tra Esperimenti

```
                    ┌─────────────┐
                    │  BASELINE   │
                    │  Qwen3 14B  │
                    │   44.79%    │
                    └──────┬──────┘
                           │
           ┌───────────────┼───────────────┐
           │               │               │
           ▼               ▼               ▼
    ┌──────────────┐ ┌──────────┐ ┌──────────────┐
    │  Exp 1.1     │ │ Exp 1.2  │ │   Exp 2.3    │
    │  Prompt Eng  │ │ Q5/Q6    │ │ SEMHASH-only │
    └──────┬───────┘ └────┬─────┘ └──────┬───────┘
           │              │              │
           └──────────────┼──────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │   BEST LOCAL MODEL    │
              │   (risultato Exp 1.x) │
              └───────────┬───────────┘
                          │
           ┌──────────────┼──────────────┐
           │              │              │
           ▼              ▼              ▼
    ┌──────────────┐ ┌──────────┐ ┌──────────────┐
    │   Exp 2.1    │ │ Exp 2.2  │ │   Exp 2.4    │
    │  SpaCy NER   │ │  REBEL   │ │ Fuzzy Dedup  │
    └──────┬───────┘ └────┬─────┘ └──────┬───────┘
           │              │              │
           └──────────────┼──────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │    HYBRID PIPELINE    │
              │      (Exp 2.7)        │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │   EVALUATION SWAP     │
              │  (Exp 2.5 / 2.6)      │
              └───────────────────────┘
```

**Dipendenze critiche**:
1. Exp 1.1, 1.2 → parallelizzabili, determinano best local model
2. Exp 2.3 → prerequisito per capire se LLM dedup è necessario
3. Exp 2.1, 2.2 → parallelizzabili, dipendono da best local model
4. Exp 2.7 → dipende da tutti i precedenti

---

## 7. Metriche di Successo

### Per Direzione 1 (Baseline Forte)

| Metrica | Target | Attuale | Note |
|---------|--------|---------|------|
| MINE-1 Accuracy | > 55% | 44.79% | +10% rispetto baseline |
| GPU hours/100 essays | < 30 | ~24 | Mantenere efficienza |
| Costo API | $0 | $0 | Mantenere zero-cost |

### Per Direzione 2 (Riduzione LLM)

| Metrica | Target | Attuale | Note |
|---------|--------|---------|------|
| LLM calls/essay | < 5 | ~3-20* | Riduzione 80% |
| Tempo/essay | < 2 min | ~15 min | 7x speedup |
| Accuracy drop | < 5% | - | Mantenere qualità |
| Costo con GPT-4o | < $1/100 essays | ~$10 | 10x reduction |

*Dipende da metodo deduplicazione

### Criteri Go/No-Go

- **Esperimento successo**: Accuracy ≥ baseline O costo ridotto ≥ 50% con accuracy ≥ 90% baseline
- **Esperimento fallito**: Accuracy < 80% baseline E nessun vantaggio di costo
- **Proseguire direzione**: Almeno 2 esperimenti con successo

---

## 8. Struttura Directory Proposta

```
kg-gen_llm_reduction/
├── experiments/
│   ├── MINE/                          # Benchmark originale
│   │   ├── results/
│   │   │   ├── ollama_chat-qwen3:14b-q4_K_M-0.0-semhash/  # Baseline
│   │   │   ├── exp-1.1-prompt-eng/
│   │   │   ├── exp-1.2-q5/
│   │   │   ├── exp-2.1-spacy-ner/
│   │   │   ├── exp-2.2-rebel/
│   │   │   └── exp-2.7-hybrid/
│   │   └── REPORT_QWEN_BASELINE.md
│   │
│   ├── ablations/                     # Ablation studies
│   │   ├── ner_comparison/            # SpaCy vs GLiNER vs Flair
│   │   ├── dedup_comparison/          # SemHash vs Fuzzy vs LLM
│   │   └── eval_comparison/           # BERTScore vs NLI vs LLM
│   │
│   └── analysis/                      # Script di analisi
│       ├── compare_results.py
│       ├── cost_analysis.py
│       └── error_analysis.py
│
├── src/
│   └── kg_gen/
│       ├── steps/
│       │   ├── _1_get_entities.py
│       │   ├── _1_get_entities_spacy.py     # NEW: Exp 2.1
│       │   ├── _1_get_entities_gliner.py    # NEW: Exp 2.1
│       │   ├── _2_get_relations.py
│       │   ├── _2_get_relations_rebel.py    # NEW: Exp 2.2
│       │   └── _3_deduplicate.py
│       └── utils/
│           ├── eval_bertscore.py            # NEW: Exp 2.5
│           └── eval_nli.py                  # NEW: Exp 2.6
│
├── configs/                           # Configurazioni esperimenti
│   ├── exp_1.1_prompt.yaml
│   ├── exp_1.2_quant.yaml
│   └── ...
│
├── NEXT_STEPS.md                      # Questo file
├── REPORT_QWEN_BASELINE.md            # Link a experiments/MINE/
└── results_summary.md                 # Riassunto risultati (da creare)
```

**Branch strategy**:
```
main
├── baseline                           # Current: Qwen3 14B baseline
├── exp/1.1-prompt-engineering
├── exp/1.2-quantization
├── exp/2.1-spacy-ner
├── exp/2.2-rebel
└── exp/2.7-hybrid-pipeline
```

---

## 9. Prossimi Passi Immediati

### Settimana 1
1. [ ] **Exp 2.3**: Validare che SEMHASH-only mantiene accuracy (2h)
2. [ ] **Exp 1.2**: Test con Qwen3 14B Q5_K_M (4h)
3. [ ] **Exp 1.1**: Prima iterazione prompt engineering (8h)
4. [ ] Setup struttura directory esperimenti

### Settimana 2
5. [ ] **Exp 2.1**: Implementare SpaCy/GLiNER extraction (2 giorni)
6. [ ] **Exp 2.5**: Implementare BERTScore evaluation (1 giorno)
7. [ ] Analisi errori dettagliata su baseline

### Settimana 3
8. [ ] **Exp 2.2**: Test REBEL per extraction (3 giorni)
9. [ ] Confronto risultati e decisione su pipeline ibrida

### Settimana 4
10. [ ] **Exp 2.7**: Integrazione pipeline ibrida finale
11. [ ] Report finale con confronto costi/accuracy

---

## 10. Risorse Necessarie

### Hardware
- GPU: 1x NVIDIA A16 (14.6 GiB) per la maggior parte degli esperimenti
- GPU: 2x A16 o 1x A100 per Exp 1.3 (32B model)
- Storage: ~50 GB per modelli e risultati

### Software/Modelli da Installare
```bash
# NER alternatives
pip install spacy transformers gliner

# Relation extraction
pip install rebel-large  # o da HuggingFace

# Evaluation alternatives
pip install bert-score evaluate

# Fuzzy matching
pip install py-stringmatching dedupe recordlinkage
```

### Tempo Stimato Totale
- Quick wins (Exp 1.1, 1.2, 2.3): ~2 giorni
- Core experiments (Exp 2.1, 2.2, 2.5): ~1 settimana
- Integration (Exp 2.7): ~3-5 giorni
- **Totale**: ~3 settimane per completare il piano

---

**Data creazione**: 2026-03-29
**Autore**: Flavio Lalerio
**Versione**: 1.0
