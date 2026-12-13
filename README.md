# Evaluating Chunking and Retrieval Strategies for Lightweight Retrieval-Augmented Generation Systems

This repository contains the implementation developed for my Master's thesis at **ESILV – École Supérieure d'Ingénieurs Léonard de Vinci**.

The project presents a lightweight Retrieval-Augmented Generation (RAG) framework designed to systematically evaluate the impact of different document chunking strategies and retrieval methods on retrieval effectiveness and response quality.

---

# Thesis Objective

The objective of this research is to investigate how different document chunking strategies interact with various retrieval methods within a lightweight RAG pipeline.

The framework evaluates multiple combinations of chunking strategies and retrieval methods while keeping all other components constant, enabling a fair comparison of their impact on retrieval performance and answer generation quality.

---

# Framework Overview

The implemented RAG pipeline consists of the following stages:

```
Documents
    │
    ▼
Document Preprocessing
    │
    ▼
Document Chunking
    │
    ▼
E5-base-v2 Embedding
    │
    ▼
FAISS Vector Database
    │
──────────────────────────────────────────────
    │
    ▼
User Query
    │
    ▼
E5-base-v2 Embedding
    │
    ▼
Retriever
(BM25 | Dense | Hybrid)
    │
    ▼
Top-k Retrieved Chunks
    │
    ▼
Prompt Construction
    │
    ▼
Qwen2.5:7B (Ollama)
    │
    ▼
Generated Response
```

---

# Project Structure

```
rag-thesis/
│
├── chunking/
│   ├── fixed.py
│   ├── recursive.py
│   ├── semantic.py
│   ├── hierarchical.py
│   └── adaptive.py
│
├── embeddings/
│   └── e5_embedding.py
│
├── retrieval/
│   ├── bm25.py
│   ├── dense.py
│   └── hybrid.py
│
├── vectorstore/
│   └── faiss_store.py
│
├── llm/
│   └── ollama_llm.py
│
├── evaluation/
│   ├── retrieval_metrics.py
│   └── ragas_metrics.py
│
├── experiments/
│   ├── configs/
│   ├── experiment_runner.py
│   └── experiment_result.py
│
├── data/
│   └── datasets/
│
├── results/
│   └── logs/
│
├── main.py
└── README.md
```

---

# Experimental Configuration

## Document Chunking Strategies

- Fixed-size Chunking
- Recursive Chunking
- Semantic Chunking
- Hierarchical Chunking
- Adaptive Chunking

---

## Retrieval Methods

- BM25
- Dense Retrieval
- Hybrid Retrieval

---

## Embedding Model

- **intfloat/e5-base-v2**

---

## Vector Database

- **FAISS**

---

## Large Language Model

- **Qwen2.5:7B**
- **Ollama**

---

## Benchmark Datasets

The experiments are conducted using three datasets from the **BEIR benchmark**:

- Natural Questions (NQ)
- HotpotQA
- SciFact

---

## Evaluation Metrics

### Retrieval Metrics

- Recall@k
- Precision@k
- Hit Rate
- Mean Reciprocal Rank (MRR)
- Retrieval Latency

### Generation Metrics (RAGAS)

- Faithfulness
- Answer Relevancy

---

# Running the Experiments

Run all experiments using:

```bash
python main.py
```

The framework automatically evaluates every combination of:

- 5 Chunking Strategies
- 3 Retrieval Methods
- 3 BEIR Datasets

Total Experiments:

```
5 × 3 × 3 = 45 Experiments
```

---

# Results

Experimental results are automatically stored in:

```
results/logs/
```

Generated files:

```
experiment_results.csv
experiment_failures.csv
```

---

# Scaled Single-GPU Benchmark (Google Colab L4)

To scale evaluation beyond small local development subsets to **25,183 indexed BEIR documents** (full `5,183` SciFact + `10,000` NQ + `10,000` HotpotQA with 100% gold and two-hop coverage) and **4,500 evaluated query runs** (`100` queries/dataset × `45` factorial configurations), the repository includes an automated Google Colab L4 pipeline under `experiments/colab/`:

```bash
# 1. Build deterministic query-first BEIR bundle (seed=42, written under gitignored data/datasets/)
python3 experiments/colab/prepare_dataset_bundle.py

# 2. Provision Colab L4, run Phase 1 (CUDA E5-base-v2 + FAISS/BM25/RRF) & Phase 2 (vLLM BF16 Qwen2.5-7B + RAGAS v0.2), download results, and auto-stop VM
bash experiments/colab/launch_colab.sh

# 3. (Optional) Run targeted B1/B2 ablations on Colab L4 (Weighted RRF alpha-sweep, Top-k, bm25s latency, and Llama-3.1-8B cross-judge audit)
python3 experiments/colab/run_colab_ablations.py --data-dir /content/work/beir_colab --phase all

# 4. Regenerate all 8 publication-grade 300-DPI IEEE figures into results/graphs_colab/
python3 results/generate_figures_colab.py
```

Scaled outputs are stored separately so the original local logs remain untouched:
- `results/logs/experiment_results_colab.csv` (14-column schema matching `experiment_results.csv`)
- `results/logs/experiment_stats_colab.csv` (SDs, median/P95 latency, chunk counts, abstention rates, timing)
- `results/logs/per_query_colab.jsonl.gz` (all `4,500` query-level records for paired significance testing)
- `results/logs/ablation_weighted_rrf.csv`, `ablation_topk.csv`, `ablation_bm25s_latency.csv`, `ablation_cross_judge.csv` (B1/B2 ablation outputs)
- `results/graphs_colab/` (8 publication-grade 300-DPI PNG and vector PDF IEEE figures)

---

# Technologies Used

- Python
- LangChain
- FAISS
- Ollama
- Qwen2.5:7B
- Hugging Face Transformers
- E5-base-v2
- BEIR
- RAGAS

---

# Thesis Information

**Title**

> Evaluating Chunking and Retrieval Strategies for Lightweight Retrieval-Augmented Generation Systems

**Institution**

ESILV – École Supérieure d'Ingénieurs Léonard de Vinci

Master of Science in Data Science & Artificial Intelligence

---

# License

This repository is intended for academic research purposes.