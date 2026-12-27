# Evaluating Chunking and Retrieval Strategies for Lightweight Retrieval-Augmented Generation Systems

This repository contains the implementation, reproducible benchmarking scripts, raw evaluation logs, and publication figures developed for my Master's thesis at **ESILV – École Supérieure d'Ingénieurs Léonard de Vinci**.

The project presents a controlled, open-weight single-GPU **Retrieval-Augmented Generation (RAG)** benchmarking framework that systematically evaluates how **5 document chunking strategies** interact with **3 retrieval methods** across **3 heterogeneous BEIR datasets** (**25,183 indexed documents**, **45 configurations**, **4,500 evaluated queries**), supplemented by targeted **weighted RRF**, **top-$k$**, **vectorized `bm25s` latency**, and **independent `Meta-Llama-3.1-8B-Instruct` cross-judge** ablations.

---

## Thesis Objective

The objective of this research is to isolate the causal impact of document chunking and retrieval strategy on both retrieval effectiveness and downstream grounded generation quality under lightweight, open-weight single-GPU deployment.

By holding document preprocessing, embeddings (`intfloat/e5-base-v2`), exact vector indexing (`FAISS IndexFlatIP`), generator (`Qwen/Qwen2.5-7B-Instruct` in native `BF16` via `vLLM`, `temperature = 0`), strict context-only grounding prompt, and `RAGAS v0.2` evaluation strictly constant across all 45 runs, performance differences are isolated directly to chunking and retrieval choices.

---

## Framework Overview

![Lightweight RAG Benchmarking Framework Architecture](results/graphs_colab/rag_framework.png)

The modular two-phase pipeline guarantees that sparse, dense, and hybrid retrievers operate over **byte-identical chunk collections** while cleanly isolating GPU VRAM on a single 24 GB NVIDIA L4 GPU:

```text
Phase I — Offline Corpus Ingestion & Dual Indexing (cached once per Dataset × Chunker = 15 passes)
  BEIR Corpora (25,183 docs)
    └─▶ Normalization (Title + Body)
          └─▶ Document Chunking (Fixed | Recursive | Semantic | Hierarchical | Adaptive)
                ├─▶ Lexical Inverted Index  (BM25Okapi / vectorized bm25s)
                └─▶ Dense Vector Index      ("passage: " + E5-base-v2 CUDA → L2-norm → FAISS IndexFlatIP)

Phase II — Online Retrieval, Grounded Generation & Auditing (45 configs · 4,500 queries)
  BEIR Test Query (100 / dataset, seed = 42)
    └─▶ Retriever (BM25 | Dense FAISS | Hybrid RRF_α) ──▶ Top-k Chunks (k = 5; ablation k ∈ {1, 3, 5, 10})
          ├─▶ Retrieval Metrics  (Recall@k, Precision@k, Hit Rate@k, MRR, Mean/Median/P95 Latency)
          └─▶ Strict Grounding Prompt ([Document 1..5] + Abstention Rule)
                └─▶ Qwen/Qwen2.5-7B-Instruct (BF16 via vLLM, T = 0; local Ollama runner also included)
                      └─▶ Evaluation Suite
                            ├─▶ Abstention Rate & Conditional (Answered-Only) Quality
                            ├─▶ RAGAS v0.2 (Faithfulness & Answer Relevancy; primary Qwen2.5-7B judge)
                            ├─▶ Paired Bootstrap Significance Tests (5,000 resamples, 95% CI)
                            └─▶ Independent Cross-Judge Audit (Meta-Llama-3.1-8B-Instruct, n = 450)
```

---

## Key Results Summary

### 1. Retrieval Method Comparison (`k = 5`, `n = 1,500` queries per retriever)

All pairwise contrasts are statistically significant (`p < 0.001`, 5,000 paired bootstrap resamples):

| Retriever | Recall@5 | Precision@5 | Hit Rate@5 | MRR | Faithfulness | Ans. Relevancy | Abstention | Mean Latency (`rank-bm25` / `bm25s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25** | 0.656 | 0.193 | 0.743 | 0.668 | 0.433 | 0.332 | 60.1% | 60.5 ms / **0.54 ms** |
| **Dense (`E5-base-v2` + FAISS)** | **0.852** | **0.252** | **0.892** | **0.844** | **0.543** | **0.457** | **45.0%** | **16.1 ms** |
| **Hybrid (Unweighted RRF, α = 0.50)** | 0.803 | 0.238 | 0.855 | 0.776 | 0.506 | 0.405 | 50.9% | 75.5 ms / **16.5 ms** |

### 2. Chunking Strategy Comparison (`n = 900` queries per chunker)

| Chunker | Avg Chunks | Avg Index Time | Recall@5 | Hit Rate@5 | MRR | Faithfulness | Ans. Relevancy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed-Size** (`W=500, O=100`) | 17,328 | 60.7 s | 0.769 | 0.829 | **0.768** | **0.511** | **0.419** |
| **Recursive** (`W=500, O=100`) | 18,907 | 61.3 s | 0.763 | 0.823 | 0.751 | 0.482 | 0.386 |
| **Semantic** (`E5, τ=0.75, max 5 sents`) | 15,826 | 112.3 s | 0.774 | **0.840** | 0.765 | 0.468 | 0.377 |
| **Hierarchical** (`Header + Text, ≤500`) | **15,046** | **53.2 s** | 0.768 | 0.824 | 0.766 | 0.499 | 0.404 |
| **Adaptive** (`Paragraph/Sentence, ≤500`) | 15,789 | 55.3 s | **0.778** | 0.833 | 0.764 | 0.509 | 0.406 |

### 3. Conditional Abstention Analysis & Targeted Ablations (B1 & B2)

- **Strict-Grounding Conditional Quality:** Separating strict-prompt abstentions (`32.4%` NQ, `44.7%` HotpotQA, `78.9%` SciFact) reveals **0.876 (NQ)**, **0.857 (HotpotQA)**, and **0.932 (SciFact)** Faithfulness whenever `Qwen2.5-7B` produces an answer.
- **B1.1 — Weighted RRF (`α ∈ [0, 1]` sweep, 11 operating points):** Dense-leaning fusion (`α = 0.80–0.85`) eliminates unweighted RRF degradation, **outperforming pure Dense on SciFact at `k = 5` (`0.697` with `bm25s` / `0.692` with `rank-bm25` vs. `0.688` Dense)** and matching/edging Dense globally at `α = 0.95` (`0.8523` vs. `0.8519` Recall@5).
- **B1.2 — Top-$k$ Sensitivity (`k ∈ {1, 3, 5, 10}`):** Dense leads at `k ∈ {1, 3, 5}`, while a **crossover occurs at `k = 10`**, where Weighted Hybrid (`α = 0.85`) achieves the highest Recall@10 across all three benchmarks (**`0.894` vs. `0.887` Dense**; HotpotQA `0.920` vs. `0.904`, SciFact `0.762` vs. `0.758`, NQ `1.000`).
- **B1.3 — Vectorized `bm25s` Latency:** Replacing pure-Python `rank-bm25` (`60.5 ms` mean, `99.3 ms` P95) with eager sparse-matrix `bm25s` cuts lexical search to **`0.54 ms` (`112×` faster)** and lowers Hybrid latency from **`75.5 ms` to `16.5 ms`** (within `+0.4 ms` of GPU Dense).
- **B2 — Independent Cross-Judge Audit (`Meta-Llama-3.1-8B-Instruct`, `n = 450` byte-identical QA triples):** Confirms zero self-preference inflation—Answer Relevancy reaches **`r = 0.988` (`ρ = 0.952`, `MAD = 0.019`)**, answered-only Faithfulness converges tightly (`0.903` Qwen vs. `0.893` Llama), Qwen graded itself *more strictly* overall (`0.524` vs. `0.615`), and Llama confirms the identical **`Dense (0.685) > Hybrid (0.593) > BM25 (0.568)`** hierarchy.

---

## Experimental Configuration

| Component | Specification |
| :--- | :--- |
| **Scaled Benchmark Hardware** | Single NVIDIA L4 GPU (24 GB VRAM), 12 vCPUs, 52 GB RAM (Google Colab) |
| **Benchmark Datasets (BEIR `test`)** | **Natural Questions (NQ):** `10,000` docs (`130` gold + distractors), `100` queries<br>**HotpotQA (2-hop):** `10,000` docs (`199` unique gold / `200` qrel pairs + distractors), `100` queries<br>**SciFact (Full):** all `5,183` docs (`100` unique gold / `112` qrel pairs), `100` queries<br>*(Deterministic query-first reservoir sampling with `seed = 42`; `100%` gold & two-hop coverage)* |
| **Chunking Strategies (5)** | Fixed-Size (`W=500, O=100`), Recursive (`W=500, O=100`), Semantic (`E5-base-v2`, `τ=0.75`, `M_max=5` sents), Hierarchical (`Header + Text`, `W_max=500`), Adaptive (`W_max=500`) |
| **Embedding Model** | `intfloat/e5-base-v2` (768-dim, asymmetric `"passage: "` / `"query: "` prefixes, L2-normalized) |
| **Retrieval & Indexes (3)** | Sparse (`BM25Okapi` via `rank-bm25` + vectorized `bm25s`), Dense (`FAISS IndexFlatIP` exact cosine), Hybrid (Reciprocal Rank Fusion, `k_RRF=60`, `K_c=50`, `α=0.50` main + `α ∈ [0, 1]` sweep) |
| **Generator LLM** | `Qwen/Qwen2.5-7B-Instruct` served in native `BF16` via **`vLLM`** (`T=0.0`, `max_tokens=512`, strict abstention prompt); local `Ollama` backend also supported in `llm/ollama_llm.py` |
| **Evaluation & Judges** | Retrieval (`Recall@k`, `Precision@k`, `Hit Rate@k`, `MRR`, Mean/Median/P95 Latency after 5 warmups), Generation (`RAGAS v0.2` Faithfulness & Answer Relevancy + Abstention Rate + Conditional Quality), Primary Judge (`Qwen/Qwen2.5-7B-Instruct`, JSON-constrained), Independent Audit Judge (`NousResearch/Meta-Llama-3.1-8B-Instruct`, `BF16`, `n=450`), Paired Bootstrap (`5,000` resamples, `95% CI`) |

---

## Project Structure

```text
rag-thesis/
│
├── chunking/
│   ├── base.py
│   ├── fixed.py                        # Fixed-size sliding window (500/100)
│   ├── recursive.py                    # LangChain RecursiveCharacterTextSplitter
│   ├── semantic.py                     # Sentence-embedding cosine semantic chunker
│   ├── hierarchical.py                 # Regex heading-aware structural chunker
│   ├── adaptive.py                     # Paragraph/sentence density-adaptive chunker
│   └── utils.py
│
├── embeddings/
│   └── e5_embedding.py                 # Asymmetric intfloat/e5-base-v2 encoder
│
├── vectorstore/
│   └── faiss_store.py                  # L2-normalized exact FAISS IndexFlatIP store
│
├── retrieval/
│   ├── base.py
│   ├── bm25.py                         # BM25Okapi sparse lexical retriever
│   ├── dense.py                        # FAISS dense semantic retriever
│   ├── hybrid.py                       # Reciprocal Rank Fusion (RRF) retriever
│   └── factory.py
│
├── llm/
│   ├── prompts.py                      # Strict context-only prompt & abstention rule
│   ├── prompt_builder.py
│   ├── generator.py
│   ├── ollama_llm.py                   # Local Ollama LLM backend
│   └── ragas_ollama.py                 # Local Ollama RAGAS adapter
│
├── evaluation/
│   ├── dataset.py
│   ├── evaluator.py
│   ├── metrics.py                      # Recall@k, Precision@k, Hit Rate@k, MRR
│   └── ragas_metrics.py                # RAGAS Faithfulness & Answer Relevancy wrapper
│
├── loaders/
│   ├── beir_loader.py                  # BEIR corpus/queries/qrels loader
│   ├── pdf_loader.py
│   └── text_loader.py
│
├── experiments/
│   ├── colab/
│   │   ├── prepare_dataset_bundle.py   # Deterministic query-first BEIR sampler (seed=42)
│   │   ├── run_colab_benchmark.py      # Two-phase L4 GPU 45-run benchmark (CUDA E5 + vLLM + RAGAS)
│   │   ├── run_colab_ablations.py      # B1 (Weighted RRF, Top-k, bm25s) & B2 (Llama-3.1-8B audit)
│   │   └── launch_colab.sh             # End-to-end Colab CLI launcher & VM auto-teardown
│   ├── configs/
│   │   └── experiment_config.py
│   ├── experiment_runner.py            # Local 45-run experiment orchestrator
│   ├── results.py
│   ├── run_all.py
│   └── run_experiment.py
│
├── results/
│   ├── generate_figures_colab.py       # Generates all 8 publication-grade 300-DPI IEEE figures
│   ├── generate_figures.py             # Original local development figure script
│   ├── graphs_colab/                   # 8 final 300-DPI PNG & vector PDF figures (Fig. 1–8)
│   ├── graphs/                         # Original local development figures
│   └── logs/
│       ├── experiment_results_colab.csv    # 45 scaled benchmark runs (main metrics)
│       ├── experiment_stats_colab.csv      # SDs, median/P95 latency, chunk counts, abstention, timing
│       ├── per_query_colab.jsonl.gz        # All 4,500 per-query records (for bootstrap tests)
│       ├── ablation_weighted_rrf.csv       # B1.1 Weighted RRF α-sweep (11 weights × 15 indexes × 2 BM25)
│       ├── ablation_topk.csv               # B1.2 Top-k cutoff sweep (k ∈ {1, 3, 5, 10})
│       ├── ablation_bm25s_latency.csv      # B1.3 Vectorized bm25s vs. rank-bm25 latency breakdown
│       ├── ablation_cross_judge.csv        # B2 Qwen2.5-7B vs. Meta-Llama-3.1-8B-Instruct (n = 450)
│       ├── experiment_results.csv          # Original local development subset results
│       └── experiment_failures.csv
│
├── data/datasets/                      # Local BEIR corpora & gitignored Colab bundle
├── tests/                              # Unit tests for chunkers, retrievers, embeddings & metrics
├── main.py                             # Local development entrypoint
└── README.md
```

---

## Reproducing the Experiments

### A. Scaled Single-GPU Benchmark & Ablations (Google Colab NVIDIA L4 — Thesis Paper Results)

```bash
# 1. Build deterministic query-first BEIR bundle (seed=42, saved under gitignored data/datasets/)
python3 experiments/colab/prepare_dataset_bundle.py

# 2. Provision Colab L4, run Phase 1 (CUDA E5-base-v2 + FAISS/BM25/RRF) & Phase 2
#    (vLLM BF16 Qwen2.5-7B-Instruct + RAGAS v0.2), download logs, and auto-stop VM
bash experiments/colab/launch_colab.sh

# 3. Run targeted B1/B2 ablations on Colab L4
#    (Weighted RRF α-sweep, Top-k sensitivity, bm25s latency, and Llama-3.1-8B cross-judge audit)
python3 experiments/colab/run_colab_ablations.py --data-dir /content/work/beir_colab --phase all

# 4. Regenerate all 8 publication-grade 300-DPI IEEE figures into results/graphs_colab/
python3 results/generate_figures_colab.py
```

### B. Local Development Pipeline (CPU / Apple Silicon + Ollama)

For lightweight local execution over smaller development subsets using Ollama (`qwen2.5:7b`):

```bash
python main.py
```

Local outputs are stored separately in `results/logs/experiment_results.csv` and `results/logs/experiment_failures.csv` so the scaled Colab logs remain untouched.

---

## Technologies Used

- **Core:** Python 3, PyTorch (CUDA), NumPy, SciPy
- **Chunking & NLP:** NLTK (Punkt), LangChain (`RecursiveCharacterTextSplitter`)
- **Embeddings & Retrieval:** Sentence Transformers (`intfloat/e5-base-v2`), FAISS (`IndexFlatIP`), `rank-bm25` (`BM25Okapi`), `bm25s`
- **LLM Serving & Models:** `vLLM` (PagedAttention, native `BF16`), `Qwen/Qwen2.5-7B-Instruct`, `NousResearch/Meta-Llama-3.1-8B-Instruct`, Ollama (local runner)
- **Benchmarking & Evaluation:** BEIR, `RAGAS v0.2`, Matplotlib (300-DPI IEEE figures)

---

## Thesis Information

**Title**

> Evaluating Chunking and Retrieval Strategies for Lightweight Retrieval-Augmented Generation Systems

**Institution**

ESILV – École Supérieure d'Ingénieurs Léonard de Vinci

Master of Science in Data Science & Artificial Intelligence

---

## License

This repository is intended for academic research purposes.
