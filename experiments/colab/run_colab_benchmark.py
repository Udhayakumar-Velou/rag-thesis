#!/usr/bin/env python3
"""
Large-scale GPU RAG benchmark runner for Google Colab (NVIDIA L4).

Preserves the exact 45-configuration experimental design of the thesis
(5 chunkers x 3 retrievers x 3 BEIR datasets, intfloat/e5-base-v2 +
Qwen/Qwen2.5-7B-Instruct + RAGAS v0.2), while scaling to:
  - SciFact  : full 5,183 corpus docs + 100 test queries
  - NQ       : 10,000 corpus docs (100% gold coverage) + 100 test queries
  - HotpotQA : 10,000 corpus docs (100% multi-hop gold coverage) + 100 test queries

Two-phase execution isolates GPU VRAM cleanly on a single 24 GB L4:
  Phase 1 (retrieval) : CUDA E5-base-v2 + FAISS IndexFlatIP + BM25Okapi + RRF
                        (cached once per dataset x chunker = 15 passes), warmup
                        latency timing, saves top-5 retrieved contexts + metrics.
  Phase 2 (generation): Local vLLM OpenAI server serving Qwen/Qwen2.5-7B-Instruct
                        in BF16 + concurrent answer generation + concurrent
                        RAGAS v0.2 Faithfulness & AnswerRelevancy with per-run
                        CSV checkpointing (1/45 .. 45/45) and resume support.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import gc
import gzip
import json
import math
import os
import pickle
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import faiss
import nltk
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chunking.adaptive import AdaptiveChunker
from chunking.fixed import FixedChunker
from chunking.hierarchical import HierarchicalChunker
from chunking.recursive import RecursiveChunker
from chunking.utils import create_chunk
from evaluation.metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
)
from llm.prompts import ANSWER_TEMPLATE, SYSTEM_PROMPT
from models.chunk import Chunk
from models.document import Document


MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
EMBEDDING_MODEL_ID = "intfloat/e5-base-v2"
TOP_K = 5
RRF_K = 60
CANDIDATE_K = 50
WARMUP_QUERIES = 5
DATASETS = ["nq", "hotpotqa", "scifact"]
CHUNKER_NAMES = ["fixed", "recursive", "semantic", "hierarchical", "adaptive"]
RETRIEVER_NAMES = ["dense", "bm25", "hybrid"]

CHUNKER_CLASS_LABELS = {
    "fixed": "FixedChunker",
    "recursive": "RecursiveChunker",
    "semantic": "SemanticChunker",
    "hierarchical": "HierarchicalChunker",
    "adaptive": "AdaptiveChunker",
}

ABSTENTION_MARKER = "i don't know based on the provided context"


# ==============================================================================
# Dataset Loading (BEIR Bundle)
# ==============================================================================

def load_beir_subset(dataset_dir: Path) -> Tuple[List[Document], Dict[str, str], Dict[str, Dict[str, int]]]:
    """Load bundled BEIR subset directly without extra BEIR dependencies."""
    documents: List[Document] = []
    with (dataset_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            title = obj.get("title", "") or ""
            text = obj.get("text", "") or ""
            full_text = f"{title}\n{text}".strip()
            documents.append(Document(id=str(obj["_id"]), text=full_text))

    queries: Dict[str, str] = {}
    with (dataset_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            queries[str(obj["_id"])] = obj["text"]

    qrels: Dict[str, Dict[str, int]] = {}
    with (dataset_dir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header and header[0].lower() != "query-id":
            qid, cid, score = header[0], header[1], int(header[2])
            if score > 0:
                qrels.setdefault(qid, {})[cid] = score
        for row in reader:
            if len(row) < 3:
                continue
            qid, cid, score = row[0], row[1], int(row[2])
            if score > 0:
                qrels.setdefault(qid, {})[cid] = score

    # Preserve query ordering
    valid_qids = [qid for qid in queries.keys() if qid in qrels and qrels[qid]]
    queries = {qid: queries[qid] for qid in valid_qids}
    qrels = {qid: qrels[qid] for qid in valid_qids}
    return documents, queries, qrels


# ==============================================================================
# GPU Embedding Model & Chunkers
# ==============================================================================

class FastGPU_E5Embedding:
    """CUDA-accelerated intfloat/e5-base-v2 matching E5Embedding prefix conventions."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_ID, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Embed] Loading {model_name} on {self.device}...")
        self.model = SentenceTransformer(model_name, device=self.device)

    def embed_documents(self, texts: Sequence[str], batch_size: int = 512) -> np.ndarray:
        prefixed = [f"passage: {t}" for t in texts]
        emb = self.model.encode(
            prefixed,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return emb.astype(np.float32, copy=False)

    def embed_query(self, query: str) -> np.ndarray:
        emb = self.model.encode(
            f"query: {query}",
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        return emb.astype(np.float32, copy=False)


class TitlePreservingHierarchicalChunker(HierarchicalChunker):
    """
    HierarchicalChunker preserving detected section headings inside chunk text
    so document titles matching heading rules (e.g., uppercase or year-prefixed
    titles) remain searchable during retrieval.
    """

    def split(self, text: str, document_id: str = "doc_0") -> List[Chunk]:
        chunks = super().split(text=text, document_id=document_id)
        for ch in chunks:
            sec = getattr(ch, "section", None)
            if sec and sec != "Document":
                if not ch.text.lower().startswith(sec.lower()):
                    ch.text = f"{sec}\n{ch.text}"
                    ch.length = len(ch.text)
        return chunks


def build_semantic_chunks_batched(
    documents: List[Document],
    embedder: FastGPU_E5Embedding,
    similarity_threshold: float = 0.75,
    max_chunk_sentences: int = 5,
    batch_size: int = 512,
) -> List[Chunk]:
    """
    Mathematically identical to chunking.semantic.SemanticChunker, but encodes
    all sentences across the dataset in one batched CUDA pass (~100x faster).
    """
    doc_sentences: List[Tuple[Document, List[str]]] = []
    flat_sentences: List[str] = []
    offsets: List[Tuple[int, int]] = []

    for doc in documents:
        if not doc.text or not doc.text.strip():
            doc_sentences.append((doc, []))
            offsets.append((len(flat_sentences), len(flat_sentences)))
            continue
        sents = nltk.sent_tokenize(doc.text)
        doc_sentences.append((doc, sents))
        if len(sents) > 1:
            start_idx = len(flat_sentences)
            flat_sentences.extend(sents)
            offsets.append((start_idx, len(flat_sentences)))
        else:
            offsets.append((len(flat_sentences), len(flat_sentences)))

    all_embs = (
        embedder.embed_documents(flat_sentences, batch_size=batch_size)
        if flat_sentences
        else np.zeros((0, 768), dtype=np.float32)
    )

    chunks: List[Chunk] = []
    for (doc, sents), (lo, hi) in zip(doc_sentences, offsets):
        if not sents:
            continue
        if len(sents) == 1:
            chunks.append(
                create_chunk(
                    chunk_id=0,
                    document_id=doc.id,
                    text=sents[0],
                    start=0,
                    end=len(sents[0]),
                )
            )
            continue

        embs = all_embs[lo:hi]
        # Adjacent cosine similarities via L2-normalized dot product
        sims = np.sum(embs[:-1] * embs[1:], axis=1)

        current_chunk = [sents[0]]
        chunk_start = doc.text.find(sents[0])
        if chunk_start == -1:
            chunk_start = 0
        chunk_id = 0

        for i in range(1, len(sents)):
            if (
                float(sims[i - 1]) >= similarity_threshold
                and len(current_chunk) < max_chunk_sentences
            ):
                current_chunk.append(sents[i])
            else:
                chunk_text = " ".join(current_chunk)
                start = chunk_start
                end = start + len(chunk_text)
                chunks.append(
                    create_chunk(
                        chunk_id=chunk_id,
                        document_id=doc.id,
                        text=chunk_text,
                        start=start,
                        end=end,
                    )
                )
                chunk_id += 1
                current_chunk = [sents[i]]
                nxt = doc.text.find(sents[i], end)
                chunk_start = nxt if nxt != -1 else end

        if current_chunk:
            chunk_text = " ".join(current_chunk)
            start = chunk_start
            end = start + len(chunk_text)
            chunks.append(
                create_chunk(
                    chunk_id=chunk_id,
                    document_id=doc.id,
                    text=chunk_text,
                    start=start,
                    end=end,
                )
            )

    return chunks


def chunk_dataset(
    chunker_name: str,
    documents: List[Document],
    embedder: FastGPU_E5Embedding,
) -> List[Chunk]:
    if chunker_name == "semantic":
        return build_semantic_chunks_batched(
            documents=documents,
            embedder=embedder,
            similarity_threshold=0.75,
            max_chunk_sentences=5,
        )

    if chunker_name == "fixed":
        chunker = FixedChunker(chunk_size=500, chunk_overlap=100)
    elif chunker_name == "recursive":
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=100)
    elif chunker_name == "hierarchical":
        chunker = TitlePreservingHierarchicalChunker(max_chunk_size=500)
    elif chunker_name == "adaptive":
        chunker = AdaptiveChunker(max_chunk_size=500, min_chunk_size=250)
    else:
        raise ValueError(f"Unknown chunker: {chunker_name}")

    chunks: List[Chunk] = []
    for doc in documents:
        chunks.extend(chunker.split(text=doc.text, document_id=doc.id))
    return chunks


# ==============================================================================
# Cached Retrievers (Dense FAISS + BM25 + Hybrid RRF)
# ==============================================================================

class CachedDenseRetriever:
    def __init__(self, chunks: List[Chunk], embeddings: np.ndarray, embedder: FastGPU_E5Embedding):
        self.chunks = chunks
        self.embedder = embedder
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Chunk]:
        q_emb = self.embedder.embed_query(query).reshape(1, -1)
        _, indices = self.index.search(q_emb, top_k)
        return [self.chunks[idx] for idx in indices[0] if idx != -1]


class CachedBM25Retriever:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        tokenized_corpus = [chunk.text.lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Chunk]:
        tokenized_query = query.lower().split()
        scores = np.asarray(self.bm25.get_scores(tokenized_query), dtype=np.float64)
        n = len(scores)
        k = min(top_k, n)
        if k == 0:
            return []
        if k < n:
            # Exact top-k with deterministic stable tie-breaking
            cand_idx = np.argpartition(-scores, k - 1)[:k]
            # Handle ties at boundary safely by including elements equal to boundary score
            boundary = scores[cand_idx].min()
            tied_idx = np.flatnonzero(scores >= boundary)
            if len(tied_idx) <= 2048:
                order = tied_idx[np.argsort(-scores[tied_idx], kind="stable")][:k]
            else:
                order = np.argsort(-scores, kind="stable")[:k]
        else:
            order = np.argsort(-scores, kind="stable")[:k]
        return [self.chunks[int(i)] for i in order]


class CachedHybridRetriever:
    def __init__(
        self,
        dense_retriever: CachedDenseRetriever,
        bm25_retriever: CachedBM25Retriever,
        rrf_k: int = RRF_K,
        candidate_k: int = CANDIDATE_K,
    ):
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Chunk]:
        ck = max(top_k * 10, self.candidate_k)
        dense_results = self.dense_retriever.retrieve(query=query, top_k=ck)
        bm25_results = self.bm25_retriever.retrieve(query=query, top_k=ck)

        fused_scores: Dict[Tuple[str, int], float] = {}
        chunk_map: Dict[Tuple[str, int], Chunk] = {}

        for rank, ch in enumerate(dense_results, start=1):
            key = (ch.document_id, ch.id)
            chunk_map[key] = ch
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, ch in enumerate(bm25_results, start=1):
            key = (ch.document_id, ch.id)
            chunk_map[key] = ch
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [chunk_map[key] for key, _ in ranked[:top_k]]


# ==============================================================================
# Phase 1: Retrieval & Caching (15 Indexing Passes -> 45 Experiments)
# ==============================================================================

def run_phase1_retrieval(data_dir: Path, work_dir: Path) -> Path:
    cache_path = work_dir / "phase1_retrieval_cache.pkl"
    if cache_path.exists():
        print(f"[Phase 1] Reusing existing retrieval cache: {cache_path}")
        return cache_path

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    embedder = FastGPU_E5Embedding(EMBEDDING_MODEL_ID)
    all_runs: List[dict] = []
    t_phase_start = time.perf_counter()

    for dataset_name in DATASETS:
        ds_dir = data_dir / dataset_name
        documents, queries, qrels = load_beir_subset(ds_dir)
        qids = list(queries.keys())
        print(
            f"\n{'=' * 72}\n"
            f"[Phase 1] Dataset: {dataset_name.upper()} "
            f"({len(documents):,} docs, {len(qids)} queries)\n"
            f"{'=' * 72}"
        )

        for chunker_name in CHUNKER_NAMES:
            t_idx0 = time.perf_counter()
            chunks = chunk_dataset(chunker_name, documents, embedder)
            t_chunk = time.perf_counter() - t_idx0

            t_emb0 = time.perf_counter()
            chunk_texts = [c.text for c in chunks]
            chunk_embeddings = embedder.embed_documents(chunk_texts, batch_size=512)
            t_emb = time.perf_counter() - t_emb0

            t_bm0 = time.perf_counter()
            dense_ret = CachedDenseRetriever(chunks, chunk_embeddings, embedder)
            bm25_ret = CachedBM25Retriever(chunks)
            hybrid_ret = CachedHybridRetriever(dense_ret, bm25_ret, rrf_k=RRF_K, candidate_k=CANDIDATE_K)
            t_bm = time.perf_counter() - t_bm0

            index_time_s = time.perf_counter() - t_idx0
            print(
                f"  [{dataset_name}/{chunker_name}] {len(chunks):,} chunks | "
                f"chunk={t_chunk:.1f}s embed={t_emb:.1f}s bm25+faiss={t_bm:.1f}s"
            )

            retrievers = {
                "dense": dense_ret,
                "bm25": bm25_ret,
                "hybrid": hybrid_ret,
            }

            for retriever_name in RETRIEVER_NAMES:
                ret = retrievers[retriever_name]
                exp_name = f"{chunker_name}_{retriever_name}_{dataset_name}"

                # Warmup queries (untimed)
                for w_qid in qids[:WARMUP_QUERIES]:
                    _ = ret.retrieve(queries[w_qid], top_k=TOP_K)

                per_query_records = []
                recalls, precisions, hit_rates, mrrs, latencies = [], [], [], [], []

                for qid in qids:
                    q_text = queries[qid]
                    rel_doc_ids = list(qrels[qid].keys())

                    t0 = time.perf_counter()
                    retrieved_chunks = ret.retrieve(q_text, top_k=TOP_K)
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    # Unique document IDs preserving rank order (exact match to evaluation/evaluator.py)
                    retrieved_doc_ids = []
                    seen = set()
                    for ch in retrieved_chunks:
                        if ch.document_id not in seen:
                            retrieved_doc_ids.append(ch.document_id)
                            seen.add(ch.document_id)

                    r_score = recall_at_k(retrieved_doc_ids, rel_doc_ids, TOP_K)
                    p_score = precision_at_k(retrieved_doc_ids, rel_doc_ids, TOP_K)
                    h_score = hit_rate_at_k(retrieved_doc_ids, rel_doc_ids, TOP_K)
                    m_score = mean_reciprocal_rank(retrieved_doc_ids, rel_doc_ids)

                    recalls.append(r_score)
                    precisions.append(p_score)
                    hit_rates.append(h_score)
                    mrrs.append(m_score)
                    latencies.append(lat_ms)

                    per_query_records.append(
                        {
                            "query_id": qid,
                            "query": q_text,
                            "relevant_doc_ids": rel_doc_ids,
                            "retrieved_doc_ids": retrieved_doc_ids,
                            "retrieved_contexts": [ch.text for ch in retrieved_chunks],
                            "recall": r_score,
                            "precision": p_score,
                            "hit_rate": h_score,
                            "mrr": m_score,
                            "latency_ms": lat_ms,
                        }
                    )

                run_entry = {
                    "experiment": exp_name,
                    "dataset": dataset_name,
                    "chunker_key": chunker_name,
                    "chunker": CHUNKER_CLASS_LABELS[chunker_name],
                    "retriever": retriever_name,
                    "top_k": TOP_K,
                    "num_documents": len(documents),
                    "num_chunks": len(chunks),
                    "num_queries": len(qids),
                    "index_time_s": index_time_s,
                    "recall": float(np.mean(recalls)),
                    "recall_sd": float(np.std(recalls, ddof=1)) if len(recalls) > 1 else 0.0,
                    "precision": float(np.mean(precisions)),
                    "precision_sd": float(np.std(precisions, ddof=1)) if len(precisions) > 1 else 0.0,
                    "hit_rate": float(np.mean(hit_rates)),
                    "hit_rate_sd": float(np.std(hit_rates, ddof=1)) if len(hit_rates) > 1 else 0.0,
                    "mrr": float(np.mean(mrrs)),
                    "mrr_sd": float(np.std(mrrs, ddof=1)) if len(mrrs) > 1 else 0.0,
                    "latency_mean_ms": float(np.mean(latencies)),
                    "latency_median_ms": float(np.median(latencies)),
                    "latency_p95_ms": float(np.percentile(latencies, 95)),
                    "samples": per_query_records,
                }
                all_runs.append(run_entry)
                print(
                    f"    -> {exp_name:32s} | R@5={run_entry['recall']:.3f} "
                    f"P@5={run_entry['precision']:.3f} HR={run_entry['hit_rate']:.3f} "
                    f"MRR={run_entry['mrr']:.3f} Lat={run_entry['latency_mean_ms']:.2f}ms "
                    f"(med {run_entry['latency_median_ms']:.2f}ms)"
                )

            # Free chunker-level memory cleanly
            del dense_ret, bm25_ret, hybrid_ret, chunk_embeddings, chunks, chunk_texts
            gc.collect()

    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_path.with_suffix(".pkl.tmp")
    with tmp_cache.open("wb") as f:
        pickle.dump(all_runs, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_cache.replace(cache_path)

    del embedder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"\n[Phase 1] Completed all {len(all_runs)} retrieval runs in "
        f"{time.perf_counter() - t_phase_start:.1f}s -> {cache_path}"
    )
    return cache_path


# ==============================================================================
# Phase 2: vLLM Generation + RAGAS v0.2 Evaluation
# ==============================================================================

def start_vllm_server(port: int, log_path: Path) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL_ID,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "6144",
        "--gpu-memory-utilization",
        "0.88",
        "--max-num-seqs",
        "32",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--disable-log-requests",
    ]
    print(f"[Phase 2] Launching vLLM server: {' '.join(cmd)}")
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)

    health_url = f"http://127.0.0.1:{port}/health"
    t0 = time.perf_counter()
    last_heartbeat = t0
    while time.perf_counter() - t0 < 600:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"vLLM exited prematurely (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    print(f"[Phase 2] vLLM server ready in {time.perf_counter() - t0:.1f}s!", flush=True)
                    return proc
        except Exception:
            now = time.perf_counter()
            if now - last_heartbeat >= 15.0:
                last_heartbeat = now
                try:
                    lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                    tail_line = lines[-1][:140] if lines else "starting..."
                except Exception:
                    tail_line = "starting..."
                print(f"[Phase 2] Waiting for vLLM ({now - t0:.0f}s)... {tail_line}", flush=True)
            time.sleep(3)

    proc.terminate()
    raise TimeoutError("vLLM server did not become healthy within 600 seconds.")


def format_rag_user_prompt(question: str, contexts: List[str], max_context_chars: int = 10_000) -> str:
    if not contexts:
        ctx_str = "No relevant context retrieved."
    else:
        parts = []
        total = 0
        for i, txt in enumerate(contexts, start=1):
            remaining = max_context_chars - total
            if remaining <= 0:
                break
            piece = txt[:remaining]
            parts.append(f"[Document {i}]\n{piece}")
            total += len(piece)
        ctx_str = "\n\n".join(parts)
    return ANSWER_TEMPLATE.format(context=ctx_str, question=question)


def truncate_contexts_for_ragas(contexts: List[str], max_total_chars: int = 9_000) -> List[str]:
    out = []
    total = 0
    for c in contexts:
        rem = max_total_chars - total
        if rem <= 0:
            break
        piece = c[:rem]
        out.append(piece)
        total += len(piece)
    return out if out else [""]


async def generate_answers_concurrent(
    client,
    samples: List[dict],
    concurrency: int = 24,
) -> List[Tuple[str, float]]:
    sem = asyncio.Semaphore(concurrency)

    async def _one(sample: dict) -> Tuple[str, float]:
        user_prompt = format_rag_user_prompt(sample["query"], sample["retrieved_contexts"])
        async with sem:
            t0 = time.perf_counter()
            resp = await client.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=512,
            )
            dt = time.perf_counter() - t0
            text = (resp.choices[0].message.content or "").strip()
            return text, dt

    return await asyncio.gather(*[_one(s) for s in samples])


def build_ragas_components(port: int):
    from langchain_core.outputs import Generation, LLMResult
    from openai import AsyncOpenAI
    from ragas.embeddings.base import BaseRagasEmbeddings
    from ragas.llms.base import BaseRagasLLM
    from ragas.metrics import AnswerRelevancy, Faithfulness
    from ragas.run_config import RunConfig

    async_client = AsyncOpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="EMPTY",
        timeout=240.0,
        max_retries=3,
    )

    class RagasVLLMLLM(BaseRagasLLM):
        def __init__(self, client: AsyncOpenAI, model_name: str):
            super().__init__()
            self.run_config = RunConfig(timeout=240, max_retries=3, max_wait=30, max_workers=16)
            self.client = client
            self.model_name = model_name

        def generate_text(self, prompt, n: int = 1, temperature: float = 0.0, stop=None, callbacks=None):
            return asyncio.run(
                self.agenerate_text(prompt=prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)
            )

        async def agenerate_text(
            self,
            prompt,
            n: int = 1,
            temperature: float = 0.0,
            stop=None,
            callbacks=None,
        ):
            prompt_str = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
            # vLLM requires temperature > 0 when n > 1
            req_temp = 0.0 if n == 1 else max(float(temperature or 0.0), 0.1)
            kwargs = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt_str}],
                "temperature": req_temp,
                "n": n,
                "max_tokens": 1024,
                "response_format": {"type": "json_object"},
            }
            if stop:
                kwargs["stop"] = stop

            try:
                resp = await self.client.chat.completions.create(**kwargs)
            except Exception:
                kwargs.pop("response_format", None)
                resp = await self.client.chat.completions.create(**kwargs)

            gens = [Generation(text=(c.message.content or "").strip()) for c in resp.choices]
            return LLMResult(generations=[gens])

        def is_finished(self, response: LLMResult) -> bool:
            return True

    class RagasE5Embeddings(BaseRagasEmbeddings):
        def __init__(self, model_name: str = EMBEDDING_MODEL_ID):
            super().__init__()
            self.run_config = RunConfig(timeout=120, max_retries=2)
            # Run on 12-core CPU so 100% of L4 VRAM stays reserved for vLLM
            self.model = SentenceTransformer(model_name, device="cpu")

        def embed_query(self, text: str) -> List[float]:
            v = self.model.encode(f"query: {text}", convert_to_numpy=True, normalize_embeddings=True)
            return v.astype(np.float32).tolist()

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            prefixed = [f"passage: {t}" for t in texts]
            v = self.model.encode(prefixed, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
            return v.astype(np.float32).tolist()

        async def aembed_query(self, text: str) -> List[float]:
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

    ragas_llm = RagasVLLMLLM(async_client, MODEL_ID)
    ragas_emb = RagasE5Embeddings(EMBEDDING_MODEL_ID)

    faithfulness_metric = Faithfulness(llm=ragas_llm)
    answer_relevancy_metric = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb, strictness=3)

    return async_client, faithfulness_metric, answer_relevancy_metric


async def score_ragas_concurrent(
    samples: List[dict],
    answers: List[str],
    faithfulness_metric,
    answer_relevancy_metric,
    concurrency: int = 16,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    from ragas import SingleTurnSample

    sem = asyncio.Semaphore(concurrency)

    async def _score_one(sample: dict, answer: str) -> Tuple[Optional[float], Optional[float]]:
        st_sample = SingleTurnSample(
            user_input=sample["query"],
            response=answer,
            retrieved_contexts=truncate_contexts_for_ragas(sample["retrieved_contexts"]),
        )
        async with sem:
            f_val: Optional[float] = None
            r_val: Optional[float] = None
            for attempt in range(2):
                try:
                    val = await faithfulness_metric.single_turn_ascore(st_sample)
                    if val is not None and not math.isnan(float(val)):
                        f_val = float(val)
                        break
                except Exception:
                    if attempt == 1:
                        f_val = None
            for attempt in range(2):
                try:
                    val = await answer_relevancy_metric.single_turn_ascore(st_sample)
                    if val is not None and not math.isnan(float(val)):
                        r_val = float(val)
                        break
                except Exception:
                    if attempt == 1:
                        r_val = None
            return f_val, r_val

    pairs = await asyncio.gather(*[_score_one(s, a) for s, a in zip(samples, answers)])
    return [p[0] for p in pairs], [p[1] for p in pairs]


def init_output_csvs(results_dir: Path) -> Tuple[Path, Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    main_csv = results_dir / "experiment_results_colab.csv"
    stats_csv = results_dir / "experiment_stats_colab.csv"
    per_query_jsonl = results_dir / "per_query_colab.jsonl"

    if not main_csv.exists():
        with main_csv.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    "Timestamp",
                    "Experiment",
                    "Dataset",
                    "Chunker",
                    "Retriever",
                    "TopK",
                    "Queries",
                    "Recall",
                    "Precision",
                    "HitRate",
                    "MRR",
                    "Latency(ms)",
                    "Faithfulness",
                    "AnswerRelevancy",
                ]
            )

    if not stats_csv.exists():
        with stats_csv.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    "Timestamp",
                    "Experiment",
                    "Dataset",
                    "Chunker",
                    "Retriever",
                    "Documents",
                    "Chunks",
                    "Queries",
                    "Recall",
                    "Recall_SD",
                    "Precision",
                    "Precision_SD",
                    "HitRate",
                    "HitRate_SD",
                    "MRR",
                    "MRR_SD",
                    "Latency_Mean_ms",
                    "Latency_Median_ms",
                    "Latency_P95_ms",
                    "Faithfulness",
                    "Faithfulness_SD",
                    "Faithfulness_Valid",
                    "AnswerRelevancy",
                    "AnswerRelevancy_SD",
                    "AnswerRelevancy_Valid",
                    "AbstentionRate",
                    "IndexTime_s",
                    "GenTime_s",
                    "RagasTime_s",
                ]
            )
    return main_csv, stats_csv, per_query_jsonl


def load_completed_experiments(main_csv: Path) -> set[str]:
    completed = set()
    if not main_csv.exists():
        return completed
    with main_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Experiment"):
                completed.add(row["Experiment"])
    return completed


async def run_phase2_async(cache_path: Path, results_dir: Path, port: int, gen_concurrency: int, ragas_concurrency: int):
    with cache_path.open("rb") as f:
        all_runs: List[dict] = pickle.load(f)

    main_csv, stats_csv, per_query_jsonl = init_output_csvs(results_dir)
    completed = load_completed_experiments(main_csv)
    print(f"[Phase 2] Loaded {len(all_runs)} runs; {len(completed)} already completed.")

    async_client, faithfulness_metric, answer_relevancy_metric = build_ragas_components(port)

    t_all = time.perf_counter()
    done_count = len(completed)

    for idx, run in enumerate(all_runs, start=1):
        exp = run["experiment"]
        if exp in completed:
            print(f"[{idx:02d}/{len(all_runs)}] Skipping already completed: {exp}")
            continue

        samples = run["samples"]
        print(f"\n[{idx:02d}/{len(all_runs)}] Running Generation + RAGAS: {exp} ({len(samples)} queries)...")

        # Step A: Concurrent Answer Generation
        t_gen0 = time.perf_counter()
        gen_outputs = await generate_answers_concurrent(async_client, samples, concurrency=gen_concurrency)
        gen_time_s = time.perf_counter() - t_gen0
        answers = [ans for ans, _ in gen_outputs]
        gen_times = [dt for _, dt in gen_outputs]
        abstained_flags = [ABSTENTION_MARKER in ans.lower() for ans in answers]
        abstention_rate = float(np.mean(abstained_flags))

        # Step B: Concurrent RAGAS Faithfulness + AnswerRelevancy
        t_rag0 = time.perf_counter()
        f_scores, r_scores = await score_ragas_concurrent(
            samples=samples,
            answers=answers,
            faithfulness_metric=faithfulness_metric,
            answer_relevancy_metric=answer_relevancy_metric,
            concurrency=ragas_concurrency,
        )
        ragas_time_s = time.perf_counter() - t_rag0

        valid_f = [v for v in f_scores if v is not None]
        valid_r = [v for v in r_scores if v is not None]

        faith_mean = float(np.mean(valid_f)) if valid_f else 0.0
        faith_sd = float(np.std(valid_f, ddof=1)) if len(valid_f) > 1 else 0.0
        rel_mean = float(np.mean(valid_r)) if valid_r else 0.0
        rel_sd = float(np.std(valid_r, ddof=1)) if len(valid_r) > 1 else 0.0

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Checkpoint main CSV (exact 14-column schema)
        with main_csv.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    ts,
                    exp,
                    run["dataset"],
                    run["chunker"],
                    run["retriever"],
                    run["top_k"],
                    run["num_queries"],
                    run["recall"],
                    run["precision"],
                    run["hit_rate"],
                    run["mrr"],
                    run["latency_mean_ms"],
                    faith_mean,
                    rel_mean,
                ]
            )

        # Checkpoint detailed stats CSV
        with stats_csv.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    ts,
                    exp,
                    run["dataset"],
                    run["chunker"],
                    run["retriever"],
                    run["num_documents"],
                    run["num_chunks"],
                    run["num_queries"],
                    run["recall"],
                    run["recall_sd"],
                    run["precision"],
                    run["precision_sd"],
                    run["hit_rate"],
                    run["hit_rate_sd"],
                    run["mrr"],
                    run["mrr_sd"],
                    run["latency_mean_ms"],
                    run["latency_median_ms"],
                    run["latency_p95_ms"],
                    faith_mean,
                    faith_sd,
                    len(valid_f),
                    rel_mean,
                    rel_sd,
                    len(valid_r),
                    abstention_rate,
                    run["index_time_s"],
                    gen_time_s,
                    ragas_time_s,
                ]
            )

        # Append per-query records (for paired statistical tests)
        with per_query_jsonl.open("a", encoding="utf-8") as f:
            for s, ans, gt, abst, fs, rs in zip(samples, answers, gen_times, abstained_flags, f_scores, r_scores):
                rec = {
                    "experiment": exp,
                    "dataset": run["dataset"],
                    "chunker": run["chunker"],
                    "retriever": run["retriever"],
                    "query_id": s["query_id"],
                    "recall": s["recall"],
                    "precision": s["precision"],
                    "hit_rate": s["hit_rate"],
                    "mrr": s["mrr"],
                    "latency_ms": s["latency_ms"],
                    "gen_time_s": gt,
                    "abstained": abst,
                    "faithfulness": fs,
                    "answer_relevancy": rs,
                    "answer_len_chars": len(ans),
                }
                f.write(json.dumps(rec) + "\n")

        done_count += 1
        elapsed_min = (time.perf_counter() - t_all) / 60.0
        print(
            f"  CHECKPOINT {done_count:02d}/{len(all_runs)} | {exp} | "
            f"Faith={faith_mean:.4f} ({len(valid_f)}/{len(samples)}) "
            f"Rel={rel_mean:.4f} ({len(valid_r)}/{len(samples)}) "
            f"Abst={abstention_rate:.2%} | gen={gen_time_s:.1f}s ragas={ragas_time_s:.1f}s "
            f"| elapsed={elapsed_min:.1f}m"
        )

    # Compress per-query jsonl for fast download
    gz_path = results_dir / "per_query_colab.jsonl.gz"
    with per_query_jsonl.open("rb") as f_in, gzip.open(gz_path, "wb") as f_out:
        f_out.write(f_in.read())
    print(f"\n[Phase 2] ALL {len(all_runs)} EXPERIMENTS COMPLETE! Compressed per-query log -> {gz_path}")


def run_phase2(cache_path: Path, results_dir: Path, work_dir: Path, port: int, gen_concurrency: int, ragas_concurrency: int):
    vllm_log = work_dir / "vllm_server.log"
    vllm_proc = start_vllm_server(port=port, log_path=vllm_log)
    try:
        asyncio.run(
            run_phase2_async(
                cache_path=cache_path,
                results_dir=results_dir,
                port=port,
                gen_concurrency=gen_concurrency,
                ragas_concurrency=ragas_concurrency,
            )
        )
    finally:
        print("[Phase 2] Shutting down vLLM server...")
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Colab L4 GPU RAG Benchmark Runner")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to extracted beir_colab directory")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/work"), help="Scratch directory for caches/logs")
    parser.add_argument("--results-dir", type=Path, default=Path("/content/work/results"), help="Output results directory")
    parser.add_argument("--phase", choices=["all", "retrieval", "generation"], default="all")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gen-concurrency", type=int, default=24)
    parser.add_argument("--ragas-concurrency", type=int, default=16)
    args = parser.parse_args()

    cache_path = args.work_dir / "phase1_retrieval_cache.pkl"

    if args.phase in ("all", "retrieval"):
        cache_path = run_phase1_retrieval(args.data_dir, args.work_dir)

    if args.phase in ("all", "generation"):
        if not cache_path.exists():
            raise FileNotFoundError(f"Missing Phase 1 cache: {cache_path}")
        run_phase2(
            cache_path=cache_path,
            results_dir=args.results_dir,
            work_dir=args.work_dir,
            port=args.port,
            gen_concurrency=args.gen_concurrency,
            ragas_concurrency=args.ragas_concurrency,
        )


if __name__ == "__main__":
    main()
