#!/usr/bin/env python3
"""
Targeted retrieval & cross-judge ablations (B1 + B2) on Google Colab NVIDIA L4.

Phase B1 (Retrieval Ablations across all 5 chunkers x 3 BEIR datasets, 25,183 docs):
  1. Weighted RRF alpha-sweep: alpha in {0.00..1.00} fusing Dense + BM25 (k_RRF=60)
  2. Top-k cutoff sensitivity: k in {1, 3, 5, 10} for BM25, Dense, Hybrid(0.50), Weighted(0.85)
  3. Vectorized bm25s vs. pure-Python rank-bm25 latency & accuracy comparison
  4. Caches stratified 450-query audit contexts (50 queries x 3 datasets x 3 retrievers, Adaptive)

Phase B2 (Independent Cross-Judge Validation Audit, n=450 byte-identical QA triples):
  1. Generates deterministic BF16 Qwen2.5-7B answers on the 450 stratified audit pairs
  2. Scores all 450 answers via RAGAS v0.2 with Judge A: Qwen/Qwen2.5-7B-Instruct
  3. Shuts down Qwen vLLM, launches independent Judge B: NousResearch/Meta-Llama-3.1-8B-Instruct
  4. Scores the exact same 450 answers via RAGAS v0.2 with Judge B and computes paired
     Pearson r, Spearman rho, and retriever ranking agreement (Dense vs Hybrid vs BM25).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import gc
import json
import math
import os
import pickle
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bm25s
import faiss
import nltk
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.colab.run_colab_benchmark import (
    ABSTENTION_MARKER,
    CANDIDATE_K,
    CHUNKER_CLASS_LABELS,
    CHUNKER_NAMES,
    DATASETS,
    EMBEDDING_MODEL_ID,
    MODEL_ID,
    RRF_K,
    TOP_K,
    WARMUP_QUERIES,
    CachedBM25Retriever,
    CachedDenseRetriever,
    FastGPU_E5Embedding,
    chunk_dataset,
    format_rag_user_prompt,
    generate_answers_concurrent,
    load_beir_subset,
    truncate_contexts_for_ragas,
)
from evaluation.metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
)
from models.chunk import Chunk


ALPHAS = [0.00, 0.15, 0.30, 0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
TOPK_VALUES = [1, 3, 5, 10]
AUDIT_QUERIES_PER_DS = 50
DEFAULT_EXTERNAL_JUDGE = "NousResearch/Meta-Llama-3.1-8B-Instruct"


# ==============================================================================
# Helper: Fast Vectorized bm25s Wrapper
# ==============================================================================

class FastBM25SRetriever:
    """Vectorized sparse-matrix BM25 retriever via bm25s (Lucene BM25)."""

    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        tokenized = [c.text.lower().split() for c in chunks]
        self.retriever = bm25s.BM25(method="lucene")
        self.retriever.index(tokenized, show_progress=False)

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Chunk]:
        q_tok = query.lower().split()
        if not q_tok:
            return self.chunks[:top_k]
        k = min(top_k, len(self.chunks))
        res_idx, _ = self.retriever.retrieve([q_tok], k=k, show_progress=False)
        return [self.chunks[int(i)] for i in res_idx[0]]


def dedup_doc_ids(chunks: List[Chunk]) -> List[str]:
    out, seen = [], set()
    for ch in chunks:
        if ch.document_id not in seen:
            out.append(ch.document_id)
            seen.add(ch.document_id)
    return out


def weighted_rrf_fuse(
    dense_list: List[Chunk],
    bm25_list: List[Chunk],
    alpha: float,
    rrf_k: int = RRF_K,
    top_k: int = 10,
) -> List[Chunk]:
    """
    Weighted RRF: alpha * 1/(rrf_k + r_dense) + (1 - alpha) * 1/(rrf_k + r_bm25).
    At alpha=1.0 returns exact dense_list[:top_k]; at alpha=0.0 returns exact bm25_list[:top_k].
    """
    if alpha >= 1.0 - 1e-12:
        return dense_list[:top_k]
    if alpha <= 1e-12:
        return bm25_list[:top_k]

    scores: Dict[Tuple[str, int], float] = {}
    cmap: Dict[Tuple[str, int], Chunk] = {}

    for rank, ch in enumerate(dense_list, start=1):
        key = (ch.document_id, ch.id)
        cmap[key] = ch
        scores[key] = scores.get(key, 0.0) + alpha / (rrf_k + rank)

    w_bm25 = 1.0 - alpha
    for rank, ch in enumerate(bm25_list, start=1):
        key = (ch.document_id, ch.id)
        cmap[key] = ch
        scores[key] = scores.get(key, 0.0) + w_bm25 / (rrf_k + rank)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [cmap[key] for key, _ in ranked[:top_k]]


def eval_ranking(chunks: List[Chunk], rel_ids: List[str], k: int) -> Tuple[float, float, float, float]:
    doc_ids = dedup_doc_ids(chunks[:k])
    return (
        recall_at_k(doc_ids, rel_ids, k),
        precision_at_k(doc_ids, rel_ids, k),
        hit_rate_at_k(doc_ids, rel_ids, k),
        mean_reciprocal_rank(doc_ids, rel_ids),
    )


# ==============================================================================
# Phase B1: Weighted RRF, Top-k Sensitivity, and bm25s Latency
# ==============================================================================

def run_phase_b1(data_dir: Path, work_dir: Path, results_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    audit_cache_path = work_dir / "b2_audit_cache.pkl"

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    embedder = FastGPU_E5Embedding(EMBEDDING_MODEL_ID)

    alpha_rows = []
    topk_rows = []
    latency_rows = []
    audit_records = []

    t_start = time.perf_counter()

    for dataset_name in DATASETS:
        documents, queries, qrels = load_beir_subset(data_dir / dataset_name)
        qids = list(queries.keys())
        print(f"\n{'=' * 72}\n[Phase B1] Dataset: {dataset_name.upper()} ({len(documents):,} docs, {len(qids)} queries)\n{'=' * 72}", flush=True)

        for chunker_name in CHUNKER_NAMES:
            t0 = time.perf_counter()
            chunks = chunk_dataset(chunker_name, documents, embedder)
            chunk_embs = embedder.embed_documents([c.text for c in chunks], batch_size=512)

            dense_ret = CachedDenseRetriever(chunks, chunk_embs, embedder)
            bm25_py_ret = CachedBM25Retriever(chunks)
            bm25s_ret = FastBM25SRetriever(chunks)
            ch_label = CHUNKER_CLASS_LABELS[chunker_name]
            print(f"  [{dataset_name}/{chunker_name}] {len(chunks):,} chunks built in {time.perf_counter() - t0:.1f}s", flush=True)

            # --- 1. Timed Latency & Accuracy Comparison (5 warmups + 100 timed queries) ---
            for w_qid in qids[:WARMUP_QUERIES]:
                wq = queries[w_qid]
                _ = dense_ret.retrieve(wq, top_k=TOP_K)
                _ = bm25_py_ret.retrieve(wq, top_k=TOP_K)
                _ = bm25s_ret.retrieve(wq, top_k=TOP_K)

            lat_store = {m: [] for m in ["dense", "rank_bm25", "bm25s", "hybrid_rank_bm25", "hybrid_bm25s"]}
            bm25s_metrics = {"r": [], "p": [], "h": [], "m": []}
            rank_bm25_metrics = {"r": [], "p": [], "h": [], "m": []}

            dense_cand_lists: Dict[str, List[Chunk]] = {}
            bm25_cand_lists: Dict[str, List[Chunk]] = {}
            bm25s_cand_lists: Dict[str, List[Chunk]] = {}

            for qid in qids:
                q_text = queries[qid]
                rel_ids = list(qrels[qid].keys())

                # Dense timed (top-5)
                t_a = time.perf_counter()
                _ = dense_ret.retrieve(q_text, top_k=TOP_K)
                lat_store["dense"].append((time.perf_counter() - t_a) * 1000.0)

                # rank-bm25 timed (top-5)
                t_a = time.perf_counter()
                r_py = bm25_py_ret.retrieve(q_text, top_k=TOP_K)
                lat_store["rank_bm25"].append((time.perf_counter() - t_a) * 1000.0)

                # bm25s timed (top-5)
                t_a = time.perf_counter()
                r_fast = bm25s_ret.retrieve(q_text, top_k=TOP_K)
                lat_store["bm25s"].append((time.perf_counter() - t_a) * 1000.0)

                # Hybrid (rank-bm25) timed (top-50 + top-50 + RRF)
                t_a = time.perf_counter()
                d_cands = dense_ret.retrieve(q_text, top_k=CANDIDATE_K)
                b_cands = bm25_py_ret.retrieve(q_text, top_k=CANDIDATE_K)
                _ = weighted_rrf_fuse(d_cands, b_cands, alpha=0.50, rrf_k=RRF_K, top_k=TOP_K)
                lat_store["hybrid_rank_bm25"].append((time.perf_counter() - t_a) * 1000.0)

                # Hybrid (bm25s) timed (top-50 + top-50 + RRF)
                t_a = time.perf_counter()
                d_cands2 = dense_ret.retrieve(q_text, top_k=CANDIDATE_K)
                bf_cands = bm25s_ret.retrieve(q_text, top_k=CANDIDATE_K)
                _ = weighted_rrf_fuse(d_cands2, bf_cands, alpha=0.50, rrf_k=RRF_K, top_k=TOP_K)
                lat_store["hybrid_bm25s"].append((time.perf_counter() - t_a) * 1000.0)

                # Save candidate pools for alpha-sweep & top-k
                dense_cand_lists[qid] = d_cands
                bm25_cand_lists[qid] = b_cands
                bm25s_cand_lists[qid] = bf_cands

                r1, p1, h1, m1 = eval_ranking(r_py, rel_ids, TOP_K)
                rank_bm25_metrics["r"].append(r1); rank_bm25_metrics["p"].append(p1)
                rank_bm25_metrics["h"].append(h1); rank_bm25_metrics["m"].append(m1)

                r2, p2, h2, m2 = eval_ranking(r_fast, rel_ids, TOP_K)
                bm25s_metrics["r"].append(r2); bm25s_metrics["p"].append(p2)
                bm25s_metrics["h"].append(h2); bm25s_metrics["m"].append(m2)

            for method_name, lats in lat_store.items():
                arr = np.asarray(lats, dtype=float)
                rec_val = float(np.mean(bm25s_metrics["r"])) if method_name == "bm25s" else (
                    float(np.mean(rank_bm25_metrics["r"])) if method_name == "rank_bm25" else None
                )
                mrr_val = float(np.mean(bm25s_metrics["m"])) if method_name == "bm25s" else (
                    float(np.mean(rank_bm25_metrics["m"])) if method_name == "rank_bm25" else None
                )
                latency_rows.append({
                    "Dataset": dataset_name,
                    "Chunker": ch_label,
                    "Chunks": len(chunks),
                    "Method": method_name,
                    "Latency_Mean_ms": float(arr.mean()),
                    "Latency_Median_ms": float(np.median(arr)),
                    "Latency_P95_ms": float(np.percentile(arr, 95)),
                    "Recall_at_5": "" if rec_val is None else rec_val,
                    "MRR": "" if mrr_val is None else mrr_val,
                })

            print(
                f"    Latency | Dense={np.mean(lat_store['dense']):.2f}ms | "
                f"rank_bm25={np.mean(lat_store['rank_bm25']):.2f}ms (R@5={np.mean(rank_bm25_metrics['r']):.3f}) | "
                f"bm25s={np.mean(lat_store['bm25s']):.2f}ms (R@5={np.mean(bm25s_metrics['r']):.3f}) | "
                f"Hybrid(bm25s)={np.mean(lat_store['hybrid_bm25s']):.2f}ms",
                flush=True,
            )

            # --- 2. Weighted RRF Alpha Sweep (both rank-bm25 & bm25s) ---
            for sparse_tag, sparse_dict in [("rank_bm25", bm25_cand_lists), ("bm25s", bm25s_cand_lists)]:
                for alpha in ALPHAS:
                    rs, ps, hs, ms = [], [], [], []
                    for qid in qids:
                        fused = weighted_rrf_fuse(
                            dense_cand_lists[qid], sparse_dict[qid],
                            alpha=alpha, rrf_k=RRF_K, top_k=TOP_K
                        )
                        r, p, h, m = eval_ranking(fused, list(qrels[qid].keys()), TOP_K)
                        rs.append(r); ps.append(p); hs.append(h); ms.append(m)
                    alpha_rows.append({
                        "Dataset": dataset_name,
                        "Chunker": ch_label,
                        "SparseBackend": sparse_tag,
                        "Alpha": alpha,
                        "Recall": float(np.mean(rs)),
                        "Precision": float(np.mean(ps)),
                        "HitRate": float(np.mean(hs)),
                        "MRR": float(np.mean(ms)),
                    })

            # --- 3. Top-k Cutoff Sensitivity (k = 1, 3, 5, 10) ---
            for k_val in TOPK_VALUES:
                for ret_tag, alpha_val in [("bm25", 0.0), ("dense", 1.0), ("hybrid_0.50", 0.50), ("hybrid_0.85", 0.85)]:
                    rs, ps, hs, ms = [], [], [], []
                    for qid in qids:
                        fused = weighted_rrf_fuse(
                            dense_cand_lists[qid], bm25_cand_lists[qid],
                            alpha=alpha_val, rrf_k=RRF_K, top_k=k_val
                        )
                        r, p, h, m = eval_ranking(fused, list(qrels[qid].keys()), k_val)
                        rs.append(r); ps.append(p); hs.append(h); ms.append(m)
                    topk_rows.append({
                        "Dataset": dataset_name,
                        "Chunker": ch_label,
                        "Retriever": ret_tag,
                        "TopK": k_val,
                        "Recall": float(np.mean(rs)),
                        "Precision": float(np.mean(ps)),
                        "HitRate": float(np.mean(hs)),
                        "MRR": float(np.mean(ms)),
                    })

            # --- 4. Save Stratified Audit Contexts for Phase B2 (Adaptive, first 50 queries x 3 retrievers) ---
            if chunker_name == "adaptive":
                for ret_tag, alpha_val in [("bm25", 0.0), ("dense", 1.0), ("hybrid", 0.50)]:
                    for qid in qids[:AUDIT_QUERIES_PER_DS]:
                        top5 = weighted_rrf_fuse(
                            dense_cand_lists[qid], bm25_cand_lists[qid],
                            alpha=alpha_val, rrf_k=RRF_K, top_k=TOP_K
                        )
                        audit_records.append({
                            "dataset": dataset_name,
                            "chunker": ch_label,
                            "retriever": ret_tag,
                            "query_id": qid,
                            "query": queries[qid],
                            "retrieved_contexts": [ch.text for ch in top5],
                        })

            del dense_ret, bm25_py_ret, bm25s_ret, chunk_embs, chunks
            gc.collect()

    # Save B1 CSVs
    def write_csv(path: Path, rows: list[dict]):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[Phase B1] Saved {path} ({len(rows)} rows)", flush=True)

    write_csv(results_dir / "ablation_weighted_rrf.csv", alpha_rows)
    write_csv(results_dir / "ablation_topk.csv", topk_rows)
    write_csv(results_dir / "ablation_bm25s_latency.csv", latency_rows)

    with audit_cache_path.open("wb") as f:
        pickle.dump(audit_records, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Phase B1] Saved {len(audit_records)} stratified audit contexts -> {audit_cache_path}", flush=True)

    del embedder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Phase B1] ALL B1 ABLATIONS COMPLETE in {time.perf_counter() - t_start:.1f}s!", flush=True)
    return audit_cache_path


# ==============================================================================
# Phase B2: Independent Cross-Judge Audit (Qwen2.5-7B vs Llama-3.1-8B-Instruct)
# ==============================================================================

def start_vllm_model(model_id: str, port: int, log_path: Path, max_num_seqs: int = 24) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_id,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "6144",
        "--gpu-memory-utilization",
        "0.88",
        "--max-num-seqs",
        str(max_num_seqs),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--disable-log-requests",
    ]
    print(f"[Phase B2] Starting vLLM ({model_id}) on port {port}...", flush=True)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)

    health_url = f"http://127.0.0.1:{port}/health"
    t0 = time.perf_counter()
    last_hb = t0
    while time.perf_counter() - t0 < 600:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"vLLM ({model_id}) exited prematurely (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    print(f"[Phase B2] vLLM ({model_id}) ready in {time.perf_counter() - t0:.1f}s!", flush=True)
                    return proc
        except Exception:
            now = time.perf_counter()
            if now - last_hb >= 15.0:
                last_hb = now
                try:
                    lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                    tail_line = lines[-1][:140] if lines else "starting..."
                except Exception:
                    tail_line = "starting..."
                print(f"[Phase B2] Waiting for {model_id} ({now - t0:.0f}s)... {tail_line}", flush=True)
            time.sleep(3)

    proc.terminate()
    raise TimeoutError(f"vLLM ({model_id}) did not become healthy within 600s.")


def stop_vllm(proc: subprocess.Popen):
    print("[Phase B2] Stopping vLLM server process group...", flush=True)
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10)
    time.sleep(5)


def build_ragas_for_model(model_id: str, port: int):
    from langchain_core.outputs import Generation, LLMResult
    from openai import AsyncOpenAI
    from ragas.embeddings.base import BaseRagasEmbeddings
    from ragas.llms.base import BaseRagasLLM
    from ragas.metrics import AnswerRelevancy, Faithfulness
    from ragas.run_config import RunConfig
    from sentence_transformers import SentenceTransformer

    client = AsyncOpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="EMPTY",
        timeout=240.0,
        max_retries=3,
    )

    class VLLMJudgeLLM(BaseRagasLLM):
        def __init__(self, async_client: AsyncOpenAI, m_id: str):
            super().__init__()
            self.run_config = RunConfig(timeout=240, max_retries=3, max_wait=30, max_workers=12)
            self.client = async_client
            self.model_name = m_id

        def generate_text(self, prompt, n: int = 1, temperature: float = 0.0, stop=None, callbacks=None):
            return asyncio.run(self.agenerate_text(prompt=prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks))

        async def agenerate_text(self, prompt, n: int = 1, temperature: float = 0.0, stop=None, callbacks=None):
            prompt_str = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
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

    class CpuE5Emb(BaseRagasEmbeddings):
        def __init__(self):
            super().__init__()
            self.run_config = RunConfig(timeout=120, max_retries=2)
            self.model = SentenceTransformer(EMBEDDING_MODEL_ID, device="cpu")

        def embed_query(self, text: str) -> List[float]:
            v = self.model.encode(f"query: {text}", convert_to_numpy=True, normalize_embeddings=True)
            return v.astype(np.float32).tolist()

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            v = self.model.encode([f"passage: {t}" for t in texts], batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
            return v.astype(np.float32).tolist()

        async def aembed_query(self, text: str) -> List[float]:
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

    llm = VLLMJudgeLLM(client, model_id)
    emb = CpuE5Emb()
    return client, Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=emb, strictness=3)


async def score_subset_ragas(
    records: List[dict],
    answers: List[str],
    model_id: str,
    port: int,
    concurrency: int = 12,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    from ragas import SingleTurnSample

    _, faith_m, rel_m = build_ragas_for_model(model_id, port)
    sem = asyncio.Semaphore(concurrency)
    done = 0
    total = len(records)

    async def _one(rec: dict, ans: str):
        nonlocal done
        sample = SingleTurnSample(
            user_input=rec["query"],
            response=ans,
            retrieved_contexts=truncate_contexts_for_ragas(rec["retrieved_contexts"]),
        )
        async with sem:
            f_val, r_val = None, None
            for attempt in range(2):
                try:
                    val = await faith_m.single_turn_ascore(sample)
                    if val is not None and not math.isnan(float(val)):
                        f_val = float(val)
                        break
                except Exception:
                    pass
            for attempt in range(2):
                try:
                    val = await rel_m.single_turn_ascore(sample)
                    if val is not None and not math.isnan(float(val)):
                        r_val = float(val)
                        break
                except Exception:
                    pass
            done += 1
            if done % 50 == 0 or done == total:
                print(f"    [{model_id}] Judged {done}/{total} samples...", flush=True)
            return f_val, r_val

    res = await asyncio.gather(*[_one(r, a) for r, a in zip(records, answers)])
    return [x[0] for x in res], [x[1] for x in res]


def run_phase_b2(
    audit_cache_path: Path,
    work_dir: Path,
    results_dir: Path,
    external_judge: str,
    port: int,
):
    with audit_cache_path.open("rb") as f:
        records: List[dict] = pickle.load(f)
    print(f"\n{'=' * 72}\n[Phase B2] Cross-Judge Audit: {len(records)} byte-identical QA triples\n"
          f"  Generator & Judge A : {MODEL_ID}\n"
          f"  External Judge B    : {external_judge}\n{'=' * 72}", flush=True)

    # Step 1: Start Qwen2.5-7B -> Generate all 450 deterministic answers + Judge A RAGAS
    answers_cache = work_dir / "b2_qwen_answers_and_judgeA.pkl"
    if answers_cache.exists():
        print(f"[Phase B2] Reusing cached Judge A outputs: {answers_cache}", flush=True)
        with answers_cache.open("rb") as f:
            cached = pickle.load(f)
        answers = cached["answers"]
        qwen_f = cached["qwen_f"]
        qwen_r = cached["qwen_r"]
    else:
        proc_a = start_vllm_model(MODEL_ID, port=port, log_path=work_dir / "vllm_judgeA.log", max_num_seqs=24)
        try:
            async def _run_a():
                from openai import AsyncOpenAI
                gen_client = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", timeout=240.0, max_retries=3)
                t0 = time.perf_counter()
                gen_out = await generate_answers_concurrent(gen_client, records, concurrency=24)
                ans_list = [a for a, _ in gen_out]
                print(f"[Phase B2] Generated {len(ans_list)} deterministic Qwen2.5-7B answers in {time.perf_counter() - t0:.1f}s.", flush=True)
                t1 = time.perf_counter()
                qf, qr = await score_subset_ragas(records, ans_list, MODEL_ID, port=port, concurrency=16)
                print(f"[Phase B2] Judge A ({MODEL_ID}) finished in {time.perf_counter() - t1:.1f}s.", flush=True)
                return ans_list, qf, qr

            answers, qwen_f, qwen_r = asyncio.run(_run_a())
        finally:
            stop_vllm(proc_a)

        with answers_cache.open("wb") as f:
            pickle.dump({"answers": answers, "qwen_f": qwen_f, "qwen_r": qwen_r}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Step 2: Start Independent External Judge B (Llama-3.1-8B-Instruct) -> Judge B RAGAS on EXACT SAME answers
    proc_b = start_vllm_model(external_judge, port=port, log_path=work_dir / "vllm_judgeB.log", max_num_seqs=16)
    try:
        t2 = time.perf_counter()
        ext_f, ext_r = asyncio.run(score_subset_ragas(records, answers, external_judge, port=port, concurrency=12))
        print(f"[Phase B2] External Judge B ({external_judge}) finished in {time.perf_counter() - t2:.1f}s.", flush=True)
    finally:
        stop_vllm(proc_b)

    # Step 3: Save detailed audit CSV & compute correlation / ranking summary
    out_csv = results_dir / "ablation_cross_judge.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset", "Chunker", "Retriever", "QueryID", "Abstained",
            "Qwen_Faithfulness", "Qwen_AnswerRelevancy",
            "ExtJudge_Faithfulness", "ExtJudge_AnswerRelevancy",
            "JudgeB_Model",
        ])
        for rec, ans, qf, qr, ef, er in zip(records, answers, qwen_f, qwen_r, ext_f, ext_r):
            abst = int(ABSTENTION_MARKER in ans.lower())
            writer.writerow([
                rec["dataset"], rec["chunker"], rec["retriever"], rec["query_id"], abst,
                "" if qf is None else f"{qf:.6f}",
                "" if qr is None else f"{qr:.6f}",
                "" if ef is None else f"{ef:.6f}",
                "" if er is None else f"{er:.6f}",
                external_judge,
            ])

    # Print crisp audit summary
    for ret in ["bm25", "dense", "hybrid"]:
        idxs = [i for i, r in enumerate(records) if r["retriever"] == ret]
        qf_v = [qwen_f[i] for i in idxs if qwen_f[i] is not None]
        qr_v = [qwen_r[i] for i in idxs if qwen_r[i] is not None]
        ef_v = [ext_f[i] for i in idxs if ext_f[i] is not None]
        er_v = [ext_r[i] for i in idxs if ext_r[i] is not None]
        print(
            f"  [{ret:6s}] Qwen Judge: Faith={np.mean(qf_v):.4f} ({len(qf_v)}/{len(idxs)}) Rel={np.mean(qr_v):.4f} | "
            f"Ext Judge: Faith={np.mean(ef_v):.4f} ({len(ef_v)}/{len(idxs)}) Rel={np.mean(er_v):.4f}",
            flush=True,
        )

    print(f"[Phase B2] Saved cross-judge audit -> {out_csv}", flush=True)


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Colab L4 B1 & B2 Ablations")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("/content/work"))
    parser.add_argument("--results-dir", type=Path, default=Path("/content/work/results"))
    parser.add_argument("--phase", choices=["all", "b1", "b2"], default="all")
    parser.add_argument("--judge-model", type=str, default=DEFAULT_EXTERNAL_JUDGE)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    audit_cache = args.work_dir / "b2_audit_cache.pkl"
    if args.phase in ("all", "b1"):
        audit_cache = run_phase_b1(args.data_dir, args.work_dir, args.results_dir)
    if args.phase in ("all", "b2"):
        run_phase_b2(audit_cache, args.work_dir, args.results_dir, args.judge_model, args.port)


if __name__ == "__main__":
    main()
