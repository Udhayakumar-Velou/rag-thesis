#!/usr/bin/env bash
# Automated Google Colab L4 launcher for the 45-configuration RAG thesis benchmark.
# Guarantees VM cleanup via `trap` so compute units are never leaked on error/interrupt.

set -euo pipefail

COLAB_BIN="${COLAB_BIN:-/Users/mac/.local/bin/colab}"
SESSION_NAME="${SESSION_NAME:-rag-thesis-l4}"
GPU_TYPE="${GPU_TYPE:-L4}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUNDLE_PATH="${REPO_ROOT}/data/datasets/colab_beir_bundle.tar.gz"
CODE_TAR="/tmp/rag_thesis_code.tar.gz"
RESULTS_LOCAL="${REPO_ROOT}/results/logs"

cleanup() {
    echo ""
    echo "[launcher] Stopping Colab session '${SESSION_NAME}'..."
    "${COLAB_BIN}" stop -s "${SESSION_NAME}" || true
    "${COLAB_BIN}" usage || true
    rm -f "${CODE_TAR}"
}
trap cleanup EXIT

if [[ ! -f "${BUNDLE_PATH}" ]]; then
    echo "[launcher] Building BEIR dataset bundle..."
    python3 "${REPO_ROOT}/experiments/colab/prepare_dataset_bundle.py"
fi

echo "[launcher] Packaging lightweight repo code..."
tar -czf "${CODE_TAR}" \
    -C "${REPO_ROOT}" \
    chunking evaluation llm models retrieval vectorstore experiments/colab

echo "[launcher] Provisioning Colab ${GPU_TYPE} session '${SESSION_NAME}'..."
"${COLAB_BIN}" new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}"

echo "[launcher] Uploading code and dataset bundle..."
"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${CODE_TAR}" /content/rag_thesis_code.tar.gz
"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${BUNDLE_PATH}" /content/colab_beir_bundle.tar.gz

echo "[launcher] Installing isolated Python 3.12 venv and extracting workspace on L4..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" --timeout 0 << 'PYEOF'
import subprocess, sys, shutil

def run(cmd):
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout, flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {cmd}")

run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
run("mkdir -p /content/repo /content/work/results")
run("tar -xzf /content/rag_thesis_code.tar.gz -C /content/repo")
run("tar -xzf /content/colab_beir_bundle.tar.gz -C /content/work")

# Use an isolated Python 3.12 venv so Colab's system Jupyter kernel is never disturbed
if not shutil.which("uv"):
    run(f"{sys.executable} -m pip install -q uv")
run("uv venv --python 3.12 /content/bench_venv")
run("uv pip install --python /content/bench_venv/bin/python vllm faiss-cpu rank-bm25 sentence-transformers nltk 'ragas==0.2.15' 'langchain<0.4' 'langchain-community<0.4' 'langchain-core<0.4' 'langchain-openai<0.4' 'langchain-text-splitters<0.4' openai")
run("/content/bench_venv/bin/python -c \"import torch, vllm, faiss, ragas, sentence_transformers, nltk, rank_bm25, langchain_text_splitters, openai; print('IMPORTS OK | torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'vllm=', vllm.__version__, 'ragas=', ragas.__version__)\"")
PYEOF

echo "[launcher] Running Phase 1 (Retrieval)..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" --timeout 0 << 'PYEOF'
import subprocess
subprocess.run(
    [
        "/content/bench_venv/bin/python", "-u",
        "/content/repo/experiments/colab/run_colab_benchmark.py",
        "--data-dir", "/content/work/beir_colab",
        "--work-dir", "/content/work",
        "--results-dir", "/content/work/results",
        "--phase", "retrieval",
    ],
    check=True,
)
PYEOF

echo "[launcher] Running Phase 2 (vLLM Generation + RAGAS)..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" --timeout 0 << 'PYEOF'
import subprocess
subprocess.run(
    [
        "/content/bench_venv/bin/python", "-u",
        "/content/repo/experiments/colab/run_colab_benchmark.py",
        "--data-dir", "/content/work/beir_colab",
        "--work-dir", "/content/work",
        "--results-dir", "/content/work/results",
        "--phase", "generation",
        "--gen-concurrency", "24",
        "--ragas-concurrency", "16",
    ],
    check=True,
)
PYEOF

echo "[launcher] Downloading results to ${RESULTS_LOCAL}..."
mkdir -p "${RESULTS_LOCAL}"
"${COLAB_BIN}" download -s "${SESSION_NAME}" /content/work/results/experiment_results_colab.csv "${RESULTS_LOCAL}/experiment_results_colab.csv"
"${COLAB_BIN}" download -s "${SESSION_NAME}" /content/work/results/experiment_stats_colab.csv "${RESULTS_LOCAL}/experiment_stats_colab.csv"
"${COLAB_BIN}" download -s "${SESSION_NAME}" /content/work/results/per_query_colab.jsonl.gz "${RESULTS_LOCAL}/per_query_colab.jsonl.gz"

echo "[launcher] Benchmark complete! Results saved under ${RESULTS_LOCAL}."
