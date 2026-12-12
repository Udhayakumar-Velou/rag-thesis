#!/usr/bin/env python3
"""
Prepare a deterministic, query-first sampled BEIR dataset bundle for Colab GPU benchmarking.

Guarantees 100% gold-document coverage (including both hops for every HotpotQA query)
while preserving realistic large-scale distractor pools:
  - SciFact  : full corpus (5,183 docs) + 100 test queries
  - NQ       : 10,000 docs (all gold docs + seeded distractors) + 100 test queries
  - HotpotQA : 10,000 docs (all gold multi-hop docs + seeded distractors) + 100 test queries

Output tarball is written under data/datasets/ (gitignored) for fast upload via `colab upload`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


DEFAULT_SPECS = {
    "scifact": {"max_docs": None, "max_queries": 100, "min_qrels": 1},
    "nq": {"max_docs": 10_000, "max_queries": 100, "min_qrels": 1},
    "hotpotqa": {"max_docs": 10_000, "max_queries": 100, "min_qrels": 2},
}


def load_qrels(qrels_path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header and header[0].lower() != "query-id":
            # Not a header row; process it
            qid, cid, score = header[0], header[1], int(header[2])
            if score > 0:
                qrels.setdefault(qid, {})[cid] = score
        for row in reader:
            if len(row) < 3:
                continue
            qid, cid, score = row[0], row[1], int(row[2])
            if score > 0:
                qrels.setdefault(qid, {})[cid] = score
    return qrels


def load_queries(queries_path: Path) -> Dict[str, dict]:
    queries: Dict[str, dict] = {}
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qid = str(obj["_id"])
            queries[qid] = obj
    return queries


def sample_dataset(
    name: str,
    src_dir: Path,
    dst_dir: Path,
    max_docs: Optional[int],
    max_queries: int,
    min_qrels: int,
    seed: int,
) -> dict:
    print(f"\n[{name}] Loading qrels & queries from {src_dir}...")
    qrels = load_qrels(src_dir / "qrels" / "test.tsv")
    queries = load_queries(src_dir / "queries.jsonl")

    valid_qids = sorted(
        qid
        for qid, rel in qrels.items()
        if qid in queries and len(rel) >= min_qrels
    )
    rng = random.Random(seed)
    rng.shuffle(valid_qids)
    selected_qids = valid_qids[:max_queries]

    selected_qrels = {qid: qrels[qid] for qid in selected_qids}
    gold_doc_ids: Set[str] = {
        doc_id for rel in selected_qrels.values() for doc_id in rel.keys()
    }
    print(
        f"[{name}] Selected {len(selected_qids)} queries covering "
        f"{len(gold_doc_ids)} unique gold documents."
    )

    corpus_path = src_dir / "corpus.jsonl"
    gold_docs: List[str] = []
    found_gold_ids: Set[str] = set()
    distractor_reservoir: List[str] = []
    distractor_target = (
        None if max_docs is None else max(0, max_docs - len(gold_doc_ids))
    )
    distractor_seen = 0
    total_corpus_docs = 0

    with corpus_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            total_corpus_docs += 1
            obj = json.loads(line)
            doc_id = str(obj["_id"])

            if doc_id in gold_doc_ids:
                gold_docs.append(line)
                found_gold_ids.add(doc_id)
            else:
                if distractor_target is None:
                    distractor_reservoir.append(line)
                elif distractor_target > 0:
                    distractor_seen += 1
                    if len(distractor_reservoir) < distractor_target:
                        distractor_reservoir.append(line)
                    else:
                        j = rng.randint(0, distractor_seen - 1)
                        if j < distractor_target:
                            distractor_reservoir[j] = line

    missing_gold = gold_doc_ids - found_gold_ids
    if missing_gold:
        raise RuntimeError(
            f"[{name}] Missing {len(missing_gold)} gold documents in corpus: "
            f"{list(missing_gold)[:5]}"
        )

    all_lines = gold_docs + distractor_reservoir
    rng.shuffle(all_lines)

    # Write BEIR-compatible directory
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "qrels").mkdir(parents=True, exist_ok=True)

    with (dst_dir / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for line in all_lines:
            f.write(line + "\n")

    with (dst_dir / "queries.jsonl").open("w", encoding="utf-8") as f:
        for qid in selected_qids:
            f.write(json.dumps(queries[qid], ensure_ascii=False) + "\n")

    with (dst_dir / "qrels" / "test.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["query-id", "corpus-id", "score"])
        for qid in selected_qids:
            for doc_id, score in selected_qrels[qid].items():
                writer.writerow([qid, doc_id, score])

    total_qrel_pairs = sum(len(rel) for rel in selected_qrels.values())
    stats = {
        "dataset": name,
        "source_corpus_docs": total_corpus_docs,
        "bundled_docs": len(all_lines),
        "full_corpus": max_docs is None,
        "queries": len(selected_qids),
        "unique_gold_docs": len(gold_doc_ids),
        "gold_qrel_pairs": total_qrel_pairs,
        "gold_coverage": 1.0,
        "seed": seed,
    }
    print(
        f"[{name}] Wrote {stats['bundled_docs']:,} / {total_corpus_docs:,} docs, "
        f"{stats['queries']} queries, {total_qrel_pairs} qrel pairs (100% gold coverage)."
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build seeded BEIR bundle for Colab.")
    parser.add_argument(
        "--beir-dir",
        type=Path,
        default=Path("data/datasets/beir"),
        help="Path to local BEIR datasets directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/datasets/colab_beir_bundle.tar.gz"),
        help="Output .tar.gz path (under gitignored data/datasets/).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--queries",
        type=int,
        default=100,
        help="Number of test queries per dataset.",
    )
    parser.add_argument(
        "--max-docs-large",
        type=int,
        default=10_000,
        help="Document pool size for NQ and HotpotQA (SciFact always uses full corpus).",
    )
    args = parser.parse_args()

    specs = {
        "scifact": {"max_docs": None, "max_queries": args.queries, "min_qrels": 1},
        "nq": {"max_docs": args.max_docs_large, "max_queries": args.queries, "min_qrels": 1},
        "hotpotqa": {"max_docs": args.max_docs_large, "max_queries": args.queries, "min_qrels": 2},
    }

    with tempfile.TemporaryDirectory(prefix="beir_bundle_") as tmp:
        bundle_root = Path(tmp) / "beir_colab"
        bundle_root.mkdir(parents=True, exist_ok=True)

        manifest = {"seed": args.seed, "datasets": {}}
        for name, cfg in specs.items():
            src = args.beir_dir / name
            if not src.exists():
                raise FileNotFoundError(f"Missing BEIR dataset directory: {src}")
            stats = sample_dataset(
                name=name,
                src_dir=src,
                dst_dir=bundle_root / name,
                max_docs=cfg["max_docs"],
                max_queries=cfg["max_queries"],
                min_qrels=cfg["min_qrels"],
                seed=args.seed,
            )
            manifest["datasets"][name] = stats

        with (bundle_root / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(f"\nCompressing bundle to {args.output}...")
        with tarfile.open(args.output, "w:gz", compresslevel=6) as tar:
            tar.add(bundle_root, arcname="beir_colab")

    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Done! Bundle ready: {args.output} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
