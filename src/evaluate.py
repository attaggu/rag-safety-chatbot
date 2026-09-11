from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_PATH = BASE_DIR / "data" / "eval_set.json"

MAX_K = 10
CUTOFFS = [1, 3, 5]


def load_eval_set():
    with open(EVAL_PATH, encoding="utf-8") as f:
        return json.load(f)


def rank_of_expected(retrieved_ids: list[int], expected_id: int) -> int | None:
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id == expected_id:
            return rank
    return None


def run(retrieve_fn, label: str):
    eval_set = load_eval_set()
    ranks = []

    start = time.time()
    for item in eval_set:
        retrieved = retrieve_fn(item["question"], top_k=MAX_K)
        retrieved_ids = [doc["id"] for doc, _, _ in retrieved]
        rank = rank_of_expected(retrieved_ids, item["expected_id"])
        ranks.append(rank)
    elapsed = time.time() - start

    n = len(eval_set)
    print(f"\n=== {label} ===")
    print(f"평가 문항 수: {n}, 총 소요시간: {elapsed:.1f}s")

    for k in CUTOFFS:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        print(f"Recall@{k}: {hits}/{n} = {hits / n:.1%}")

    mrr = sum((1 / r) if r is not None else 0 for r in ranks) / n
    print(f"MRR: {mrr:.3f}")

    misses = [
        (item["question"], item["expected_id"])
        for item, r in zip(eval_set, ranks)
        if r is None
    ]
    if misses:
        print(f"\nTop-{MAX_K} 안에 못 찾은 질문 {len(misses)}건:")
        for q, eid in misses:
            print(f"  - (id={eid}) {q}")

    return {"label": label, "n": n, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["baseline", "hybrid", "reranked", "advanced"],
        default="baseline",
    )
    args = parser.parse_args()

    if args.mode == "baseline":
        from rag import retrieve

        run(retrieve, "베이스라인 (순수 벡터 검색)")
    elif args.mode == "hybrid":
        from rag import retrieve_hybrid

        run(retrieve_hybrid, "하이브리드 검색 (벡터 + BM25)")
    elif args.mode == "reranked":
        from rag import retrieve_reranked

        run(retrieve_reranked, "하이브리드 + LLM 재정렬 (쿼리 확장 없음)")
    else:
        from rag import retrieve_advanced

        run(retrieve_advanced, "쿼리 확장 + 하이브리드 + LLM 재정렬")
