from __future__ import annotations

import numpy as np

import chromadb

from build_index_chroma import CHROMA_PATH, COLLECTION_NAME
from rag import HYBRID_ALPHA, TOP_K, embed_query, load_bm25, normalize, tokenize

"""
기존 rag.py(numpy 코사인 유사도)는 그대로 두고, 실제 벡터DB(Chroma)를 벡터 검색 파트로 쓰는
버전을 별도로 추가한다. BM25 결합 방식은 rag.py의 retrieve_hybrid()와 동일하게 유지해
"벡터 검색 엔진만 바꿨을 때" 성능이 어떻게 달라지는지 apples-to-apples로 비교할 수 있게 했다.
"""

_collection = None


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def retrieve_chroma_hybrid(
    query: str, top_k: int = TOP_K, candidate_k: int | None = None, alpha: float = HYBRID_ALPHA
):
    collection = get_collection()
    if candidate_k is None:
        # 코퍼스가 작아(1,594건) 전체를 후보로 삼아도 비용이 적음.
        # candidate_k를 작게 주면 BM25가 벡터 검색 밖의 문서를 "구제"할 기회가 사라져
        # 성능이 떨어지는 것을 확인함 (README 참고). 규모가 커지면 RRF 같은
        # 랭크 기반 융합으로 바꿔야 함.
        candidate_k = collection.count()
    query_vec = embed_query(query)

    result = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=candidate_k,
    )
    ids = [int(i) for i in result["ids"][0]]
    distances = result["distances"][0]  # cosine distance (space="cosine" 이므로 0=완전 동일)
    cosine_scores = np.array([1.0 - d for d in distances], dtype=np.float32)
    metadatas = result["metadatas"][0]
    documents = result["documents"][0]

    bm25 = load_bm25()
    all_bm25_scores = bm25.get_scores(tokenize(query))  # 전체 1,594건 기준 배열 (id == index+1)
    bm25_scores = np.array([all_bm25_scores[i - 1] for i in ids], dtype=np.float32)

    combined = alpha * normalize(cosine_scores) + (1 - alpha) * normalize(bm25_scores)
    order = np.argsort(combined)[::-1][:top_k]

    docs = [{"id": ids[i], **metadatas[i]} for i in order]
    texts = [documents[i] for i in order]
    scores = [float(combined[i]) for i in order]
    return list(zip(docs, texts, scores))


if __name__ == "__main__":
    q = input("질문을 입력하세요: ")
    for doc, _, score in retrieve_chroma_hybrid(q):
        print(f"- (점수 {score:.3f}) [{doc['id']}] {doc['공정']} / {doc['사고유형']}")
