import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from kiwipiepy import Kiwi
from openai import OpenAI
from rank_bm25 import BM25Okapi

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_PATH = BASE_DIR / "data" / "index.npz"
BM25_CORPUS_PATH = BASE_DIR / "data" / "bm25_corpus.json"

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 3
HYBRID_ALPHA = 0.5  # 벡터 점수 가중치 (나머지는 BM25 가중치)

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
kiwi = Kiwi()


def tokenize(text: str) -> list[str]:
    return [t.form for t in kiwi.tokenize(text) if t.tag.startswith(("N", "V", "SL"))]


@lru_cache(maxsize=1)
def load_bm25():
    with open(BM25_CORPUS_PATH, encoding="utf-8") as f:
        corpus_tokens = json.load(f)
    return BM25Okapi(corpus_tokens)


def normalize(scores: np.ndarray) -> np.ndarray:
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def load_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"{INDEX_PATH} 가 없습니다. 먼저 `python src/build_index.py` 를 실행하세요."
        )
    data = np.load(INDEX_PATH, allow_pickle=True)
    vectors = data["vectors"]
    docs = [json.loads(d) for d in data["docs"]]
    texts = list(data["texts"])
    return vectors, docs, texts


def embed_query(query: str) -> np.ndarray:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    return np.array(response.data[0].embedding, dtype=np.float32)


def cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    query_norm = query_vec / np.linalg.norm(query_vec)
    doc_norms = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    return doc_norms @ query_norm


def retrieve(query: str, top_k: int = TOP_K):
    vectors, docs, texts = load_index()
    query_vec = embed_query(query)
    scores = cosine_similarity(query_vec, vectors)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(docs[i], texts[i], float(scores[i])) for i in top_indices]


def retrieve_hybrid(query: str, top_k: int = TOP_K, alpha: float = HYBRID_ALPHA):
    vectors, docs, texts = load_index()
    bm25 = load_bm25()

    query_vec = embed_query(query)
    cosine_scores = cosine_similarity(query_vec, vectors)
    bm25_scores = np.array(bm25.get_scores(tokenize(query)))

    combined = alpha * normalize(cosine_scores) + (1 - alpha) * normalize(bm25_scores)
    top_indices = np.argsort(combined)[::-1][:top_k]
    return [(docs[i], texts[i], float(combined[i])) for i in top_indices]


SYSTEM_PROMPT = """당신은 건설현장 안전 위험요소 도출을 지원하는 전문가 어시스턴트입니다.
아래 제공되는 [참고 사고사례]만을 근거로 답변하세요. 참고 자료에 없는 내용은 추측하지 말고,
근거가 부족하면 "제공된 사례에서는 근거를 찾을 수 없습니다"라고 답하세요.
답변에는 반드시 어떤 사례(공정/사고유형)를 근거로 했는지 명시하고, 가능하면 원인과 재발방지대책도 함께 안내하세요."""


def generate_answer(query: str, retrieved: list[tuple[dict, str, float]]) -> str:
    context = "\n\n".join(
        f"[사례 {i+1}] (유사도 {score:.2f})\n{text}"
        for i, (_, text, score) in enumerate(retrieved)
    )
    user_prompt = f"[참고 사고사례]\n{context}\n\n[질문]\n{query}"

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


def ask(query: str, top_k: int = TOP_K):
    retrieved = retrieve_hybrid(query, top_k=top_k)
    answer = generate_answer(query, retrieved)
    return answer, retrieved


if __name__ == "__main__":
    q = input("질문을 입력하세요: ")
    answer, retrieved = ask(q)
    print("\n=== 답변 ===")
    print(answer)
    print("\n=== 참고 사례 ===")
    for doc, _, score in retrieved:
        print(f"- (유사도 {score:.2f}) {doc['공정']} / {doc['사고유형']}")
