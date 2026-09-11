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


EXPAND_PROMPT = """다음 질문을 건설안전 사고사례 검색에 유리하도록 확장하세요.
원래 의미는 유지하면서, 관련 전문용어의 동의어나 유사 작업명을 추가하세요
(예: 복공판 → 복공판, 강판 데크플레이트). 확장된 검색어만 출력하고 다른 설명은 하지 마세요."""


def expand_query(query: str) -> str:
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": EXPAND_PROMPT},
            {"role": "user", "content": query},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


def rerank(query: str, candidates: list[tuple[dict, str, float]], top_k: int = TOP_K):
    if not candidates:
        return candidates

    listing = "\n\n".join(
        f"[{i}] (id={doc['id']}) {text}" for i, (doc, text, _) in enumerate(candidates)
    )
    prompt = (
        f"질문: {query}\n\n다음은 검색된 사고사례 후보들입니다:\n\n{listing}\n\n"
        f"질문과 가장 관련 있는 순서대로 상위 {min(top_k, len(candidates))}개의 번호"
        "(대괄호 안 숫자)만 쉼표로 구분해 출력하세요. 예: 2,0,5"
    )
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    text = response.choices[0].message.content.strip()

    ordered, seen = [], set()
    for tok in text.split(","):
        tok = tok.strip()
        if tok.isdigit() and int(tok) < len(candidates) and int(tok) not in seen:
            seen.add(int(tok))
            ordered.append(int(tok))
    for i in range(len(candidates)):  # 파싱 실패/부족분은 원래 순서로 채움
        if len(ordered) >= top_k:
            break
        if i not in seen:
            seen.add(i)
            ordered.append(i)

    return [candidates[i] for i in ordered[:top_k]]


def retrieve_advanced(query: str, top_k: int = TOP_K, candidate_k: int = 15):
    """쿼리 확장 + 하이브리드 검색으로 후보군을 넉넉히 뽑은 뒤 LLM으로 재정렬.
    평가 결과 쿼리 확장이 오히려 성능을 떨어뜨리는 것으로 확인됨 — retrieve_reranked() 참고."""
    expanded = expand_query(query)
    candidates = retrieve_hybrid(expanded, top_k=max(candidate_k, top_k))
    return rerank(query, candidates, top_k=top_k)


def retrieve_reranked(query: str, top_k: int = TOP_K, candidate_k: int = 15):
    """하이브리드 검색으로 후보군을 넉넉히 뽑은 뒤 LLM으로 재정렬 (쿼리 확장 없음).
    평가셋 기준 가장 성능이 좋았던 조합 — ask()에서 사용."""
    candidates = retrieve_hybrid(query, top_k=max(candidate_k, top_k))
    return rerank(query, candidates, top_k=top_k)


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
    retrieved = retrieve_reranked(query, top_k=top_k)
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
