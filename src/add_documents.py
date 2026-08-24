import argparse
import json

import numpy as np

from build_index import (
    BM25_CORPUS_PATH,
    DATA_PATH,
    INDEX_PATH,
    doc_to_text,
    embed_texts,
    tokenize,
)

"""
기존 build_index.py / rag.py는 건드리지 않고, 이미 만들어진 인덱스에
새 문서만 임베딩해서 이어붙이는 증분 업데이트 스크립트.

사용 예:
  python src/add_documents.py case data/new_cases.json
  python src/add_documents.py article data/article.txt --title "복공판 안전 지침"
"""


def load_existing():
    with open(DATA_PATH, encoding="utf-8") as f:
        docs = json.load(f)
    data = np.load(INDEX_PATH, allow_pickle=True)
    vectors = data["vectors"]
    texts = list(data["texts"])
    with open(BM25_CORPUS_PATH, encoding="utf-8") as f:
        bm25_corpus = json.load(f)
    return docs, vectors, texts, bm25_corpus


def next_id(docs: list[dict]) -> int:
    return max((d["id"] for d in docs), default=0) + 1


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start += chunk_size - overlap
    return chunks


def add_cases(new_cases_path: str):
    docs, vectors, texts, bm25_corpus = load_existing()
    with open(new_cases_path, encoding="utf-8") as f:
        new_cases = json.load(f)

    added_docs = []
    for case in new_cases:
        case = dict(case)
        case["id"] = next_id(docs + added_docs)
        added_docs.append(case)

    _append_and_save(docs, vectors, texts, bm25_corpus, added_docs)


def add_article(title: str, text_path: str, chunk_size: int = 500, overlap: int = 100):
    docs, vectors, texts, bm25_corpus = load_existing()
    with open(text_path, encoding="utf-8") as f:
        raw_text = f.read()

    chunks = chunk_text(raw_text, chunk_size, overlap)
    added_docs = []
    for i, chunk in enumerate(chunks):
        added_docs.append(
            {
                "id": next_id(docs + added_docs),
                "공정": f"외부 자료 - {title}",
                "사고유형": f"참고자료 ({i + 1}/{len(chunks)} 청크)",
                "내용": chunk,
                "원인": "",
                "재발방지대책": "",
            }
        )

    _append_and_save(docs, vectors, texts, bm25_corpus, added_docs)


def _append_and_save(docs, vectors, texts, bm25_corpus, added_docs: list[dict]):
    if not added_docs:
        print("추가할 문서가 없습니다.")
        return

    new_texts = [doc_to_text(d) for d in added_docs]
    print(f"{len(new_texts)}건 신규 문서만 임베딩 생성 중... (기존 {len(docs)}건은 재사용)")
    new_vectors = embed_texts(new_texts)
    new_tokens = [tokenize(t) for t in new_texts]

    all_docs = docs + added_docs
    all_vectors = np.vstack([vectors, new_vectors])
    all_texts = texts + new_texts
    all_bm25 = bm25_corpus + new_tokens

    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(all_docs, f, ensure_ascii=False, indent=2)

    np.savez(
        INDEX_PATH,
        vectors=all_vectors,
        docs=np.array([json.dumps(d, ensure_ascii=False) for d in all_docs]),
        texts=np.array(all_texts),
    )

    with open(BM25_CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_bm25, f, ensure_ascii=False)

    print(f"완료. 전체 문서 수: {len(all_docs)}건 (신규 {len(added_docs)}건 추가)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="기존 인덱스에 문서를 증분 추가")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_case = sub.add_parser("case", help="사고사례 형식 JSON(리스트) 추가")
    p_case.add_argument("file")

    p_article = sub.add_parser("article", help="긴 텍스트 파일을 청킹해서 추가")
    p_article.add_argument("file")
    p_article.add_argument("--title", required=True)
    p_article.add_argument("--chunk-size", type=int, default=500)
    p_article.add_argument("--overlap", type=int, default=100)

    args = parser.parse_args()
    if args.mode == "case":
        add_cases(args.file)
    else:
        add_article(args.title, args.file, args.chunk_size, args.overlap)
