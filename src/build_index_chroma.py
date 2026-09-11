import json
from pathlib import Path

import chromadb

from build_index import DATA_PATH, doc_to_text, embed_texts

"""
기존 build_index.py(numpy 직접구현)는 그대로 두고, 실제 벡터DB(Chroma) 사용 경험을
쌓기 위해 별도로 추가한 인덱싱 스크립트. 같은 데이터를 Chroma 컬렉션에 넣는다.
"""

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "accident_cases"


def main():
    with open(DATA_PATH, encoding="utf-8") as f:
        docs = json.load(f)

    texts = [doc_to_text(doc) for doc in docs]
    print(f"{len(texts)}건 문서 임베딩 생성 중...")
    vectors = embed_texts(texts)  # numpy 버전과 동일한 임베딩 재사용 가능하도록 같은 함수 사용

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    # 기존 컬렉션이 있으면 삭제 후 재생성 (재실행 시 중복 방지)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # numpy 코사인 유사도와 동일한 지표로 맞춤
    )

    collection.add(
        ids=[str(doc["id"]) for doc in docs],
        embeddings=vectors.tolist(),
        documents=texts,
        metadatas=[
            {
                "공정": doc["공정"],
                "사고유형": doc["사고유형"],
                "내용": doc["내용"],
                "원인": doc["원인"],
                "재발방지대책": doc["재발방지대책"],
            }
            for doc in docs
        ],
    )

    print(f"Chroma 컬렉션 저장 완료: {CHROMA_PATH} (컬렉션: {COLLECTION_NAME}, {collection.count()}건)")


if __name__ == "__main__":
    main()
