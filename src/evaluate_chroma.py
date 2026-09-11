from evaluate import run
from rag_chroma import retrieve_chroma_hybrid

"""evaluate.py는 그대로 두고, Chroma 버전 평가만 별도 스크립트로 실행한다."""

if __name__ == "__main__":
    run(retrieve_chroma_hybrid, "Chroma 벡터DB + BM25 하이브리드")
