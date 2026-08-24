import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from rag import ask  # noqa: E402

st.set_page_config(page_title="건설안전 사고사례 검색 챗봇", page_icon="🦺")
st.title("🦺 건설안전 사고사례 검색 챗봇")
st.caption("RAG(검색 증강 생성) 기반 · 철도/건설 현장 위험요소 Q&A")

if "history" not in st.session_state:
    st.session_state.history = []

query = st.chat_input("예: 터널 굴착 작업에서 주의해야 할 위험요소는?")

for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item["query"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        with st.expander("참고한 사고사례 보기"):
            for doc, _, score in item["retrieved"]:
                st.markdown(
                    f"**[{doc['공정']} / {doc['사고유형']}]** (유사도 {score:.2f})\n\n"
                    f"{doc['내용']}\n\n"
                    f"*원인: {doc['원인']}*\n\n"
                    f"*재발방지대책: {doc['재발방지대책']}*"
                )

if query:
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("관련 사고사례 검색 중..."):
            answer, retrieved = ask(query)
        st.write(answer)
        with st.expander("참고한 사고사례 보기"):
            for doc, _, score in retrieved:
                st.markdown(
                    f"**[{doc['공정']} / {doc['사고유형']}]** (유사도 {score:.2f})\n\n"
                    f"{doc['내용']}\n\n"
                    f"*원인: {doc['원인']}*\n\n"
                    f"*재발방지대책: {doc['재발방지대책']}*"
                )

    st.session_state.history.append(
        {"query": query, "answer": answer, "retrieved": retrieved}
    )
