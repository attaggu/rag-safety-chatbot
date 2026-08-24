import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "accident_cases.json"
EVAL_PATH = BASE_DIR / "data" / "eval_set.json"

CHAT_MODEL = "gpt-4o-mini"
SAMPLE_SIZE = 40
SEED = 42

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

QUESTION_PROMPT = """다음은 건설현장 안전사고 사례입니다.

공정: {공정}
사고유형: {사고유형}
내용: {내용}

이 사례를 찾기 위해 현장 안전담당자가 실제로 물어볼 법한 **자연스러운 질문 1개**를 만들어주세요.
조건:
- 사례 내용을 그대로 베끼지 말고, 상황을 요약해서 질문 형태로 바꿀 것
- 존댓말이 아닌 구어체도 괜찮음 (예: "~할 때 뭐 조심해야 해?", "~하면 어떤 위험이 있어?")
- 질문만 출력하고 다른 설명은 붙이지 말 것"""


def generate_question(doc: dict) -> str:
    prompt = QUESTION_PROMPT.format(
        공정=doc["공정"], 사고유형=doc["사고유형"], 내용=doc["내용"]
    )
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


def main():
    with open(DATA_PATH, encoding="utf-8") as f:
        docs = json.load(f)

    random.seed(SEED)
    sample = random.sample(docs, SAMPLE_SIZE)

    eval_set = []
    for i, doc in enumerate(sample, start=1):
        question = generate_question(doc)
        eval_set.append({"question": question, "expected_id": doc["id"]})
        print(f"[{i}/{SAMPLE_SIZE}] {question}  → id={doc['id']}")

    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_set, f, ensure_ascii=False, indent=2)

    print(f"\n평가셋 {len(eval_set)}건 저장 완료: {EVAL_PATH}")


if __name__ == "__main__":
    main()
