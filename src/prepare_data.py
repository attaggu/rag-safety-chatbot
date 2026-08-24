import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "국토안전관리원_건설안전사고사례_20250630.csv"
OUT_PATH = BASE_DIR / "data" / "accident_cases.json"

TARGET_CATEGORIES = ["철도", "교량", "터널"]


def clean(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().strip("-").strip()


def main():
    df = pd.read_csv(RAW_PATH, encoding="cp949", low_memory=False)
    sub = df[df["시설물 중분류"].isin(TARGET_CATEGORIES)].copy()
    sub = sub[sub["사고경위"].notna()]

    records = []
    for i, (_, row) in enumerate(sub.iterrows(), start=1):
        accident_type = clean(row["인적사고종류"])
        if not accident_type or accident_type in ("해당없음", "미입력"):
            accident_type = clean(row["물적사고종류"])

        record = {
            "id": i,
            "공정": f"{clean(row['시설물 중분류'])} - {clean(row['공종(소분류)'])}",
            "사고유형": accident_type,
            "내용": clean(row["사고경위"]),
            "원인": clean(row["구체적사고원인"]),
            "재발방지대책": clean(row["재발방지대책"]),
        }
        records.append(record)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"{len(records)}건 저장 완료: {OUT_PATH}")


if __name__ == "__main__":
    main()
