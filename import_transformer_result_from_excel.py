"""
import_transformer_result_from_excel.py

Import offline transformer recommendation result Excel
into recommend_result table (source='transformer').
"""

import pandas as pd
from sqlalchemy import create_engine, text

MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"

IN_PATH = 'transformer_recommend_result.xlsx'
SOURCE = "transformer"


def get_engine():
    url = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
    )
    return create_engine(url)


def main():
    print(f"Reading Excel: {IN_PATH}")
    df = pd.read_excel(IN_PATH)
    need_cols = ["user_id", "house_id", "score", "source", "rank_pos"]
    missing = [c for c in need_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in Excel: {missing}")

    # enforce source to transformer
    df["source"] = SOURCE
    df["user_id"] = df["user_id"].astype(int)
    df["house_id"] = df["house_id"].astype(int)
    df["score"] = df["score"].astype(float).round(6)
    df["rank_pos"] = df["rank_pos"].astype(int)

    rows = df.to_dict(orient="records")
    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM recommend_result WHERE source = :s"), {"s": SOURCE})
        if rows:
            conn.execute(
                text(
                    """
                    INSERT INTO recommend_result (user_id, house_id, score, source, rank_pos)
                    VALUES (:user_id, :house_id, :score, :source, :rank_pos)
                    """
                ),
                rows,
            )
    print(f"Imported rows: {len(rows)}")


if __name__ == "__main__":
    main()

