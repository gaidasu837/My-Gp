"""
export_transformer_data_to_excel.py

Export DB views to one Excel file for offline/cloud training.
Sheets:
- train: vw_transformer_train_feat
- test:  vw_interaction_test
"""

import pandas as pd
from sqlalchemy import create_engine

MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"

OUT_PATH = r"D:\GP\offline_data\transformer_data.xlsx"


def get_engine():
    url = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
    )
    return create_engine(url)


def main():
    engine = get_engine()

    train_sql = """
    SELECT user_id, house_id, interaction_time, interaction_type, interaction_strength,
           city, district, price, area, bedrooms, follow_count, tags
    FROM vw_transformer_train_feat
    ORDER BY user_id, interaction_time
    """
    test_sql = """
    SELECT user_id, house_id, interaction_time
    FROM vw_interaction_test
    """

    print("Reading train/test from MySQL...")
    train_df = pd.read_sql(train_sql, engine)
    test_df = pd.read_sql(test_sql, engine)

    print(f"train rows: {len(train_df)}")
    print(f"test rows: {len(test_df)}")

    print(f"Writing Excel: {OUT_PATH}")
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        train_df.to_excel(writer, sheet_name="train", index=False)
        test_df.to_excel(writer, sheet_name="test", index=False)

    print("Done.")


if __name__ == "__main__":
    main()

