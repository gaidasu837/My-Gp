import pandas as pd
from sqlalchemy import create_engine

MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"

engine = create_engine(
    f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
)

sql = """
SELECT
  source,
  ROUND(AVG(CASE WHEN rank_pos <= 5  THEN hit ELSE 0 END), 4)  AS hr5,
  ROUND(AVG(CASE WHEN rank_pos <= 10 THEN hit ELSE 0 END), 4)  AS hr10,
  ROUND(AVG(CASE WHEN rank_pos <= 20 THEN hit ELSE 0 END), 4)  AS hr20,
  ROUND(AVG(CASE WHEN rank_pos <= 5  THEN ndcg ELSE 0 END), 4) AS ndcg5,
  ROUND(AVG(CASE WHEN rank_pos <= 10 THEN ndcg ELSE 0 END), 4) AS ndcg10,
  ROUND(AVG(CASE WHEN rank_pos <= 20 THEN ndcg ELSE 0 END), 4) AS ndcg20
FROM (
  SELECT
    r.source,
    r.user_id,
    r.rank_pos,
    CASE WHEN r.house_id = t.house_id THEN 1 ELSE 0 END AS hit,
    CASE WHEN r.house_id = t.house_id THEN 1 / LOG2(r.rank_pos + 1) ELSE 0 END AS ndcg
  FROM recommend_result r
  JOIN vw_interaction_test t ON r.user_id = t.user_id
  WHERE r.source IN ('popular','usercf','transformer','fusion')
    AND r.rank_pos <= 20
) x
GROUP BY source
ORDER BY FIELD(source, 'fusion','usercf','transformer','popular')
"""

df = pd.read_sql(sql, engine)
print(df)
df.to_excel(r"D:\GP\final_metrics.xlsx", index=False)
print("已导出: D:\\GP\\final_metrics.xlsx")