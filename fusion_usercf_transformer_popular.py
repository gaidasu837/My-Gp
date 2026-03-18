"""
fusion_usercf_transformer_popular.py

三路融合推荐：
- usercf
- transformer
- popular

融合方式：
score = w_usercf * s_usercf + w_transformer * s_transformer + w_popular * s_popular

数据来源：
- recommend_result（分别包含 source=usercf/transformer/popular 的候选）
- vw_interaction_test（评估真值）

输出：
- HR/NDCG@5/10/20
- 将融合结果写回 recommend_result（source='fusion'）
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text


# ================== 数据库配置 ==================
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"
# ==============================================

# ================== 融合参数 ==================
# 建议先使用稳健权重（当前 transformer 相对弱时，避免拉低整体）
W_USERCF = 0.60
W_TRANSFORMER = 0.20
W_POPULAR = 0.20

TOPK_LIST = [5, 10, 20]
# 每个来源取前多少候选参与融合（需要先保证 recommend_result 里有足够 rank_pos）
SOURCE_CANDIDATE_TOP_N = 50
# 融合后写回多少条
WRITE_TOP_N = 50
WRITE_SOURCE = "fusion"
# =============================================


def get_engine():
    url = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
    )
    return create_engine(url)


def load_source_recs(engine):
    sql = """
    SELECT user_id, house_id, score, source, rank_pos
    FROM recommend_result
    WHERE source IN ('usercf', 'transformer', 'popular')
      AND rank_pos <= :topn
    """
    recs = pd.read_sql(text(sql), engine, params={"topn": SOURCE_CANDIDATE_TOP_N})
    if recs.empty:
        raise ValueError("recommend_result 中没有 usercf/transformer/popular 候选，请先分别生成三路结果。")
    return recs


def load_test_gt(engine):
    sql = """
    SELECT user_id, house_id
    FROM vw_interaction_test
    """
    test_df = pd.read_sql(sql, engine)
    if test_df.empty:
        raise ValueError("vw_interaction_test 为空，请先确认测试视图。")
    gt = test_df.groupby("user_id")["house_id"].first().to_dict()
    gt = {int(u): int(h) for u, h in gt.items()}
    return gt


def normalize_source_scores(df):
    """每个 source 内按用户做 min-max 归一化，防止不同模型分值量纲不一致。"""
    def _norm_group(g):
        s = g["score"].astype(float)
        mn, mx = s.min(), s.max()
        if mx - mn < 1e-12:
            g["score_norm"] = 1.0
        else:
            g["score_norm"] = (s - mn) / (mx - mn)
        return g

    return df.groupby(["source", "user_id"], group_keys=False).apply(_norm_group)


def fuse_scores(recs):
    recs = normalize_source_scores(recs.copy())

    pvt = recs.pivot_table(
        index=["user_id", "house_id"],
        columns="source",
        values="score_norm",
        aggfunc="max",
        fill_value=0.0
    ).reset_index()

    for col in ["usercf", "transformer", "popular"]:
        if col not in pvt.columns:
            pvt[col] = 0.0

    pvt["fusion_score"] = (
        W_USERCF * pvt["usercf"].astype(float)
        + W_TRANSFORMER * pvt["transformer"].astype(float)
        + W_POPULAR * pvt["popular"].astype(float)
    )
    return pvt


def build_topk_recommendations(fused_df, top_n):
    fused_df = fused_df.sort_values(["user_id", "fusion_score"], ascending=[True, False]).copy()
    fused_df["rank_pos"] = fused_df.groupby("user_id").cumcount() + 1
    fused_df = fused_df[fused_df["rank_pos"] <= top_n]
    return fused_df


def evaluate(topk_df, gt, k):
    sub = topk_df[topk_df["rank_pos"] <= k]
    rec_map = sub.groupby("user_id")["house_id"].apply(list).to_dict()

    hits = 0
    ndcg_sum = 0.0
    users = 0
    for uid, true_hid in gt.items():
        recs = rec_map.get(uid, [])
        if not recs:
            continue
        users += 1
        if true_hid in recs:
            hits += 1
            rank = recs.index(true_hid) + 1
            ndcg_sum += 1.0 / np.log2(rank + 1)

    if users == 0:
        return 0.0, 0.0, 0
    return hits / users, ndcg_sum / users, users


def write_fusion_result(engine, topk_df):
    out_df = topk_df.copy()
    out_df["source"] = WRITE_SOURCE
    out_df["score"] = out_df["fusion_score"].astype(float).round(6)
    out_df = out_df[["user_id", "house_id", "score", "source", "rank_pos"]]

    rows = out_df.to_dict(orient="records")
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM recommend_result WHERE source = :s"), {"s": WRITE_SOURCE})
        if rows:
            conn.execute(
                text(
                    """
                    INSERT INTO recommend_result (user_id, house_id, score, source, rank_pos)
                    VALUES (:user_id, :house_id, :score, :source, :rank_pos)
                    """
                ),
                rows
            )
    print(f"Wrote source={WRITE_SOURCE}, rows={len(rows)}")


def main():
    print("=== 三路融合 UserCF + Transformer + Popular ===")
    print(f"weights: usercf={W_USERCF}, transformer={W_TRANSFORMER}, popular={W_POPULAR}")
    print(f"sum={W_USERCF + W_TRANSFORMER + W_POPULAR:.2f}")
    print(f"source_candidate_top_n={SOURCE_CANDIDATE_TOP_N}, write_top_n={WRITE_TOP_N}")

    engine = get_engine()
    recs = load_source_recs(engine)
    gt = load_test_gt(engine)
    print(f"候选记录数: {len(recs)}")
    print(f"测试用户数: {len(gt)}")

    fused = fuse_scores(recs)
    cand_stat = fused.groupby("user_id")["house_id"].nunique()
    print(
        "用户候选去重后数量统计: "
        f"mean={cand_stat.mean():.2f}, min={cand_stat.min()}, p50={cand_stat.median():.0f}, max={cand_stat.max()}"
    )
    topk_df = build_topk_recommendations(fused, top_n=WRITE_TOP_N)

    print("-" * 72)
    print("Evaluation result:")
    for k in TOPK_LIST:
        hr, ndcg, users = evaluate(topk_df, gt, k)
        print(f"Fusion-3Way | K={k:>2} | HR={hr:.4f} | NDCG={ndcg:.4f} | users={users}")

    write_fusion_result(engine, topk_df)


if __name__ == "__main__":
    main()

