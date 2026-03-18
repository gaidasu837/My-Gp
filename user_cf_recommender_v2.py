"""
user_cf_recommender_v2.py
基于 UserCF 的训练/评估脚本
- 使用 vw_interaction_train / vw_interaction_test
- 输出 HR@K / NDCG@K
- 支持 sim_k、top_n 网格搜索
- 可选写入 recommend_result（source='usercf'）
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import create_engine, text

# ================== 数据库配置 ==================
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"
# ==============================================

# ======== 评估与写库参数 ========
TOP_N_LIST = [5, 10, 20]
SIM_K_LIST = [10, 20, 30, 50]
WRITE_RECOMMEND_RESULT = True         # 是否写入 recommend_result
WRITE_TOP_N = 10                      # 写库时每个用户写入前N条
SOURCE_NAME = "usercf"                # recommend_result.source
# ===============================


def get_engine():
    url = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
    )
    return create_engine(url)


def load_data(engine):
    print("读取训练/测试数据视图...")
    train_sql = """
    SELECT user_id, house_id, interaction_strength, interaction_time
    FROM vw_interaction_train
    """
    test_sql = """
    SELECT user_id, house_id, interaction_strength, interaction_time
    FROM vw_interaction_test
    """
    house_sql = """
    SELECT house_id, follow_count
    FROM house
    """

    train_df = pd.read_sql(train_sql, engine)
    test_df = pd.read_sql(test_sql, engine)
    house_df = pd.read_sql(house_sql, engine)

    # 类型修正
    train_df["interaction_strength"] = pd.to_numeric(
        train_df["interaction_strength"], errors="coerce"
    ).fillna(0.0)

    print(f"训练交互数: {len(train_df)}")
    print(f"测试交互数: {len(test_df)}")
    print(f"房源数: {len(house_df)}")
    return train_df, test_df, house_df


def build_user_item_matrix(train_df):
    user_item = train_df.pivot_table(
        index="user_id",
        columns="house_id",
        values="interaction_strength",
        aggfunc="sum",
        fill_value=0.0
    )
    return user_item


def build_user_sim_df(user_item):
    sim = cosine_similarity(user_item)
    sim_df = pd.DataFrame(sim, index=user_item.index, columns=user_item.index)
    return sim_df


def get_popular_house_ids(house_df, top_n=50):
    temp = house_df.copy()
    temp["follow_count"] = pd.to_numeric(temp["follow_count"], errors="coerce").fillna(0)
    return temp.sort_values("follow_count", ascending=False)["house_id"].head(top_n).tolist()


def recommend_for_user(
    user_id,
    user_item,
    user_sim_df,
    popular_ids,
    top_n=10,
    sim_k=30
):
    # 冷启动用户：直接热门
    if user_id not in user_item.index:
        return popular_ids[:top_n]

    user_vec = user_item.loc[user_id]
    interacted = set(user_vec[user_vec > 0].index.tolist())

    # 相似用户（去掉自己）
    sims = user_sim_df.loc[user_id].sort_values(ascending=False)
    sims = sims.iloc[1:sim_k + 1]
    sims = sims[sims > 0]

    candidate_scores = {}

    # 若无相似用户，直接热门补齐
    if len(sims) == 0:
        rec = [hid for hid in popular_ids if hid not in interacted][:top_n]
        return rec

    for other_uid, sim_val in sims.items():
        other_vec = user_item.loc[other_uid]
        other_pos = other_vec[other_vec > 0]
        for hid, r in other_pos.items():
            if hid in interacted:
                continue
            candidate_scores[hid] = candidate_scores.get(hid, 0.0) + sim_val * float(r)

    ranked = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
    rec_ids = [hid for hid, _ in ranked]

    # 热门补齐
    if len(rec_ids) < top_n:
        for hid in popular_ids:
            if hid not in interacted and hid not in rec_ids:
                rec_ids.append(hid)
            if len(rec_ids) >= top_n:
                break

    return rec_ids[:top_n]


def evaluate(user_item, user_sim_df, test_df, popular_ids, top_n=10, sim_k=30):
    # 每个用户在 test 里通常一条（你已按最后交互切分）
    gt = test_df.groupby("user_id")["house_id"].first().to_dict()
    if not gt:
        return 0.0, 0.0, 0

    hits = 0
    ndcg_sum = 0.0

    for uid, true_hid in gt.items():
        rec = recommend_for_user(
            user_id=uid,
            user_item=user_item,
            user_sim_df=user_sim_df,
            popular_ids=popular_ids,
            top_n=top_n,
            sim_k=sim_k
        )
        if true_hid in rec:
            hits += 1
            rank = rec.index(true_hid) + 1
            ndcg_sum += 1.0 / np.log2(rank + 1)

    n_users = len(gt)
    hr = hits / n_users
    ndcg = ndcg_sum / n_users
    return hr, ndcg, n_users


def write_recommend_result(engine, user_item, user_sim_df, test_users, popular_ids, top_n=10, sim_k=30):
    print(f"\n写入 recommend_result（source={SOURCE_NAME}, top_n={top_n}, sim_k={sim_k}）...")

    rows = []
    for uid in test_users:
        rec_ids = recommend_for_user(uid, user_item, user_sim_df, popular_ids, top_n=top_n, sim_k=sim_k)
        for rank_pos, hid in enumerate(rec_ids, start=1):
            # 简单把排名倒数映射为分数（可替换为真实候选分）
            score = float(top_n - rank_pos + 1) / float(top_n)
            rows.append(
                {
                    "user_id": int(uid),
                    "house_id": int(hid),
                    "score": round(score, 6),
                    "source": SOURCE_NAME,
                    "rank_pos": int(rank_pos),
                }
            )

    if not rows:
        print("无可写入推荐结果。")
        return

    with engine.begin() as conn:
        # 只清理本次 source 的旧结果
        conn.execute(text("DELETE FROM recommend_result WHERE source = :s"), {"s": SOURCE_NAME})

        insert_sql = text("""
            INSERT INTO recommend_result (user_id, house_id, score, source, rank_pos)
            VALUES (:user_id, :house_id, :score, :source, :rank_pos)
        """)
        conn.execute(insert_sql, rows)

    print(f"写入完成: {len(rows)} 条")


def main():
    engine = get_engine()
    train_df, test_df, house_df = load_data(engine)

    if train_df.empty or test_df.empty:
        print("训练或测试数据为空，请先检查 vw_interaction_train / vw_interaction_test。")
        return

    user_item = build_user_item_matrix(train_df)
    user_sim_df = build_user_sim_df(user_item)
    popular_ids = get_popular_house_ids(house_df, top_n=200)

    print(f"\n用户-房源矩阵: {user_item.shape}")
    print("\n开始参数搜索：")
    result_rows = []

    for top_n in TOP_N_LIST:
        for sim_k in SIM_K_LIST:
            hr, ndcg, n_users = evaluate(
                user_item=user_item,
                user_sim_df=user_sim_df,
                test_df=test_df,
                popular_ids=popular_ids,
                top_n=top_n,
                sim_k=sim_k
            )
            result_rows.append(
                {"top_n": top_n, "sim_k": sim_k, "HR": hr, "NDCG": ndcg, "users": n_users}
            )
            print(f"Top-{top_n}, sim_k={sim_k:>2} | HR={hr:.4f}, NDCG={ndcg:.4f}, users={n_users}")

    result_df = pd.DataFrame(result_rows).sort_values(["top_n", "HR", "NDCG"], ascending=[True, False, False])
    print("\n参数搜索结果（按 top_n 分组内性能降序）：")
    print(result_df.to_string(index=False))

    # 选 top_n=WRITE_TOP_N 中 HR 最好的 sim_k 进行落库
    if WRITE_RECOMMEND_RESULT:
        sub = result_df[result_df["top_n"] == WRITE_TOP_N].sort_values(["HR", "NDCG"], ascending=False)
        if sub.empty:
            best_sim_k = 30
        else:
            best_sim_k = int(sub.iloc[0]["sim_k"])

        test_users = test_df["user_id"].drop_duplicates().tolist()
        write_recommend_result(
            engine=engine,
            user_item=user_item,
            user_sim_df=user_sim_df,
            test_users=test_users,
            popular_ids=popular_ids,
            top_n=WRITE_TOP_N,
            sim_k=best_sim_k
        )


if __name__ == "__main__":
    main()