"""
item_cf_recommender_improved.py
基于物品的协同过滤（含随机划分评估）
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings('ignore')

# ================== 数据库配置 ==================
MYSQL_HOST = 'localhost'
MYSQL_PORT = 3306
MYSQL_USER = 'root'
MYSQL_PASSWORD = ''
MYSQL_DATABASE = 'house_rec'
# ==============================================

engine = create_engine(f'mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4')

print("读取交互数据...")
interactions = pd.read_sql("SELECT user_id, house_id, interaction_strength, interaction_time FROM interaction", engine)
print(f"交互记录数: {len(interactions)}")

print("读取房源数据...")
houses = pd.read_sql("SELECT house_id, title, city, district, price, area, bedrooms, follow_count FROM house", engine)
print(f"房源数: {len(houses)}")

interactions['interaction_time'] = pd.to_datetime(interactions['interaction_time'])

# 构建用户-物品矩阵
user_item_matrix = interactions.pivot_table(
    index='user_id',
    columns='house_id',
    values='interaction_strength',
    fill_value=0
)
print(f"用户-物品矩阵形状: {user_item_matrix.shape}")

# 计算物品相似度（基于完整数据，仅用于示例推荐）
item_sim_matrix = cosine_similarity(user_item_matrix.T)
item_sim_df = pd.DataFrame(
    item_sim_matrix,
    index=user_item_matrix.columns,
    columns=user_item_matrix.columns
)
print("物品相似度矩阵计算完成")

# ================== 推荐函数 ==================
def recommend_for_user(user_id, user_item_mat, item_sim_df, houses_df, top_n=10, sim_k=30):
    if user_id not in user_item_mat.index:
        return houses_df.nlargest(top_n, 'follow_count')['house_id'].tolist()

    user_vec = user_item_mat.loc[user_id]
    interacted_houses = set(user_vec[user_vec > 0].index)

    if len(interacted_houses) == 0:
        return houses_df.nlargest(top_n, 'follow_count')['house_id'].tolist()

    candidate_scores = {}
    for house in interacted_houses:
        sim_scores = item_sim_df.loc[house].sort_values(ascending=False)
        top_sim = sim_scores.iloc[1:sim_k+1]
        top_sim = top_sim[top_sim > 0]

        for sim_house, sim in top_sim.items():
            if sim_house not in interacted_houses:
                candidate_scores[sim_house] = candidate_scores.get(sim_house, 0) + sim * user_vec[house]

    if not candidate_scores:
        return houses_df.nlargest(top_n, 'follow_count')['house_id'].tolist()

    sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
    recommendations = [house for house, score in sorted_candidates[:top_n]]
    return recommendations

# ================== 评估函数（随机划分） ==================
def evaluate_item_cf_random_split(user_item_mat, interactions_df, houses_df, top_n=10, sim_k=30, test_ratio=0.2):
    # 复制矩阵用于训练
    train_matrix = user_item_mat.copy()
    test_samples = []

    for uid in train_matrix.index:
        user_data = interactions_df[interactions_df['user_id'] == uid]
        if len(user_data) < 2:  # 需要至少2条才能划分
            continue
        # 随机划分训练和测试
        train_indices, test_indices = train_test_split(user_data.index, test_size=test_ratio, random_state=42)
        test_houses = user_data.loc[test_indices, 'house_id'].values
        for hid in test_houses:
            if hid in train_matrix.columns:
                test_samples.append((uid, hid))
                train_matrix.loc[uid, hid] = 0

    if len(test_samples) == 0:
        print("没有测试样本")
        return 0, 0

    # 基于训练矩阵重新计算物品相似度
    train_item_sim = cosine_similarity(train_matrix.T)
    train_item_sim_df = pd.DataFrame(
        train_item_sim,
        index=train_matrix.columns,
        columns=train_matrix.columns
    )

    hits = 0
    ndcg_sum = 0.0

    for uid, test_house in test_samples:
        rec_list = recommend_for_user(uid, train_matrix, train_item_sim_df, houses_df, top_n, sim_k)
        if test_house in rec_list:
            hits += 1
            rank = rec_list.index(test_house) + 1
            ndcg_sum += 1.0 / np.log2(rank + 1)

    hr = hits / len(test_samples)
    ndcg = ndcg_sum / len(test_samples)

    print(f"\n评估结果 (ItemCF, 随机划分, Top-{top_n}, 相似物品数={sim_k}, 测试样本数={len(test_samples)}):")
    print(f"HR@{top_n} = {hr:.4f}")
    print(f"NDCG@{top_n} = {ndcg:.4f}")
    return hr, ndcg

# ================== 主程序 ==================
if __name__ == "__main__":
    # 示例推荐
    active_users = list(user_item_matrix.index)
    if active_users:
        example_user = active_users[0]
        rec_ids = recommend_for_user(example_user, user_item_matrix, item_sim_df, houses, top_n=10, sim_k=30)
        print(f"\n为用户 {example_user} 推荐的房源ID: {rec_ids}")

        if rec_ids:
            rec_houses = houses[houses['house_id'].isin(rec_ids)]
            print("\n推荐房源信息：")
            print(rec_houses[['house_id', 'title', 'city', 'price', 'area', 'bedrooms', 'follow_count']])
    else:
        print("没有活跃用户，无法示例推荐")

    # 执行随机划分评估
    print("\n" + "="*50)
    print("开始评估 ItemCF 性能（随机划分）...")
    hr, ndcg = evaluate_item_cf_random_split(user_item_matrix, interactions, houses, top_n=10, sim_k=30, test_ratio=0.2)