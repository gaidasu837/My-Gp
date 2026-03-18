"""
user_cf_recommender.py
基于用户的协同过滤推荐系统（含评估和热门后备）
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings('ignore')

# ================== 数据库配置 ==================
MYSQL_HOST = 'localhost'
MYSQL_PORT = 3306
MYSQL_USER = 'root'
MYSQL_PASSWORD = ''  # 请修改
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

# ================== 构建用户-物品评分矩阵 ==================
user_item_matrix = interactions.pivot_table(
    index='user_id',
    columns='house_id',
    values='interaction_strength',
    fill_value=0
)
print(f"用户-物品矩阵形状: {user_item_matrix.shape}")

# 计算用户相似度
user_sim_matrix = cosine_similarity(user_item_matrix)
user_sim_df = pd.DataFrame(
    user_sim_matrix,
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)
print("用户相似度矩阵计算完成")

# ================== 推荐函数（含热门后备） ==================
def recommend_for_user(user_id, user_item_mat, user_sim_df, houses_df, top_n=10, sim_k=30):
    """
    为指定用户生成推荐列表
    如果用户无交互或候选为空，返回全站热门房源
    """
    if user_id not in user_item_mat.index:
        # 无交互用户，返回热门
        return houses_df.nlargest(top_n, 'follow_count')['house_id'].tolist()

    user_vec = user_item_mat.loc[user_id]
    interacted_houses = set(user_vec[user_vec > 0].index)

    # 取前 sim_k 个相似用户（排除自己）
    sim_scores = user_sim_df.loc[user_id].sort_values(ascending=False)
    top_users = sim_scores.iloc[1:sim_k+1]
    top_users = top_users[top_users > 0]

    if len(top_users) == 0:
        return houses_df.nlargest(top_n, 'follow_count')['house_id'].tolist()

    candidate_scores = {}
    for other_user, sim in top_users.items():
        other_vec = user_item_mat.loc[other_user]
        other_interacted = set(other_vec[other_vec > 0].index)
        candidates = other_interacted - interacted_houses
        for house in candidates:
            candidate_scores[house] = candidate_scores.get(house, 0) + sim * other_vec[house]

    if not candidate_scores:
        return houses_df.nlargest(top_n, 'follow_count')['house_id'].tolist()

    sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
    recommendations = [house for house, score in sorted_candidates[:top_n]]
    return recommendations

# ================== 评估函数（留一法） ==================
def evaluate_user_cf(user_item_mat, interactions_df, houses_df, top_n=10, sim_k=30):
    """
    使用留一法评估 HR@K 和 NDCG@K
    """
    test_ground_truth = {}
    train_matrix = user_item_mat.copy()

    # 为每个用户选择最后一个交互作为测试
    for uid in train_matrix.index:
        user_data = interactions_df[interactions_df['user_id'] == uid].sort_values('interaction_time')
        if len(user_data) == 0:
            continue
        test_house = user_data.iloc[-1]['house_id']
        if test_house not in train_matrix.columns:
            continue
        test_ground_truth[uid] = test_house
        train_matrix.loc[uid, test_house] = 0  # 训练时掩掉

    if not test_ground_truth:
        print("没有用户可用于评估")
        return 0, 0

    # 基于训练矩阵重新计算相似度
    train_sim = cosine_similarity(train_matrix)
    train_sim_df = pd.DataFrame(train_sim, index=train_matrix.index, columns=train_matrix.index)

    hits = 0
    ndcg_sum = 0.0

    for uid, test_house in test_ground_truth.items():
        rec_list = recommend_for_user(uid, train_matrix, train_sim_df, houses_df, top_n, sim_k)
        if test_house in rec_list:
            hits += 1
            rank = rec_list.index(test_house) + 1
            ndcg_sum += 1.0 / np.log2(rank + 1)

    hr = hits / len(test_ground_truth)
    ndcg = ndcg_sum / len(test_ground_truth)

    print(f"\n评估结果 (Top-{top_n}, 相似用户数={sim_k}):")
    print(f"HR@{top_n} = {hr:.4f}")
    print(f"NDCG@{top_n} = {ndcg:.4f}")
    return hr, ndcg

# ================== 主程序 ==================
if __name__ == "__main__":
    # 选择一个有交互的用户进行示例推荐（自动找第一个有交互的用户）
    active_users = list(user_item_matrix.index)
    if active_users:
        example_user = active_users[0]
        rec_ids = recommend_for_user(example_user, user_item_matrix, user_sim_df, houses, top_n=10, sim_k=30)
        print(f"\n为用户 {example_user} 推荐的房源ID: {rec_ids}")

        if rec_ids:
            rec_houses = houses[houses['house_id'].isin(rec_ids)]
            print("\n推荐房源信息：")
            print(rec_houses[['house_id', 'title', 'city', 'price', 'area', 'bedrooms', 'follow_count']])
    else:
        print("没有活跃用户，无法示例推荐")

    # 执行评估
    print("\n" + "="*50)
    print("开始评估 UserCF 性能...")
    hr, ndcg = evaluate_user_cf(user_item_matrix, interactions, houses, top_n=10, sim_k=30)