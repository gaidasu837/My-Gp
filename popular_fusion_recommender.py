"""
popular_fusion_recommender.py
Evaluate Popular / UserCF / Fusion on the same train-test split.

Data source:
- vw_interaction_train
- vw_interaction_test

Output:
- HR@5/10/20 and NDCG@5/10/20 for Popular, UserCF, Fusion
- Optional write top-N recommendations into recommend_result
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import create_engine, text

# ================== DB config ==================
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"
# ===============================================

# ================== Experiment config ==================
K_LIST = [5, 10, 20]
USERCF_SIM_K = 30
FUSION_ALPHA = 0.7  # final = alpha * usercf + (1-alpha) * popular

WRITE_RESULTS = True
WRITE_TOP_N = 10
# =======================================================


def get_engine():
    url = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
    )
    return create_engine(url)


def load_data(engine):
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

    train_df["interaction_strength"] = pd.to_numeric(
        train_df["interaction_strength"], errors="coerce"
    ).fillna(0.0)
    house_df["follow_count"] = pd.to_numeric(
        house_df["follow_count"], errors="coerce"
    ).fillna(0.0)

    print(f"Train interactions: {len(train_df)}")
    print(f"Test interactions: {len(test_df)}")
    print(f"Houses: {len(house_df)}")
    return train_df, test_df, house_df


def build_user_item(train_df):
    user_item = train_df.pivot_table(
        index="user_id",
        columns="house_id",
        values="interaction_strength",
        aggfunc="sum",
        fill_value=0.0
    )
    return user_item


def build_user_sim(user_item):
    sim = cosine_similarity(user_item)
    sim_df = pd.DataFrame(sim, index=user_item.index, columns=user_item.index)
    return sim_df


def build_popular_score(train_df, house_df):
    # score = 0.8 * train_interaction_strength + 0.2 * follow_count
    train_pop = (
        train_df.groupby("house_id")["interaction_strength"]
        .sum()
        .rename("train_strength")
        .reset_index()
    )
    pop = house_df.merge(train_pop, on="house_id", how="left")
    pop["train_strength"] = pop["train_strength"].fillna(0.0)

    pop["popular_score"] = 0.8 * pop["train_strength"] + 0.2 * np.log1p(pop["follow_count"])

    # normalize to [0, 1]
    max_score = pop["popular_score"].max()
    if max_score > 0:
        pop["popular_score"] = pop["popular_score"] / max_score
    else:
        pop["popular_score"] = 0.0

    return dict(zip(pop["house_id"], pop["popular_score"]))


def get_user_interacted_map(train_df):
    return train_df.groupby("user_id")["house_id"].apply(set).to_dict()


def recommend_popular(user_id, user_interacted, all_house_ids, popular_score, top_n=10):
    interacted = user_interacted.get(user_id, set())
    candidates = [hid for hid in all_house_ids if hid not in interacted]
    ranked = sorted(candidates, key=lambda h: popular_score.get(h, 0.0), reverse=True)
    return ranked[:top_n]


def usercf_candidate_scores(user_id, user_item, user_sim_df, user_interacted, sim_k=30):
    if user_id not in user_item.index:
        return {}

    interacted = user_interacted.get(user_id, set())
    sims = user_sim_df.loc[user_id].sort_values(ascending=False)
    sims = sims.iloc[1:sim_k + 1]
    sims = sims[sims > 0]

    if sims.empty:
        return {}

    scores = {}
    for other_uid, sim_val in sims.items():
        other_vec = user_item.loc[other_uid]
        pos = other_vec[other_vec > 0]
        for hid, r in pos.items():
            if hid in interacted:
                continue
            scores[hid] = scores.get(hid, 0.0) + float(sim_val) * float(r)
    return scores


def recommend_usercf(user_id, user_item, user_sim_df, user_interacted, all_house_ids, popular_score, top_n=10, sim_k=30):
    scores = usercf_candidate_scores(user_id, user_item, user_sim_df, user_interacted, sim_k=sim_k)

    if not scores:
        return recommend_popular(user_id, user_interacted, all_house_ids, popular_score, top_n=top_n)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    rec = [hid for hid, _ in ranked]

    if len(rec) < top_n:
        interacted = user_interacted.get(user_id, set())
        for hid in sorted(all_house_ids, key=lambda h: popular_score.get(h, 0.0), reverse=True):
            if hid in interacted or hid in rec:
                continue
            rec.append(hid)
            if len(rec) >= top_n:
                break
    return rec[:top_n]


def recommend_fusion(
    user_id,
    user_item,
    user_sim_df,
    user_interacted,
    all_house_ids,
    popular_score,
    top_n=10,
    sim_k=30,
    alpha=0.7,
):
    interacted = user_interacted.get(user_id, set())
    candidates = [hid for hid in all_house_ids if hid not in interacted]

    cf_scores = usercf_candidate_scores(user_id, user_item, user_sim_df, user_interacted, sim_k=sim_k)
    if cf_scores:
        cf_max = max(cf_scores.values())
    else:
        cf_max = 0.0

    fused = {}
    for hid in candidates:
        s_pop = popular_score.get(hid, 0.0)
        s_cf = cf_scores.get(hid, 0.0)
        if cf_max > 0:
            s_cf = s_cf / cf_max
        fused[hid] = alpha * s_cf + (1.0 - alpha) * s_pop

    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return [hid for hid, _ in ranked[:top_n]]


def evaluate(test_df, rec_fn, k):
    gt = test_df.groupby("user_id")["house_id"].first().to_dict()
    if not gt:
        return 0.0, 0.0, 0

    hits = 0
    ndcg = 0.0
    for uid, true_hid in gt.items():
        rec = rec_fn(uid, k)
        if true_hid in rec:
            hits += 1
            rank = rec.index(true_hid) + 1
            ndcg += 1.0 / np.log2(rank + 1)

    n = len(gt)
    return hits / n, ndcg / n, n


def write_source_recommendations(engine, source, test_users, rec_fn, top_n=10):
    rows = []
    for uid in test_users:
        rec = rec_fn(uid, top_n)
        for rank_pos, hid in enumerate(rec, start=1):
            score = (top_n - rank_pos + 1) / top_n
            rows.append({
                "user_id": int(uid),
                "house_id": int(hid),
                "score": round(float(score), 6),
                "source": source,
                "rank_pos": int(rank_pos),
            })

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM recommend_result WHERE source = :s"), {"s": source})
        if rows:
            conn.execute(text("""
                INSERT INTO recommend_result (user_id, house_id, score, source, rank_pos)
                VALUES (:user_id, :house_id, :score, :source, :rank_pos)
            """), rows)
    print(f"Wrote source={source}, rows={len(rows)}")


def main():
    engine = get_engine()
    train_df, test_df, house_df = load_data(engine)
    if train_df.empty or test_df.empty:
        print("Train/Test is empty. Please check views.")
        return

    user_item = build_user_item(train_df)
    user_sim_df = build_user_sim(user_item)
    popular_score = build_popular_score(train_df, house_df)
    all_house_ids = house_df["house_id"].tolist()
    user_interacted = get_user_interacted_map(train_df)
    test_users = test_df["user_id"].drop_duplicates().tolist()

    print(f"User-Item shape: {user_item.shape}")
    print(f"UserCF sim_k={USERCF_SIM_K}, Fusion alpha={FUSION_ALPHA}")
    print("-" * 72)

    def rec_pop(uid, top_n):
        return recommend_popular(uid, user_interacted, all_house_ids, popular_score, top_n=top_n)

    def rec_cf(uid, top_n):
        return recommend_usercf(
            uid, user_item, user_sim_df, user_interacted, all_house_ids, popular_score,
            top_n=top_n, sim_k=USERCF_SIM_K
        )

    def rec_fusion(uid, top_n):
        return recommend_fusion(
            uid, user_item, user_sim_df, user_interacted, all_house_ids, popular_score,
            top_n=top_n, sim_k=USERCF_SIM_K, alpha=FUSION_ALPHA
        )

    rows = []
    for k in K_LIST:
        hr_p, ndcg_p, n = evaluate(test_df, rec_pop, k)
        hr_c, ndcg_c, _ = evaluate(test_df, rec_cf, k)
        hr_f, ndcg_f, _ = evaluate(test_df, rec_fusion, k)
        rows.extend([
            {"model": "Popular", "K": k, "HR": hr_p, "NDCG": ndcg_p, "users": n},
            {"model": "UserCF", "K": k, "HR": hr_c, "NDCG": ndcg_c, "users": n},
            {"model": "Fusion(UserCF+Popular)", "K": k, "HR": hr_f, "NDCG": ndcg_f, "users": n},
        ])

    result_df = pd.DataFrame(rows)
    print("Evaluation result:")
    print(result_df.to_string(index=False))

    if WRITE_RESULTS:
        write_source_recommendations(engine, "popular", test_users, rec_pop, top_n=WRITE_TOP_N)
        write_source_recommendations(engine, "fusion", test_users, rec_fusion, top_n=WRITE_TOP_N)


if __name__ == "__main__":
    main()

