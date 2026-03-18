"""
fusion_alpha_search.py
Grid search for fusion weight alpha in:
    score = alpha * UserCF + (1 - alpha) * Popular

Evaluate on vw_interaction_train / vw_interaction_test:
- HR@5/10/20
- NDCG@5/10/20
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import create_engine

# ================== DB config ==================
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"
# ===============================================

# ================== Search config ==================
ALPHA_LIST = [round(x, 1) for x in np.arange(0.1, 1.0, 0.1)]  # 0.1 ~ 0.9
K_LIST = [5, 10, 20]
USERCF_SIM_K = 30
PRIMARY_METRIC_K = 10  # choose best alpha by HR@10 then NDCG@10
# ==================================================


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
    return train_df, test_df, house_df


def build_user_item(train_df):
    return train_df.pivot_table(
        index="user_id",
        columns="house_id",
        values="interaction_strength",
        aggfunc="sum",
        fill_value=0.0
    )


def build_user_sim(user_item):
    sim = cosine_similarity(user_item)
    return pd.DataFrame(sim, index=user_item.index, columns=user_item.index)


def build_popular_score(train_df, house_df):
    train_pop = (
        train_df.groupby("house_id")["interaction_strength"]
        .sum()
        .rename("train_strength")
        .reset_index()
    )
    pop = house_df.merge(train_pop, on="house_id", how="left")
    pop["train_strength"] = pop["train_strength"].fillna(0.0)
    pop["popular_score"] = 0.8 * pop["train_strength"] + 0.2 * np.log1p(pop["follow_count"])
    max_score = pop["popular_score"].max()
    if max_score > 0:
        pop["popular_score"] = pop["popular_score"] / max_score
    else:
        pop["popular_score"] = 0.0
    return dict(zip(pop["house_id"], pop["popular_score"]))


def get_user_interacted_map(train_df):
    return train_df.groupby("user_id")["house_id"].apply(set).to_dict()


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


def recommend_fusion(
    user_id,
    top_n,
    alpha,
    user_item,
    user_sim_df,
    user_interacted,
    all_house_ids,
    popular_score,
    sim_k=30,
):
    interacted = user_interacted.get(user_id, set())
    candidates = [hid for hid in all_house_ids if hid not in interacted]

    cf_scores = usercf_candidate_scores(user_id, user_item, user_sim_df, user_interacted, sim_k=sim_k)
    cf_max = max(cf_scores.values()) if cf_scores else 0.0

    fused = {}
    for hid in candidates:
        s_pop = popular_score.get(hid, 0.0)
        s_cf = cf_scores.get(hid, 0.0)
        if cf_max > 0:
            s_cf = s_cf / cf_max
        fused[hid] = alpha * s_cf + (1.0 - alpha) * s_pop

    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return [hid for hid, _ in ranked[:top_n]]


def evaluate_alpha(alpha, k, test_df, user_item, user_sim_df, user_interacted, all_house_ids, popular_score):
    gt = test_df.groupby("user_id")["house_id"].first().to_dict()
    if not gt:
        return 0.0, 0.0, 0

    hits = 0
    ndcg_sum = 0.0

    for uid, true_hid in gt.items():
        rec = recommend_fusion(
            user_id=uid,
            top_n=k,
            alpha=alpha,
            user_item=user_item,
            user_sim_df=user_sim_df,
            user_interacted=user_interacted,
            all_house_ids=all_house_ids,
            popular_score=popular_score,
            sim_k=USERCF_SIM_K,
        )
        if true_hid in rec:
            hits += 1
            rank = rec.index(true_hid) + 1
            ndcg_sum += 1.0 / np.log2(rank + 1)

    n = len(gt)
    return hits / n, ndcg_sum / n, n


def main():
    engine = get_engine()
    train_df, test_df, house_df = load_data(engine)
    if train_df.empty or test_df.empty:
        print("Train/Test is empty. Please check views first.")
        return

    user_item = build_user_item(train_df)
    user_sim_df = build_user_sim(user_item)
    popular_score = build_popular_score(train_df, house_df)
    user_interacted = get_user_interacted_map(train_df)
    all_house_ids = house_df["house_id"].tolist()

    print(f"Train interactions: {len(train_df)}")
    print(f"Test interactions: {len(test_df)}")
    print(f"User-Item shape: {user_item.shape}")
    print(f"sim_k={USERCF_SIM_K}")
    print("-" * 72)

    rows = []
    for alpha in ALPHA_LIST:
        for k in K_LIST:
            hr, ndcg, n = evaluate_alpha(
                alpha=alpha,
                k=k,
                test_df=test_df,
                user_item=user_item,
                user_sim_df=user_sim_df,
                user_interacted=user_interacted,
                all_house_ids=all_house_ids,
                popular_score=popular_score,
            )
            rows.append({
                "alpha": alpha,
                "K": k,
                "HR": hr,
                "NDCG": ndcg,
                "users": n,
            })

    result_df = pd.DataFrame(rows).sort_values(["K", "HR", "NDCG"], ascending=[True, False, False])
    print("Fusion alpha search result:")
    print(result_df.to_string(index=False))

    # Select best alpha by K=PRIMARY_METRIC_K
    sub = result_df[result_df["K"] == PRIMARY_METRIC_K].sort_values(["HR", "NDCG"], ascending=False)
    if sub.empty:
        print("No result for primary metric K.")
        return

    best = sub.iloc[0]
    print("\nBest alpha by HR@{} then NDCG@{}:".format(PRIMARY_METRIC_K, PRIMARY_METRIC_K))
    print(
        "alpha={:.1f}, HR@{}={:.4f}, NDCG@{}={:.4f}".format(
            best["alpha"], PRIMARY_METRIC_K, best["HR"], PRIMARY_METRIC_K, best["NDCG"]
        )
    )


if __name__ == "__main__":
    main()

