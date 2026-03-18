# -*- coding: utf-8 -*-
"""
generate_interaction.py
为 user 表中的用户生成模拟交互数据，写入 interaction 表。
面向 1000 用户场景做了密度增强与分布优化。
"""

import pymysql
import random
import math
import json
from datetime import datetime, timedelta
from collections import Counter

# ================== 数据库配置 ==================
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"
# ==============================================

RANDOM_SEED = 20260312
random.seed(RANDOM_SEED)

# 基础行为权重（用于 interaction_strength 计算）
BASE_WEIGHT = {
    "view": 1.0,
    "favorite": 3.0,
    "appointment": 6.0,
    "contact": 8.0,
}

# ========= 可调参数（1000用户推荐配置） =========
DAYS_BACK = 60
LAMBDA_TIME_DECAY = 0.03  # 时间衰减

SESSION_PER_USER_RANGE = (6, 20)
EXPOSURE_PER_SESSION_RANGE = (15, 35)

HARD_NEGATIVE_RATIO = 0.10
MAX_EVENTS_PER_USER_HOUSE = 6
MAX_VIEW_PER_USER_HOUSE = 3

# 用户活跃分层：概率 + 总view范围
USER_ACTIVITY_BUCKETS = [
    ("low", 0.45, (20, 50)),
    ("mid", 0.40, (50, 120)),
    ("high", 0.15, (120, 220)),
]
# ==============================================


def db_conn():
    return pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DATABASE,
        charset="utf8mb4",
        autocommit=False,
    )


def get_houses():
    sql = """
    SELECT house_id, city, district, price, area, bedrooms, follow_count, tags, decoration
    FROM house
    """
    conn = db_conn()
    cur = conn.cursor(pymysql.cursors.DictCursor)
    cur.execute(sql)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


def get_users():
    sql = "SELECT user_id, preference FROM user"
    conn = db_conn()
    cur = conn.cursor(pymysql.cursors.DictCursor)
    cur.execute(sql)
    users = cur.fetchall()
    cur.close()
    conn.close()

    for u in users:
        p = u.get("preference")
        if not p:
            u["preference"] = {}
            continue

        if isinstance(p, dict):
            u["preference"] = p
            continue

        try:
            u["preference"] = json.loads(p)
        except Exception:
            u["preference"] = {}

    return users


def choose_activity_bucket():
    r = random.random()
    acc = 0.0
    for name, prob, view_rng in USER_ACTIVITY_BUCKETS:
        acc += prob
        if r <= acc:
            return name, view_rng
    return USER_ACTIVITY_BUCKETS[-1][0], USER_ACTIVITY_BUCKETS[-1][2]


def safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def house_match_score(pref, h):
    score = 1.0

    city = pref.get("city")
    if city and h.get("city") == city:
        score += 1.2

    districts = pref.get("districts") or []
    if isinstance(districts, str):
        districts = [districts]
    if districts and h.get("district") in districts:
        score += 0.8

    min_price = pref.get("min_price")
    max_price = pref.get("max_price")
    price = safe_float(h.get("price"))

    if min_price is not None and price >= safe_float(min_price):
        score += 0.4
    if max_price is not None and price <= safe_float(max_price):
        score += 0.6

    min_bedrooms = pref.get("min_bedrooms")
    bedrooms = h.get("bedrooms") or 0
    if min_bedrooms is not None:
        try:
            if bedrooms >= int(min_bedrooms):
                score += 0.5
        except Exception:
            pass

    # 热度弱加成
    follow = h.get("follow_count") or 0
    score += min(math.log1p(follow) / 5.0, 0.6)

    return max(score, 0.05)


def sigmoid(x):
    # 防溢出
    x = max(min(x, 20), -20)
    return 1.0 / (1.0 + math.exp(-x))


def weighted_sample_without_replacement(items, weights, k):
    """按权重无放回采样，减少重复采样带来的分布扭曲。"""
    if k <= 0 or not items:
        return []

    safe_weights = [max(float(w), 1e-9) for w in weights]

    # Efraimidis-Spirakis: key = U^(1/w), 取最大k个
    keyed = []
    for item, w in zip(items, safe_weights):
        u = random.random()
        keyed.append((u ** (1.0 / w), item))

    keyed.sort(key=lambda x: x[0], reverse=True)
    k = min(k, len(keyed))
    return [item for _, item in keyed[:k]]


def sample_house_candidates(houses, pref, n):
    """
    四路混合：
    - 偏好 60%
    - 热门 20%
    - 探索 10%
    - 反偏好(硬负样本) 10%
    """
    if not houses:
        return []

    n_pref = int(n * 0.6)
    n_hot = int(n * 0.2)
    n_explore = int(n * 0.1)
    n_neg = max(n - n_pref - n_hot - n_explore, 0)

    match_scores = [house_match_score(pref, h) for h in houses]
    pref_pool = weighted_sample_without_replacement(houses, match_scores, max(n_pref, 1))

    hot_weights = [1.0 + math.log1p((h.get("follow_count") or 0)) for h in houses]
    hot_pool = weighted_sample_without_replacement(houses, hot_weights, max(n_hot, 1))

    explore_k = min(max(n_explore, 1), len(houses)) if n_explore > 0 else 0
    explore_pool = random.sample(houses, k=explore_k) if explore_k > 0 else []

    if n_neg > 0:
        paired = list(zip(match_scores, houses))
        paired.sort(key=lambda x: x[0])  # 低匹配在前
        low_cnt = max(int(len(paired) * HARD_NEGATIVE_RATIO), n_neg, 1)
        low_pool = [h for _, h in paired[:low_cnt]]
        neg_pool = random.sample(low_pool, k=min(n_neg, len(low_pool)))
    else:
        neg_pool = []

    merged = pref_pool + hot_pool + explore_pool + neg_pool
    random.shuffle(merged)

    # 去重保序
    seen = set()
    uniq = []
    for h in merged:
        hid = h["house_id"]
        if hid not in seen:
            uniq.append(h)
            seen.add(hid)
        if len(uniq) >= n:
            break

    # 不足补齐
    if len(uniq) < n:
        rest = [h for h in houses if h["house_id"] not in seen]
        random.shuffle(rest)
        uniq.extend(rest[: n - len(uniq)])

    return uniq


def time_decay_factor(ts, now):
    days = (now - ts).total_seconds() / 86400.0
    return 0.7 + 0.3 * math.exp(-LAMBDA_TIME_DECAY * max(days, 0.0))


def duration_factor(duration):
    if duration is None:
        return 1.0
    return 1.0 + min(duration, 300) / 300.0 * 0.5


def compute_strength(interaction_type, ts, now, duration=None):
    base = BASE_WEIGHT[interaction_type]
    val = base * duration_factor(duration) * time_decay_factor(ts, now)
    return int(max(1, min(round(val), 10)))


def generate_user_events(user, houses, now):
    user_id = user["user_id"]
    pref = user["preference"] or {}

    _, view_rng = choose_activity_bucket()
    target_views = random.randint(*view_rng)

    sessions = random.randint(*SESSION_PER_USER_RANGE)
    views_per_session_base = max(1, target_views // sessions)

    events = []
    stage = {}      # house_id -> 0/1/2/3/4
    event_cnt = {}  # house_id -> total events for this user-house

    for _ in range(sessions):
        day_offset = min(int(random.expovariate(1 / 12)), DAYS_BACK)
        session_start = now - timedelta(
            days=day_offset,
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59),
        )

        expo_n = random.randint(*EXPOSURE_PER_SESSION_RANGE)
        expo_n = max(expo_n, views_per_session_base)
        candidates = sample_house_candidates(houses, pref, expo_n)

        t = session_start
        for h in candidates:
            hid = h["house_id"]

            # 限制同一user-house总事件次数
            if event_cnt.get(hid, 0) >= MAX_EVENTS_PER_USER_HOUSE:
                t += timedelta(seconds=random.randint(5, 40))
                continue

            score = house_match_score(pref, h)

            # view 概率
            p_view = sigmoid((score - 1.9) * 1.2) * 0.93
            if random.random() > p_view:
                t += timedelta(seconds=random.randint(5, 40))
                continue

            # 限制重复view
            if event_cnt.get(hid, 0) >= MAX_VIEW_PER_USER_HOUSE and stage.get(hid, 0) < 2:
                t += timedelta(seconds=random.randint(5, 40))
                continue

            duration = int(min(max(random.lognormvariate(4.0, 0.6), 8), 420))
            events.append((user_id, hid, "view", t, duration, None))
            stage[hid] = max(stage.get(hid, 0), 1)
            event_cnt[hid] = event_cnt.get(hid, 0) + 1

            # favorite
            p_fav = sigmoid((score - 2.0) * 1.4) * 0.65
            if stage[hid] < 2 and random.random() < p_fav:
                t_f = t + timedelta(seconds=random.randint(30, 600))
                events.append((user_id, hid, "favorite", t_f, None, None))
                stage[hid] = 2
                event_cnt[hid] = event_cnt.get(hid, 0) + 1

            # appointment
            p_app = sigmoid((score - 2.4) * 1.5) * 0.30
            if stage[hid] >= 2 and stage[hid] < 3 and random.random() < p_app:
                t_a = t + timedelta(hours=random.randint(1, 72))
                events.append((user_id, hid, "appointment", t_a, None, None))
                stage[hid] = 3
                event_cnt[hid] = event_cnt.get(hid, 0) + 1

            # contact（允许从favorite后直接触发）
            p_contact = sigmoid((score - 2.6) * 1.6) * 0.26
            if stage[hid] >= 2 and stage[hid] < 4 and random.random() < p_contact:
                t_c = t + timedelta(hours=random.randint(2, 96))
                events.append((user_id, hid, "contact", t_c, None, None))
                stage[hid] = 4
                event_cnt[hid] = event_cnt.get(hid, 0) + 1

            t += timedelta(seconds=random.randint(10, 120))

    # 排序后补 interaction_strength
    events.sort(key=lambda x: x[3])
    enriched = []
    for e in events:
        uid, hid, itype, ts, duration, _ = e
        strength = compute_strength(itype, ts, now, duration)
        enriched.append((uid, hid, itype, ts, duration, strength))

    return enriched


def generate_interactions(clear_existing=False):
    houses = get_houses()
    users = get_users()

    if not houses or not users:
        print("房源或用户为空，无法生成。")
        return

    now = datetime.now()
    all_events = []

    for u in users:
        all_events.extend(generate_user_events(u, houses, now))

    print(f"待写入交互记录: {len(all_events)}")
    type_counter = Counter([e[2] for e in all_events])
    print("行为分布:", dict(type_counter))

    conn = db_conn()
    cur = conn.cursor()

    try:
        if clear_existing:
            cur.execute("DELETE FROM interaction")

        insert_sql = """
        INSERT INTO interaction
        (user_id, house_id, interaction_type, interaction_time, duration, interaction_strength)
        VALUES (%s, %s, %s, %s, %s, %s)
        """
        cur.executemany(insert_sql, all_events)
        conn.commit()
        print(f"写入成功: {len(all_events)}")
    except Exception as e:
        conn.rollback()
        print("写入失败:", e)
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    # 首次重建建议 True；若要追加可改 False
    generate_interactions(clear_existing=True)