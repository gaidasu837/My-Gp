import os
import json
import re
import time
import random
import requests
import pymysql
from urllib.parse import urlparse

MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DB = "house_rec"

SAVE_DIR = r"D:\GP\backend\media\houses"
MAX_HOUSES = 0  # 0 表示全部；可先改 100 做测试

UA_LIST = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
]

os.makedirs(SAVE_DIR, exist_ok=True)


def normalize_url(u: str) -> str:
    if not u:
        return ""
    u = u.strip()
    if not u:
        return ""
    if u.startswith("//"):
        return "https:" + u
    return u


def parse_image_urls(raw):
    if not raw:
        return []
    if isinstance(raw, list):
        return [normalize_url(x) for x in raw if x]
    if isinstance(raw, dict):
        return [normalize_url(str(v)) for v in raw.values() if v]

    s = str(raw).strip()
    if not s:
        return []

    # 尝试 JSON
    for candidate in (s, s.replace("'", '"')):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return [normalize_url(x) for x in parsed if x]
        except Exception:
            pass

    # 逗号分隔兜底
    return [normalize_url(x) for x in s.split(",") if x.strip()]


def guess_ext(url, content_type):
    ct = (content_type or "").lower()
    if "jpeg" in ct or "jpg" in ct:
        return ".jpg"
    if "png" in ct:
        return ".png"
    if "webp" in ct:
        return ".webp"
    if "gif" in ct:
        return ".gif"

    path = urlparse(url).path.lower()
    m = re.search(r"\.(jpg|jpeg|png|webp|gif)$", path)
    if m:
        ext = m.group(1)
        return ".jpg" if ext == "jpeg" else f".{ext}"
    return ".jpg"


def download_one(url, file_path):
    headers = {"User-Agent": random.choice(UA_LIST), "Referer": "https://www.ke.com/"}
    resp = requests.get(url, headers=headers, timeout=12)
    resp.raise_for_status()
    with open(file_path, "wb") as f:
        f.write(resp.content)
    return resp.headers.get("Content-Type", "")


def main():
    conn = pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DB,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=False,
    )
    cur = conn.cursor()

    cur.execute("SELECT house_id, image_urls, local_cover_url FROM house ORDER BY house_id")
    rows = cur.fetchall()
    if MAX_HOUSES > 0:
        rows = rows[:MAX_HOUSES]

    ok, skip, fail = 0, 0, 0

    for r in rows:
        house_id = r["house_id"]

        # 已有本地封面就跳过
        if r.get("local_cover_url"):
            skip += 1
            continue

        urls = parse_image_urls(r.get("image_urls"))
        if not urls:
            fail += 1
            continue

        first = urls[0]
        if not first.startswith("http"):
            fail += 1
            continue

        try:
            # 先临时下载，获取 content-type 再定后缀
            tmp_path = os.path.join(SAVE_DIR, f"{house_id}.tmp")
            ctype = download_one(first, tmp_path)
            ext = guess_ext(first, ctype)
            final_name = f"{house_id}{ext}"
            final_path = os.path.join(SAVE_DIR, final_name)

            if os.path.exists(final_path):
                os.remove(final_path)
            os.replace(tmp_path, final_path)

            local_url = f"/media/houses/{final_name}"
            cur.execute(
                "UPDATE house SET local_cover_url=%s WHERE house_id=%s",
                (local_url, house_id),
            )
            ok += 1
        except Exception:
            fail += 1

        if (ok + fail + skip) % 100 == 0:
            conn.commit()
        time.sleep(0.05)

    conn.commit()
    cur.close()
    conn.close()

    print(f"完成: 成功={ok}, 跳过={skip}, 失败={fail}")


if __name__ == "__main__":
    main()