# -*- coding: utf-8 -*-
"""
transformer_multifeat_recommender_server.py
离线Excel训练版本（服务器）
"""

import os
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

warnings.filterwarnings("ignore")

# ================== 配置 ==================
SEED = 20260312

# 路径请用绝对路径，避免相对路径歧义
EXCEL_INPUT_PATH = "/root/gp_on_autodl/transformer_data.xlsx"
EXCEL_OUTPUT_PATH = "/root/gp_on_autodl/transformer_recommend_result.xlsx"
BEST_MODEL_PATH = "/root/gp_on_autodl/transformer_multifeat_best.pt"

MAX_LEN = 50
BATCH_SIZE = 512   # 显存不足改 256/128
EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-5

D_MODEL = 128
NHEAD = 4
NUM_LAYERS = 2
DROPOUT = 0.1

VAL_RATIO = 0.1
PATIENCE = 5
MIN_DELTA = 1e-4

TOPK_LIST = [5, 10, 20]
WRITE_TOP_N = 10   # <-- 明确在这里
# =========================================


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_str(x):
    if pd.isna(x):
        return "UNK"
    s = str(x).strip()
    return s if s else "UNK"


def load_data_from_excel(path):
    print(f"Input Excel: {path}")
    print(f"CWD: {os.getcwd()}")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到文件: {path}\n"
            f"当前目录: {os.getcwd()}\n"
            f"请确认 EXCEL_INPUT_PATH 使用绝对路径。"
        )

    train_df = pd.read_excel(path, sheet_name="train")
    test_df = pd.read_excel(path, sheet_name="test")
    train_df["interaction_time"] = pd.to_datetime(train_df["interaction_time"])
    test_df["interaction_time"] = pd.to_datetime(test_df["interaction_time"])
    return train_df, test_df


def build_maps_and_norm_stats(train_df, test_df):
    all_items = pd.concat([train_df["house_id"], test_df["house_id"]], ignore_index=True).dropna().unique().tolist()
    all_items = sorted(int(x) for x in all_items)

    item2idx = {hid: i + 1 for i, hid in enumerate(all_items)}  # 0 保留给 PAD
    idx2item = {i + 1: hid for i, hid in enumerate(all_items)}

    type_vals = [safe_str(x) for x in train_df["interaction_type"].fillna("UNK").tolist()]
    type2idx = {t: i + 1 for i, t in enumerate(sorted(set(type_vals)))}

    city_vals = [safe_str(x) for x in train_df["city"].tolist()]
    district_vals = [safe_str(x) for x in train_df["district"].tolist()]
    city2idx = {c: i + 1 for i, c in enumerate(sorted(set(city_vals)))}
    district2idx = {d: i + 1 for i, d in enumerate(sorted(set(district_vals)))}

    work = train_df.copy()
    work["tag_cnt"] = work["tags"].fillna("").astype(str).apply(lambda s: len([x for x in s.split(",") if x.strip()]))
    for c in ["price", "area", "bedrooms", "follow_count", "interaction_strength"]:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    num_cols = ["price", "area", "bedrooms", "follow_count", "interaction_strength", "tag_cnt"]
    means, stds = {}, {}
    for c in num_cols:
        m = float(work[c].fillna(0).mean())
        s = float(work[c].fillna(0).std())
        means[c] = m
        stds[c] = s if s > 1e-8 else 1.0

    return item2idx, idx2item, type2idx, city2idx, district2idx, means, stds


def normalize_num(row, means, stds):
    tag_cnt = len([x for x in str(row.get("tags", "")).split(",") if x.strip()])
    vals = {
        "price": row.get("price"),
        "area": row.get("area"),
        "bedrooms": row.get("bedrooms"),
        "follow_count": row.get("follow_count"),
        "interaction_strength": row.get("interaction_strength"),
        "tag_cnt": tag_cnt,
    }
    out = []
    for c in ["price", "area", "bedrooms", "follow_count", "interaction_strength", "tag_cnt"]:
        v = pd.to_numeric(vals[c], errors="coerce")
        if pd.isna(v):
            v = 0.0
        out.append((float(v) - means[c]) / stds[c])
    return out


def build_user_event_sequences(train_df, item2idx, type2idx, city2idx, district2idx, means, stds):
    seqs = {}
    for uid, g in train_df.groupby("user_id", sort=False):
        events = []
        for _, r in g.iterrows():
            hid = int(r["house_id"])
            item_idx = item2idx.get(hid, 0)
            if item_idx == 0:
                continue
            t_idx = type2idx.get(safe_str(r.get("interaction_type")), 0)
            c_idx = city2idx.get(safe_str(r.get("city")), 0)
            d_idx = district2idx.get(safe_str(r.get("district")), 0)
            num_vec = normalize_num(r, means, stds)
            events.append((item_idx, t_idx, c_idx, d_idx, num_vec, hid))
        if len(events) >= 2:
            seqs[int(uid)] = events
    return seqs


class MultiFeatSeqDataset(Dataset):
    def __init__(self, user_event_seqs, max_len=50):
        self.samples = []
        for _, seq in user_event_seqs.items():
            for i in range(1, len(seq)):
                inp = seq[:i]
                if len(inp) > max_len:
                    inp = inp[-max_len:]
                target_item_idx = seq[i][0]
                self.samples.append((inp, target_item_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, target = self.samples[idx]
        item_idx = torch.tensor([x[0] for x in seq], dtype=torch.long)
        type_idx = torch.tensor([x[1] for x in seq], dtype=torch.long)
        city_idx = torch.tensor([x[2] for x in seq], dtype=torch.long)
        district_idx = torch.tensor([x[3] for x in seq], dtype=torch.long)
        num_feat = torch.tensor([x[4] for x in seq], dtype=torch.float32)
        target = torch.tensor(target, dtype=torch.long)
        return item_idx, type_idx, city_idx, district_idx, num_feat, target


def collate_fn(batch):
    item_idx, type_idx, city_idx, district_idx, num_feat, target = zip(*batch)
    lengths = torch.tensor([len(x) for x in item_idx], dtype=torch.long)

    item_pad = nn.utils.rnn.pad_sequence(item_idx, batch_first=True, padding_value=0)
    type_pad = nn.utils.rnn.pad_sequence(type_idx, batch_first=True, padding_value=0)
    city_pad = nn.utils.rnn.pad_sequence(city_idx, batch_first=True, padding_value=0)
    district_pad = nn.utils.rnn.pad_sequence(district_idx, batch_first=True, padding_value=0)

    max_len = item_pad.size(1)
    num_dim = num_feat[0].size(1)
    num_pad = []
    for t in num_feat:
        if t.size(0) < max_len:
            pad = torch.zeros(max_len - t.size(0), num_dim, dtype=t.dtype)
            num_pad.append(torch.cat([t, pad], dim=0))
        else:
            num_pad.append(t)
    num_pad = torch.stack(num_pad, dim=0)
    target = torch.stack(target)
    return item_pad, type_pad, city_pad, district_pad, num_pad, lengths, target


class MultiFeatTransformer(nn.Module):
    def __init__(self, num_items, num_types, num_cities, num_districts, num_dim=6,
                 d_model=128, nhead=4, num_layers=2, dropout=0.1, max_len=50):
        super().__init__()
        d_item, d_type, d_city, d_district = 48, 16, 16, 16
        d_num = d_model - (d_item + d_type + d_city + d_district)

        self.item_emb = nn.Embedding(num_items, d_item, padding_idx=0)
        self.type_emb = nn.Embedding(num_types, d_type, padding_idx=0)
        self.city_emb = nn.Embedding(num_cities, d_city, padding_idx=0)
        self.district_emb = nn.Embedding(num_districts, d_district, padding_idx=0)
        self.num_proj = nn.Linear(num_dim, d_num)

        self.input_proj = nn.Linear(d_model, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_items)

    def forward(self, item_idx, type_idx, city_idx, district_idx, num_feat, lengths):
        bsz, seq_len = item_idx.shape
        pos = torch.arange(seq_len, device=item_idx.device).unsqueeze(0).expand(bsz, -1)

        x = torch.cat([
            self.item_emb(item_idx),
            self.type_emb(type_idx),
            self.city_emb(city_idx),
            self.district_emb(district_idx),
            self.num_proj(num_feat),
        ], dim=-1)

        x = self.input_proj(x) + self.pos_emb(pos)

        pad_mask = (item_idx == 0)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=item_idx.device, dtype=torch.bool), diagonal=1)

        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        h = self.norm(h)
        last_idx = (lengths - 1).clamp(min=0)
        h_last = h[torch.arange(bsz, device=item_idx.device), last_idx]
        logits = self.fc(h_last)
        return logits


def eval_loss(model, loader, device, criterion):
    model.eval()
    total_loss, total_cnt = 0.0, 0
    with torch.no_grad():
        for item_idx, type_idx, city_idx, district_idx, num_feat, lengths, target in loader:
            item_idx, type_idx, city_idx = item_idx.to(device), type_idx.to(device), city_idx.to(device)
            district_idx, num_feat = district_idx.to(device), num_feat.to(device)
            lengths, target = lengths.to(device), target.to(device)

            logits = model(item_idx, type_idx, city_idx, district_idx, num_feat, lengths)
            loss = criterion(logits, target)
            bs = item_idx.size(0)
            total_loss += loss.item() * bs
            total_cnt += bs
    return total_loss / max(total_cnt, 1)


def train_with_early_stopping(model, train_loader, val_loader, device):
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val = float("inf")
    wait = 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_cnt = 0.0, 0

        for item_idx, type_idx, city_idx, district_idx, num_feat, lengths, target in train_loader:
            item_idx, type_idx, city_idx = item_idx.to(device), type_idx.to(device), city_idx.to(device)
            district_idx, num_feat = district_idx.to(device), num_feat.to(device)
            lengths, target = lengths.to(device), target.to(device)

            optimizer.zero_grad()
            logits = model(item_idx, type_idx, city_idx, district_idx, num_feat, lengths)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()

            bs = item_idx.size(0)
            total_loss += loss.item() * bs
            total_cnt += bs

        train_loss = total_loss / max(total_cnt, 1)
        val_loss = eval_loss(model, val_loader, device, criterion)
        print(f"Epoch {ep}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val - MIN_DELTA:
            best_val = val_loss
            wait = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> save best model: {BEST_MODEL_PATH}")
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Early stopping triggered (patience={PATIENCE})")
                break

    if os.path.exists(BEST_MODEL_PATH):
        model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
        print("Loaded best model for evaluation.")


def build_eval_structs(train_df, test_df, item2idx, type2idx, city2idx, district2idx, means, stds):
    user_hist, user_interacted = {}, {}
    for uid, g in train_df.groupby("user_id", sort=False):
        events, interacted = [], set()
        for _, r in g.iterrows():
            hid = int(r["house_id"])
            item_idx = item2idx.get(hid, 0)
            if item_idx == 0:
                continue
            t_idx = type2idx.get(safe_str(r.get("interaction_type")), 0)
            c_idx = city2idx.get(safe_str(r.get("city")), 0)
            d_idx = district2idx.get(safe_str(r.get("district")), 0)
            num_vec = normalize_num(r, means, stds)
            events.append((item_idx, t_idx, c_idx, d_idx, num_vec, hid))
            interacted.add(hid)
        if events:
            user_hist[int(uid)] = events
            user_interacted[int(uid)] = interacted

    gt = test_df.groupby("user_id")["house_id"].first().to_dict()
    gt = {int(u): int(h) for u, h in gt.items()}
    return user_hist, user_interacted, gt


@torch.no_grad()
def recommend_for_user(model, uid, user_hist, user_interacted, item2idx, idx2item, device, top_n=10):
    hist = user_hist.get(uid, [])
    if not hist:
        return []

    hist = hist[-MAX_LEN:]
    item_idx = torch.tensor([[x[0] for x in hist]], dtype=torch.long, device=device)
    type_idx = torch.tensor([[x[1] for x in hist]], dtype=torch.long, device=device)
    city_idx = torch.tensor([[x[2] for x in hist]], dtype=torch.long, device=device)
    district_idx = torch.tensor([[x[3] for x in hist]], dtype=torch.long, device=device)
    num_feat = torch.tensor([[x[4] for x in hist]], dtype=torch.float32, device=device)
    lengths = torch.tensor([len(hist)], dtype=torch.long, device=device)

    logits = model(item_idx, type_idx, city_idx, district_idx, num_feat, lengths).squeeze(0)
    logits[0] = -1e9  # PAD

    for hid in user_interacted.get(uid, set()):
        idx = item2idx.get(hid)
        if idx is not None:
            logits[idx] = -1e9

    top_idx = torch.topk(logits, k=min(top_n, logits.size(0))).indices.tolist()
    return [idx2item[i] for i in top_idx if i in idx2item][:top_n]


def evaluate(model, user_hist, user_interacted, gt, item2idx, idx2item, device, k):
    hits, ndcg, users = 0, 0.0, 0
    for uid, true_hid in gt.items():
        rec = recommend_for_user(model, uid, user_hist, user_interacted, item2idx, idx2item, device, top_n=k)
        if not rec:
            continue
        users += 1
        if true_hid in rec:
            hits += 1
            rank = rec.index(true_hid) + 1
            ndcg += 1.0 / np.log2(rank + 1)
    if users == 0:
        return 0.0, 0.0, 0
    return hits / users, ndcg / users, users


def write_recommend_excel(model, user_hist, user_interacted, gt, item2idx, idx2item, device):
    rows = []
    for uid in gt.keys():
        rec = recommend_for_user(model, uid, user_hist, user_interacted, item2idx, idx2item, device, top_n=WRITE_TOP_N)
        for rank_pos, hid in enumerate(rec, start=1):
            score = (WRITE_TOP_N - rank_pos + 1) / WRITE_TOP_N
            rows.append({
                "user_id": int(uid),
                "house_id": int(hid),
                "score": round(float(score), 6),
                "source": "transformer",
                "rank_pos": int(rank_pos),
            })
    pd.DataFrame(rows).to_excel(EXCEL_OUTPUT_PATH, index=False)
    print(f"Wrote recommendation Excel: {EXCEL_OUTPUT_PATH}, rows={len(rows)}")


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_df, test_df = load_data_from_excel(EXCEL_INPUT_PATH)
    print(f"Train interactions: {len(train_df)}")
    print(f"Test interactions: {len(test_df)}")

    item2idx, idx2item, type2idx, city2idx, district2idx, means, stds = build_maps_and_norm_stats(train_df, test_df)
    user_event_seqs = build_user_event_sequences(train_df, item2idx, type2idx, city2idx, district2idx, means, stds)

    full_dataset = MultiFeatSeqDataset(user_event_seqs, max_len=MAX_LEN)
    print(f"Users in train seq: {len(user_event_seqs)}")
    print(f"Train samples(total): {len(full_dataset)}")
    if len(full_dataset) == 0:
        print("No train samples.")
        return

    val_size = max(1, int(len(full_dataset) * VAL_RATIO))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = MultiFeatTransformer(
        num_items=len(item2idx) + 1,
        num_types=len(type2idx) + 1,
        num_cities=len(city2idx) + 1,
        num_districts=len(district2idx) + 1,
        num_dim=6,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        max_len=MAX_LEN,
    ).to(device)

    print("Start training...")
    train_with_early_stopping(model, train_loader, val_loader, device)

    user_hist, user_interacted, gt = build_eval_structs(
        train_df, test_df, item2idx, type2idx, city2idx, district2idx, means, stds
    )

    print("-" * 72)
    print("Evaluation result:")
    for k in TOPK_LIST:
        hr, ndcg, users = evaluate(model, user_hist, user_interacted, gt, item2idx, idx2item, device, k)
        print(f"Transformer-MultiFeat | K={k:>2} | HR={hr:.4f} | NDCG={ndcg:.4f} | users={users}")

    write_recommend_excel(model, user_hist, user_interacted, gt, item2idx, idx2item, device)


if __name__ == "__main__":
    main()