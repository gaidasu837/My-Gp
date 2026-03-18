"""
transformer_seq_recommender_v2.py

Transformer sequence recommender with unified evaluation protocol:
- Train data: vw_interaction_train
- Test data:  vw_interaction_test
- Metrics: HR@5/10/20, NDCG@5/10/20 (user-level)

Optional:
- write top-N recommendations to recommend_result with source='transformer'
"""

import warnings
warnings.filterwarnings("ignore")

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sqlalchemy import create_engine, text


# ================== DB config ==================
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "house_rec"
# ===============================================

# ================== Runtime config ==================
SEED = 20260312
MAX_LEN = 50
BATCH_SIZE = 256
EPOCHS = 8
LR = 1e-3
WEIGHT_DECAY = 1e-5

D_MODEL = 128
NHEAD = 4
NUM_LAYERS = 2
DROPOUT = 0.1

TOPK_LIST = [5, 10, 20]
WRITE_RESULTS = True
WRITE_TOP_N = 10
WRITE_SOURCE = "transformer"
# ===================================================


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_engine():
    url = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
    )
    return create_engine(url)


def load_data(engine):
    train_sql = """
    SELECT user_id, house_id, interaction_time
    FROM vw_interaction_train
    ORDER BY user_id, interaction_time
    """
    test_sql = """
    SELECT user_id, house_id, interaction_time
    FROM vw_interaction_test
    """
    train_df = pd.read_sql(train_sql, engine)
    test_df = pd.read_sql(test_sql, engine)
    train_df["interaction_time"] = pd.to_datetime(train_df["interaction_time"])
    test_df["interaction_time"] = pd.to_datetime(test_df["interaction_time"])
    return train_df, test_df


def build_mappings(train_df, test_df):
    all_items = pd.concat([train_df["house_id"], test_df["house_id"]], ignore_index=True).dropna().unique().tolist()
    all_items = sorted(int(x) for x in all_items)

    # 0 reserved for PAD
    item2idx = {hid: i + 1 for i, hid in enumerate(all_items)}
    idx2item = {i + 1: hid for i, hid in enumerate(all_items)}
    num_items = len(all_items) + 1
    return item2idx, idx2item, num_items


def build_user_sequences(train_df, item2idx):
    user_seq = {}
    for uid, g in train_df.groupby("user_id", sort=False):
        seq = [item2idx[int(h)] for h in g["house_id"].tolist() if int(h) in item2idx]
        if len(seq) >= 2:
            user_seq[int(uid)] = seq
    return user_seq


class SeqTrainDataset(Dataset):
    def __init__(self, user_seq, max_len=50):
        self.samples = []
        for _, seq in user_seq.items():
            # next-item samples: seq[:i] -> seq[i]
            for i in range(1, len(seq)):
                inp = seq[:i]
                if len(inp) > max_len:
                    inp = inp[-max_len:]
                tgt = seq[i]
                self.samples.append((inp, tgt))
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, tgt = self.samples[idx]
        return torch.tensor(seq, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


def collate_fn(batch):
    seqs, tgts = zip(*batch)
    lengths = torch.tensor([len(x) for x in seqs], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
    tgts = torch.stack(tgts)
    return padded, lengths, tgts


class SeqTransformer(nn.Module):
    def __init__(self, num_items, d_model=128, nhead=4, num_layers=2, dropout=0.1, max_len=50):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, d_model, padding_idx=0)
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
        self.max_len = max_len

    def forward(self, x, lengths):
        # x: [B, T], 0 is PAD
        bsz, seq_len = x.shape
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
        h = self.item_emb(x) + self.pos_emb(pos)

        pad_mask = (x == 0)  # True means ignore
        # causal mask: forbid attending to future positions
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )

        h = self.encoder(h, mask=causal_mask, src_key_padding_mask=pad_mask)
        h = self.norm(h)

        # gather hidden at each sequence last valid position
        last_idx = (lengths - 1).clamp(min=0)
        h_last = h[torch.arange(bsz, device=x.device), last_idx]
        logits = self.fc(h_last)
        return logits


def train_model(model, loader, device):
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    model.train()
    for ep in range(1, EPOCHS + 1):
        total_loss = 0.0
        total_cnt = 0
        for x, lengths, y in loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            bs = x.size(0)
            total_loss += loss.item() * bs
            total_cnt += bs
        print(f"Epoch {ep}/{EPOCHS} | Loss={total_loss / max(total_cnt, 1):.4f}")


def build_eval_inputs(train_df, test_df, item2idx):
    # user history (for inference)
    user_hist = train_df.groupby("user_id")["house_id"].apply(list).to_dict()
    user_hist_idx = {}
    for uid, hist in user_hist.items():
        seq = [item2idx[int(h)] for h in hist if int(h) in item2idx]
        if seq:
            user_hist_idx[int(uid)] = seq

    # user interacted set (for filtering)
    user_interacted = train_df.groupby("user_id")["house_id"].apply(set).to_dict()
    user_interacted = {int(u): set(int(x) for x in s) for u, s in user_interacted.items()}

    # ground truth
    gt = test_df.groupby("user_id")["house_id"].first().to_dict()
    gt = {int(u): int(h) for u, h in gt.items()}
    return user_hist_idx, user_interacted, gt


@torch.no_grad()
def recommend_for_user(model, uid, user_hist_idx, user_interacted, item2idx, idx2item, device, top_n=10):
    seq = user_hist_idx.get(uid, [])
    if not seq:
        return []
    seq = seq[-MAX_LEN:]
    x = torch.tensor([seq], dtype=torch.long, device=device)
    lengths = torch.tensor([len(seq)], dtype=torch.long, device=device)
    logits = model(x, lengths).squeeze(0)  # [num_items]

    # remove PAD
    logits[0] = -1e9

    # filter already interacted houses
    interacted = user_interacted.get(uid, set())
    for hid in interacted:
        idx = item2idx.get(hid)
        if idx is not None:
            logits[idx] = -1e9

    top_idx = torch.topk(logits, k=min(top_n, logits.size(0))).indices.tolist()
    rec_hids = [idx2item[i] for i in top_idx if i in idx2item]
    return rec_hids[:top_n]


def evaluate(model, user_hist_idx, user_interacted, gt, item2idx, idx2item, device, top_n):
    hits = 0
    ndcg = 0.0
    users = 0
    for uid, true_hid in gt.items():
        rec = recommend_for_user(
            model, uid, user_hist_idx, user_interacted, item2idx, idx2item, device, top_n=top_n
        )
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


def write_recommend_result(engine, model, user_hist_idx, user_interacted, gt, item2idx, idx2item, device):
    rows = []
    for uid in gt.keys():
        rec = recommend_for_user(
            model, uid, user_hist_idx, user_interacted, item2idx, idx2item, device, top_n=WRITE_TOP_N
        )
        for rank_pos, hid in enumerate(rec, start=1):
            score = (WRITE_TOP_N - rank_pos + 1) / WRITE_TOP_N
            rows.append(
                {
                    "user_id": int(uid),
                    "house_id": int(hid),
                    "score": round(float(score), 6),
                    "source": WRITE_SOURCE,
                    "rank_pos": int(rank_pos),
                }
            )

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
                rows,
            )
    print(f"Wrote source={WRITE_SOURCE}, rows={len(rows)}")


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    engine = get_engine()
    train_df, test_df = load_data(engine)
    print(f"Train interactions: {len(train_df)}")
    print(f"Test interactions: {len(test_df)}")

    if train_df.empty or test_df.empty:
        print("Train/Test is empty. Please check views.")
        return

    item2idx, idx2item, num_items = build_mappings(train_df, test_df)
    print(f"Num items(with PAD): {num_items}")

    user_seq = build_user_sequences(train_df, item2idx)
    dataset = SeqTrainDataset(user_seq, max_len=MAX_LEN)
    print(f"Train samples: {len(dataset)}")
    if len(dataset) == 0:
        print("No train samples.")
        return

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    model = SeqTransformer(
        num_items=num_items,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        max_len=MAX_LEN,
    ).to(device)

    print("Start training Transformer...")
    train_model(model, loader, device)

    user_hist_idx, user_interacted, gt = build_eval_inputs(train_df, test_df, item2idx)
    print("-" * 72)
    print("Evaluation result:")
    for k in TOPK_LIST:
        hr, ndcg, users = evaluate(
            model, user_hist_idx, user_interacted, gt, item2idx, idx2item, device, top_n=k
        )
        print(f"Transformer | K={k:>2} | HR={hr:.4f} | NDCG={ndcg:.4f} | users={users}")

    if WRITE_RESULTS:
        write_recommend_result(
            engine, model, user_hist_idx, user_interacted, gt, item2idx, idx2item, device
        )


if __name__ == "__main__":
    main()

