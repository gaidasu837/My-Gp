"""
transformer_recommender.py
基于 Transformer 的序列推荐模型（简化版）
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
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

# 读取交互数据
print("读取交互数据...")
interactions = pd.read_sql("SELECT user_id, house_id, interaction_time FROM interaction ORDER BY user_id, interaction_time", engine)
print(f"交互记录数: {len(interactions)}")

# 获取所有房源ID，用于建立索引
houses = pd.read_sql("SELECT house_id FROM house", engine)
all_house_ids = houses['house_id'].tolist()
house2idx = {hid: i for i, hid in enumerate(all_house_ids)}
idx2house = {i: hid for hid, i in house2idx.items()}
num_items = len(all_house_ids)
print(f"房源总数: {num_items}")

# ================== 构建用户行为序列 ==================
user_sequences = {}
for uid, group in interactions.groupby('user_id'):
    seq = group['house_id'].tolist()
    user_sequences[uid] = seq

print(f"用户数: {len(user_sequences)}")

# ================== 创建训练样本（滑动窗口） ==================
class SequenceDataset(Dataset):
    def __init__(self, user_sequences, max_len=20):
        self.samples = []
        for uid, seq in user_sequences.items():
            if len(seq) < 2:
                continue
            for i in range(1, len(seq)):
                # 输入序列为前 i 个（但限制最大长度）
                input_seq = seq[:i]
                if len(input_seq) > max_len:
                    input_seq = input_seq[-max_len:]
                target = seq[i]
                self.samples.append((input_seq, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        input_seq, target = self.samples[idx]
        # 将房源ID转为索引
        input_idx = [house2idx[hid] for hid in input_seq]
        target_idx = house2idx[target]
        return torch.tensor(input_idx, dtype=torch.long), torch.tensor(target_idx, dtype=torch.long)

# 划分训练集和测试集（按样本数）
dataset = SequenceDataset(user_sequences)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
print(f"训练样本数: {train_size}, 测试样本数: {test_size}")

# ================== 定义 Transformer 模型 ==================
class TransformerRecommender(nn.Module):
    def __init__(self, num_items, embed_dim=64, num_heads=4, num_layers=2, max_len=20):
        super().__init__()
        self.embedding = nn.Embedding(num_items, embed_dim)
        self.pos_encoder = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, num_items)

    def forward(self, x):
        # x: (batch, seq_len)
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(x.size(0), -1)
        x = self.embedding(x) + self.pos_encoder(positions)  # 加入位置编码
        x = self.transformer(x)  # (batch, seq_len, embed_dim)
        # 取最后一个时间步的输出
        x = x[:, -1, :]  # (batch, embed_dim)
        logits = self.fc(x)  # (batch, num_items)
        return logits

# 超参数
EMBED_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2
MAX_LEN = 20
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001

model = TransformerRecommender(num_items, EMBED_DIM, NUM_HEADS, NUM_LAYERS, MAX_LEN)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# 数据加载器
def collate_fn(batch):
    inputs, targets = zip(*batch)
    # 填充序列到相同长度
    padded_inputs = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=0)
    targets = torch.stack(targets)
    return padded_inputs, targets

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# ================== 训练 ==================
print("开始训练...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

# ================== 评估 ==================
def evaluate(model, test_loader, top_n=10):
    model.eval()
    hits = 0
    ndcg_sum = 0.0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)  # (batch, num_items)
            # 取 top_n 预测
            _, top_indices = torch.topk(outputs, top_n, dim=1)
            for i, target in enumerate(targets):
                preds = top_indices[i].tolist()
                if target.item() in preds:
                    hits += 1
                    rank = preds.index(target.item()) + 1
                    ndcg_sum += 1.0 / np.log2(rank + 1)
                total += 1
    hr = hits / total if total else 0
    ndcg = ndcg_sum / total if total else 0
    print(f"\n评估结果 (Transformer, Top-{top_n}):")
    print(f"HR@{top_n} = {hr:.4f}")
    print(f"NDCG@{top_n} = {ndcg:.4f}")
    return hr, ndcg

evaluate(model, test_loader, top_n=10)