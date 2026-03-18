# # """
# # transformer_content_recommender.py
# # 基于内容特征的 Transformer 序列推荐模型
# # 处理未见过的类别（如新区域）并支持缺失值
# # """
# #
# # import pandas as pd
# # import numpy as np
# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # from torch.utils.data import Dataset, DataLoader
# # from sklearn.preprocessing import StandardScaler, OrdinalEncoder
# # from sklearn.model_selection import train_test_split
# # from sqlalchemy import create_engine
# # import warnings
# # warnings.filterwarnings('ignore')
# #
# # # ================== 数据库配置 ==================
# # MYSQL_HOST = 'localhost'
# # MYSQL_PORT = 3306
# # MYSQL_USER = 'root'
# # MYSQL_PASSWORD = ''   # 请修改
# # MYSQL_DATABASE = 'house_rec'
# # # ==============================================
# #
# # engine = create_engine(f'mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4')
# #
# # # 读取交互数据
# # print("读取交互数据...")
# # interactions = pd.read_sql("SELECT user_id, house_id, interaction_time FROM interaction ORDER BY user_id, interaction_time", engine)
# # print(f"交互记录数: {len(interactions)}")
# #
# # # 读取房源数据
# # print("读取房源数据...")
# # houses = pd.read_sql("SELECT house_id, price, area, bedrooms, district, tags FROM house", engine)
# # print(f"房源数: {len(houses)}")
# #
# # # 处理缺失值
# # houses['district'] = houses['district'].fillna('未知')
# # houses['bedrooms'] = houses['bedrooms'].fillna(0).astype(int)  # 将缺失卧室数设为0（表示未知）
# # houses['price'] = houses['price'].fillna(houses['price'].median())
# # houses['area'] = houses['area'].fillna(houses['area'].median())
# #
# # # 特征工程
# # # 1. 数值特征归一化
# # scaler_price = StandardScaler()
# # scaler_area = StandardScaler()
# # houses['price_scaled'] = scaler_price.fit_transform(houses[['price']])
# # houses['area_scaled'] = scaler_area.fit_transform(houses[['area']])
# #
# # # 2. 类别特征编码：区域 和 卧室数（卧室数作为类别）
# # # 对于区域，使用 OrdinalEncoder 处理未知类别
# # district_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
# # houses['district_encoded'] = district_encoder.fit_transform(houses[['district']]).astype(int)
# #
# # # 卧室数作为类别，可能有0（缺失）或1-6等
# # bedroom_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
# # houses['bedrooms_encoded'] = bedroom_encoder.fit_transform(houses[['bedrooms']]).astype(int)
# #
# # # 3. 标签处理（可选，这里简单处理为标签数量作为特征，或可做多热编码，但为了简化暂时忽略）
# # # 此处我们只使用数值和类别特征
# #
# # # 构建房源ID到特征向量的映射
# # # 特征向量 = [price_scaled, area_scaled, district_encoded, bedrooms_encoded]
# # feature_dim = 4  # 特征维度
# # house_id_to_features = {}
# # for _, row in houses.iterrows():
# #     house_id = row['house_id']
# #     feat = np.array([
# #         row['price_scaled'],
# #         row['area_scaled'],
# #         row['district_encoded'],
# #         row['bedrooms_encoded']
# #     ], dtype=np.float32)
# #     house_id_to_features[house_id] = feat
# #
# # # 建立房源ID到索引的映射（用于分类输出）
# # all_house_ids = houses['house_id'].tolist()
# # house2idx = {hid: i for i, hid in enumerate(all_house_ids)}
# # idx2house = {i: hid for hid, i in house2idx.items()}
# # num_items = len(all_house_ids)
# #
# # print(f"房源总数: {num_items}")
# #
# # # 构建用户行为序列
# # user_sequences = {}
# # for uid, group in interactions.groupby('user_id'):
# #     seq = group['house_id'].tolist()
# #     user_sequences[uid] = seq
# #
# # print(f"用户数: {len(user_sequences)}")
# #
# # # ================== 创建数据集 ==================
# # class SequenceDataset(Dataset):
# #     def __init__(self, user_sequences, house_id_to_features, max_len=20):
# #         self.samples = []  # 每个样本为 (input_feature_seq, target_house_idx)
# #         self.house_id_to_features = house_id_to_features
# #         self.max_len = max_len
# #         for uid, seq in user_sequences.items():
# #             if len(seq) < 2:
# #                 continue
# #             for i in range(1, len(seq)):
# #                 # 输入序列：前 i 个房源（若超过 max_len 则取最后 max_len 个）
# #                 input_seq = seq[:i]
# #                 if len(input_seq) > max_len:
# #                     input_seq = input_seq[-max_len:]
# #                 target = seq[i]
# #                 self.samples.append((input_seq, target))
# #
# #     def __len__(self):
# #         return len(self.samples)
# #
# #     def __getitem__(self, idx):
# #         input_seq, target = self.samples[idx]
# #         # 构建输入特征矩阵 (seq_len, feature_dim)
# #         feat_list = []
# #         for hid in input_seq:
# #             feat = self.house_id_to_features.get(hid, np.zeros(feature_dim, dtype=np.float32))
# #             feat_list.append(feat)
# #         input_feats = np.stack(feat_list, axis=0)  # (seq_len, feature_dim)
# #         target_idx = house2idx.get(target, 0)  # 如果目标房源不在映射中，默认0（理论上不会）
# #         return torch.tensor(input_feats, dtype=torch.float32), torch.tensor(target_idx, dtype=torch.long)
# #
# # # 划分数据集
# # dataset = SequenceDataset(user_sequences, house_id_to_features)
# # train_size = int(0.8 * len(dataset))
# # test_size = len(dataset) - train_size
# # train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
# # print(f"训练样本数: {train_size}, 测试样本数: {test_size}")
# #
# # # ================== 定义模型 ==================
# # class ContentTransformerRecommender(nn.Module):
# #     def __init__(self, feature_dim, num_items, d_model=64, nhead=4, num_layers=2, max_len=20):
# #         super().__init__()
# #         self.d_model = d_model
# #         # 输入特征线性变换到 d_model 维度
# #         self.input_proj = nn.Linear(feature_dim, d_model)
# #         # 位置编码
# #         self.pos_encoder = nn.Embedding(max_len, d_model)
# #         # Transformer 编码器
# #         encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
# #         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
# #         # 输出层：预测所有房源的得分
# #         self.fc = nn.Linear(d_model, num_items)
# #
# #     def forward(self, x):
# #         """
# #         x: (batch, seq_len, feature_dim)
# #         """
# #         seq_len = x.size(1)
# #         # 线性投影并加位置编码
# #         x = self.input_proj(x)  # (batch, seq_len, d_model)
# #         positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(x.size(0), -1)
# #         x = x + self.pos_encoder(positions)  # 加入位置编码
# #         # Transformer
# #         x = self.transformer(x)  # (batch, seq_len, d_model)
# #         # 取最后一个时间步
# #         x = x[:, -1, :]  # (batch, d_model)
# #         logits = self.fc(x)  # (batch, num_items)
# #         return logits
# #
# # # 超参数
# # FEATURE_DIM = feature_dim
# # D_MODEL = 64
# # NHEAD = 4
# # NUM_LAYERS = 2
# # MAX_LEN = 20
# # BATCH_SIZE = 32
# # EPOCHS = 10
# # LR = 0.001
# #
# # model = ContentTransformerRecommender(FEATURE_DIM, num_items, D_MODEL, NHEAD, NUM_LAYERS, MAX_LEN)
# # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # model.to(device)
# #
# # criterion = nn.CrossEntropyLoss()
# # optimizer = optim.Adam(model.parameters(), lr=LR)
# #
# # # 数据加载器
# # def collate_fn(batch):
# #     """
# #     batch 元素: (input_feats, target_idx)
# #     input_feats: (seq_len, feature_dim) 可变长度
# #     """
# #     feats_list, targets = zip(*batch)
# #     # 获取每个序列长度
# #     lengths = [f.shape[0] for f in feats_list]
# #     max_len = max(lengths)
# #     # 填充到相同长度（填充0）
# #     padded_feats = []
# #     for f in feats_list:
# #         pad_len = max_len - f.shape[0]
# #         if pad_len > 0:
# #             pad = torch.zeros(pad_len, f.shape[1], dtype=f.dtype)
# #             padded = torch.cat([f, pad], dim=0)
# #         else:
# #             padded = f
# #         padded_feats.append(padded)
# #     padded_feats = torch.stack(padded_feats, dim=0)  # (batch, max_len, feature_dim)
# #     targets = torch.stack(targets)
# #     return padded_feats, targets
# #
# # train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
# # test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
# #
# # # ================== 训练 ==================
# # print("开始训练...")
# # for epoch in range(EPOCHS):
# #     model.train()
# #     total_loss = 0
# #     for inputs, targets in train_loader:
# #         inputs, targets = inputs.to(device), targets.to(device)
# #         optimizer.zero_grad()
# #         outputs = model(inputs)
# #         loss = criterion(outputs, targets)
# #         loss.backward()
# #         optimizer.step()
# #         total_loss += loss.item()
# #     avg_loss = total_loss / len(train_loader)
# #     print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")
# #
# # # ================== 评估 ==================
# # def evaluate(model, test_loader, top_n=10):
# #     model.eval()
# #     hits = 0
# #     ndcg_sum = 0.0
# #     total = 0
# #     with torch.no_grad():
# #         for inputs, targets in test_loader:
# #             inputs, targets = inputs.to(device), targets.to(device)
# #             outputs = model(inputs)  # (batch, num_items)
# #             _, top_indices = torch.topk(outputs, top_n, dim=1)
# #             for i, target in enumerate(targets):
# #                 preds = top_indices[i].tolist()
# #                 if target.item() in preds:
# #                     hits += 1
# #                     rank = preds.index(target.item()) + 1
# #                     ndcg_sum += 1.0 / np.log2(rank + 1)
# #                 total += 1
# #     hr = hits / total if total else 0
# #     ndcg = ndcg_sum / total if total else 0
# #     print(f"\n评估结果 (Content Transformer, Top-{top_n}):")
# #     print(f"HR@{top_n} = {hr:.4f}")
# #     print(f"NDCG@{top_n} = {ndcg:.4f}")
# #     return hr, ndcg
# #
# # evaluate(model, test_loader, top_n=10)
#
# """
# transformer_content_recommender_improved.py
# 改进版：使用嵌入层处理类别特征，增加标签特征，更大模型
# """
#
# import pandas as pd
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import Dataset, DataLoader
# from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
# from sklearn.model_selection import train_test_split
# from sqlalchemy import create_engine
# from collections import Counter
# import warnings
# warnings.filterwarnings('ignore')
#
# # ================== 数据库配置 ==================
# MYSQL_HOST = 'localhost'
# MYSQL_PORT = 3306
# MYSQL_USER = 'root'
# MYSQL_PASSWORD = ''   # 请修改
# MYSQL_DATABASE = 'house_rec'
# # ==============================================
#
# engine = create_engine(f'mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4')
#
# # 读取交互数据
# print("读取交互数据...")
# interactions = pd.read_sql("SELECT user_id, house_id, interaction_time FROM interaction ORDER BY user_id, interaction_time", engine)
# print(f"交互记录数: {len(interactions)}")
#
# # 读取房源数据
# print("读取房源数据...")
# houses = pd.read_sql("SELECT house_id, price, area, bedrooms, district, tags FROM house", engine)
# print(f"房源数: {len(houses)}")
#
# # 处理缺失值
# houses['district'] = houses['district'].fillna('未知')
# houses['bedrooms'] = houses['bedrooms'].fillna(0).astype(int)
# houses['price'] = houses['price'].fillna(houses['price'].median())
# houses['area'] = houses['area'].fillna(houses['area'].median())
# houses['tags'] = houses['tags'].fillna('')
#
# # ================== 特征工程 ==================
# # 1. 数值特征归一化
# scaler_price = StandardScaler()
# scaler_area = StandardScaler()
# houses['price_scaled'] = scaler_price.fit_transform(houses[['price']])
# houses['area_scaled'] = scaler_area.fit_transform(houses[['area']])
#
# # 2. 区域编码：建立区域到整数的映射（用于嵌入层）
# distinct_districts = houses['district'].unique()
# district2idx = {d: i for i, d in enumerate(distinct_districts)}
# houses['district_idx'] = houses['district'].map(district2idx)
#
# # 3. 卧室数编码：建立卧室数到整数的映射
# distinct_bedrooms = sorted(houses['bedrooms'].unique())
# bedroom2idx = {b: i for i, b in enumerate(distinct_bedrooms)}
# houses['bedroom_idx'] = houses['bedrooms'].map(bedroom2idx)
#
# # 4. 标签处理：提取常见标签（取前20个高频标签）
# all_tags = houses['tags'].str.split(',').explode().str.strip()
# tag_counter = Counter(all_tags.dropna())
# top_tags = [tag for tag, _ in tag_counter.most_common(20)]
# print(f"前20个常见标签: {top_tags}")
#
# # 为每个房源生成多热标签向量 (20维)
# mlb = MultiLabelBinarizer(classes=top_tags)
# houses['tag_vector'] = houses['tags'].apply(lambda x: [t.strip() for t in x.split(',') if t.strip() in top_tags])
# tag_matrix = mlb.fit_transform(houses['tag_vector'])  # (num_houses, 20)
#
# # ================== 构建特征向量 ==================
# # 最终特征分为三部分：
# # - 数值特征 (price_scaled, area_scaled) -> 2维
# # - 类别索引 (district_idx, bedroom_idx) -> 用于嵌入
# # - 标签向量 -> 20维
# # 我们将这些组合成一个字典，便于模型处理
#
# feature_info = {
#     'num_features': ['price_scaled', 'area_scaled'],  # 2维
#     'cat_features': ['district_idx', 'bedroom_idx'],  # 类别索引
#     'tag_dim': 20
# }
#
# # 构建房源ID到特征数据的映射
# house_id_to_features = {}
# for i, row in houses.iterrows():
#     house_id = row['house_id']
#     num_feat = np.array([row['price_scaled'], row['area_scaled']], dtype=np.float32)
#     cat_feat = np.array([row['district_idx'], row['bedroom_idx']], dtype=np.int64)  # 注意类型为整数
#     tag_feat = tag_matrix[i].astype(np.float32)  # (20,)
#     house_id_to_features[house_id] = {
#         'num': num_feat,
#         'cat': cat_feat,
#         'tag': tag_feat
#     }
#
# # 建立房源ID到索引的映射（用于分类输出）
# all_house_ids = houses['house_id'].tolist()
# house2idx = {hid: i for i, hid in enumerate(all_house_ids)}
# idx2house = {i: hid for hid, i in house2idx.items()}
# num_items = len(all_house_ids)
#
# print(f"房源总数: {num_items}")
#
# # 构建用户行为序列
# user_sequences = {}
# for uid, group in interactions.groupby('user_id'):
#     seq = group['house_id'].tolist()
#     user_sequences[uid] = seq
#
# print(f"用户数: {len(user_sequences)}")
#
# # ================== 数据集 ==================
# class SequenceDataset(Dataset):
#     def __init__(self, user_sequences, house_id_to_features, max_len=20):
#         self.samples = []
#         self.house_id_to_features = house_id_to_features
#         self.max_len = max_len
#         for uid, seq in user_sequences.items():
#             if len(seq) < 2:
#                 continue
#             for i in range(1, len(seq)):
#                 input_seq = seq[:i]
#                 if len(input_seq) > max_len:
#                     input_seq = input_seq[-max_len:]
#                 target = seq[i]
#                 self.samples.append((input_seq, target))
#
#     def __len__(self):
#         return len(self.samples)
#
#     def __getitem__(self, idx):
#         input_seq, target = self.samples[idx]
#         # 收集序列中每个房源的特征
#         seq_num = []
#         seq_cat = []
#         seq_tag = []
#         for hid in input_seq:
#             feat = self.house_id_to_features.get(hid)
#             if feat is None:
#                 # 如果房源特征缺失，用零向量代替
#                 seq_num.append(np.zeros(2, dtype=np.float32))
#                 seq_cat.append(np.array([-1, -1], dtype=np.int64))
#                 seq_tag.append(np.zeros(20, dtype=np.float32))
#             else:
#                 seq_num.append(feat['num'])
#                 seq_cat.append(feat['cat'])
#                 seq_tag.append(feat['tag'])
#         # 堆叠成数组 (seq_len, *)
#         seq_num = np.stack(seq_num, axis=0)
#         seq_cat = np.stack(seq_cat, axis=0)
#         seq_tag = np.stack(seq_tag, axis=0)
#         target_idx = house2idx.get(target, 0)
#         return torch.tensor(seq_num, dtype=torch.float32), torch.tensor(seq_cat, dtype=torch.long), torch.tensor(seq_tag, dtype=torch.float32), torch.tensor(target_idx, dtype=torch.long)
#
# # 划分数据集
# dataset = SequenceDataset(user_sequences, house_id_to_features)
# train_size = int(0.8 * len(dataset))
# test_size = len(dataset) - train_size
# train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
# print(f"训练样本数: {train_size}, 测试样本数: {test_size}")
#
# # ================== 模型定义 ==================
# class ContentTransformerRecommender(nn.Module):
#     def __init__(self, num_numerical=2, num_districts=len(district2idx), num_bedrooms=len(bedroom2idx), tag_dim=20, d_model=128, nhead=4, num_layers=3, max_len=20, dropout=0.1):
#         super().__init__()
#         self.d_model = d_model
#         # 嵌入层
#         self.district_embed = nn.Embedding(num_districts, d_model // 4)
#         self.bedroom_embed = nn.Embedding(num_bedrooms, d_model // 4)
#         # 数值特征和标签特征线性投影
#         self.num_proj = nn.Linear(num_numerical, d_model // 4)
#         self.tag_proj = nn.Linear(tag_dim, d_model // 4)
#         # 合并后的特征再投影到 d_model
#         self.combine_proj = nn.Linear(d_model, d_model)  # 因为四个部分各 d_model/4，拼接后为 d_model
#
#         # 位置编码
#         self.pos_encoder = nn.Embedding(max_len, d_model)
#
#         # Transformer 编码器
#         encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # 输出层
#         self.fc = nn.Linear(d_model, num_items)
#
#     def forward(self, num, cat, tag):
#         """
#         num: (batch, seq_len, 2)
#         cat: (batch, seq_len, 2)  第一列为区域索引，第二列为卧室索引
#         tag: (batch, seq_len, 20)
#         """
#         # 对类别特征嵌入
#         district_emb = self.district_embed(cat[:, :, 0])  # (batch, seq_len, d_model/4)
#         bedroom_emb = self.bedroom_embed(cat[:, :, 1])    # (batch, seq_len, d_model/4)
#         # 投影数值和标签
#         num_proj = self.num_proj(num)                     # (batch, seq_len, d_model/4)
#         tag_proj = self.tag_proj(tag)                     # (batch, seq_len, d_model/4)
#         # 拼接所有特征
#         x = torch.cat([district_emb, bedroom_emb, num_proj, tag_proj], dim=-1)  # (batch, seq_len, d_model)
#         # 可选：加一层全连接融合
#         x = self.combine_proj(x)                           # (batch, seq_len, d_model)
#
#         # 位置编码
#         seq_len = x.size(1)
#         positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(x.size(0), -1)
#         x = x + self.pos_encoder(positions)
#
#         # Transformer
#         x = self.transformer(x)  # (batch, seq_len, d_model)
#         # 取最后一个时间步
#         x = x[:, -1, :]          # (batch, d_model)
#         logits = self.fc(x)      # (batch, num_items)
#         return logits
#
# # 超参数
# NUM_NUM = 2
# NUM_DISTRICTS = len(district2idx)
# NUM_BEDROOMS = len(bedroom2idx)
# TAG_DIM = 20
# D_MODEL = 128
# NHEAD = 4
# NUM_LAYERS = 3
# MAX_LEN = 20
# BATCH_SIZE = 32
# EPOCHS = 20
# LR = 0.001
# DROPOUT = 0.1
#
# model = ContentTransformerRecommender(NUM_NUM, NUM_DISTRICTS, NUM_BEDROOMS, TAG_DIM, D_MODEL, NHEAD, NUM_LAYERS, MAX_LEN, DROPOUT)
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# model.to(device)
#
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=LR)
#
# # 数据加载器
# def collate_fn(batch):
#     num_list, cat_list, tag_list, targets = zip(*batch)
#     # 获取序列长度
#     lengths = [n.shape[0] for n in num_list]
#     max_len = max(lengths)
#     # 填充
#     padded_num = []
#     padded_cat = []
#     padded_tag = []
#     for i in range(len(num_list)):
#         pad_len = max_len - lengths[i]
#         if pad_len > 0:
#             pad_num = torch.zeros(pad_len, NUM_NUM, dtype=num_list[i].dtype)
#             padded_num.append(torch.cat([num_list[i], pad_num], dim=0))
#             pad_cat = torch.zeros(pad_len, 2, dtype=cat_list[i].dtype)
#             padded_cat.append(torch.cat([cat_list[i], pad_cat], dim=0))
#             pad_tag = torch.zeros(pad_len, TAG_DIM, dtype=tag_list[i].dtype)
#             padded_tag.append(torch.cat([tag_list[i], pad_tag], dim=0))
#         else:
#             padded_num.append(num_list[i])
#             padded_cat.append(cat_list[i])
#             padded_tag.append(tag_list[i])
#     padded_num = torch.stack(padded_num, dim=0)
#     padded_cat = torch.stack(padded_cat, dim=0)
#     padded_tag = torch.stack(padded_tag, dim=0)
#     targets = torch.stack(targets)
#     return padded_num, padded_cat, padded_tag, targets
#
# train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
# test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
#
# # ================== 训练 ==================
# print("开始训练...")
# for epoch in range(EPOCHS):
#     model.train()
#     total_loss = 0
#     for num, cat, tag, targets in train_loader:
#         num, cat, tag, targets = num.to(device), cat.to(device), tag.to(device), targets.to(device)
#         optimizer.zero_grad()
#         outputs = model(num, cat, tag)
#         loss = criterion(outputs, targets)
#         loss.backward()
#         optimizer.step()
#         total_loss += loss.item()
#     avg_loss = total_loss / len(train_loader)
#     print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")
#
# # ================== 评估 ==================
# def evaluate(model, test_loader, top_n=10):
#     model.eval()
#     hits = 0
#     ndcg_sum = 0.0
#     total = 0
#     with torch.no_grad():
#         for num, cat, tag, targets in test_loader:
#             num, cat, tag, targets = num.to(device), cat.to(device), tag.to(device), targets.to(device)
#             outputs = model(num, cat, tag)
#             _, top_indices = torch.topk(outputs, top_n, dim=1)
#             for i, target in enumerate(targets):
#                 preds = top_indices[i].tolist()
#                 if target.item() in preds:
#                     hits += 1
#                     rank = preds.index(target.item()) + 1
#                     ndcg_sum += 1.0 / np.log2(rank + 1)
#                 total += 1
#     hr = hits / total if total else 0
#     ndcg = ndcg_sum / total if total else 0
#     print(f"\n评估结果 (Improved Content Transformer, Top-{top_n}):")
#     print(f"HR@{top_n} = {hr:.4f}")
#     print(f"NDCG@{top_n} = {ndcg:.4f}")
#     return hr, ndcg
#
# evaluate(model, test_loader, top_n=10)


"""
transformer_content_recommender_improved.py
改进版：使用嵌入层处理类别特征，增加标签特征，动态维度
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sqlalchemy import create_engine
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ================== 数据库配置 ==================
MYSQL_HOST = 'localhost'
MYSQL_PORT = 3306
MYSQL_USER = 'root'
MYSQL_PASSWORD = ''   # 请修改
MYSQL_DATABASE = 'house_rec'
# ==============================================

engine = create_engine(f'mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4')

# 读取交互数据
print("读取交互数据...")
interactions = pd.read_sql("SELECT user_id, house_id, interaction_time FROM interaction ORDER BY user_id, interaction_time", engine)
print(f"交互记录数: {len(interactions)}")

# 读取房源数据
print("读取房源数据...")
houses = pd.read_sql("SELECT house_id, price, area, bedrooms, district, tags FROM house", engine)
print(f"房源数: {len(houses)}")

# 处理缺失值
houses['district'] = houses['district'].fillna('未知')
houses['bedrooms'] = houses['bedrooms'].fillna(0).astype(int)
houses['price'] = houses['price'].fillna(houses['price'].median())
houses['area'] = houses['area'].fillna(houses['area'].median())
houses['tags'] = houses['tags'].fillna('')

# ================== 特征工程 ==================
# 1. 数值特征归一化
scaler_price = StandardScaler()
scaler_area = StandardScaler()
houses['price_scaled'] = scaler_price.fit_transform(houses[['price']])
houses['area_scaled'] = scaler_area.fit_transform(houses[['area']])

# 2. 区域编码：建立区域到整数的映射（用于嵌入层）
distinct_districts = houses['district'].unique()
district2idx = {d: i for i, d in enumerate(distinct_districts)}
houses['district_idx'] = houses['district'].map(district2idx)

# 3. 卧室数编码：建立卧室数到整数的映射
distinct_bedrooms = sorted(houses['bedrooms'].unique())
bedroom2idx = {b: i for i, b in enumerate(distinct_bedrooms)}
houses['bedroom_idx'] = houses['bedrooms'].map(bedroom2idx)

# 4. 标签处理：提取常见标签（取前20个高频标签，但实际可能不足20）
all_tags = houses['tags'].str.split(',').explode().str.strip()
tag_counter = Counter(all_tags.dropna())
top_tags = [tag for tag, _ in tag_counter.most_common(20)]
print(f"常见标签 (前{len(top_tags)}个): {top_tags}")
TAG_DIM = len(top_tags)  # 动态设置标签维度

# 为每个房源生成多热标签向量
mlb = MultiLabelBinarizer(classes=top_tags)
houses['tag_vector'] = houses['tags'].apply(lambda x: [t.strip() for t in x.split(',') if t.strip() in top_tags])
tag_matrix = mlb.fit_transform(houses['tag_vector'])  # (num_houses, TAG_DIM)

# ================== 构建特征向量 ==================
feature_info = {
    'num_features': ['price_scaled', 'area_scaled'],  # 2维
    'cat_features': ['district_idx', 'bedroom_idx'],  # 类别索引
    'tag_dim': TAG_DIM
}

# 构建房源ID到特征数据的映射
house_id_to_features = {}
for i, row in houses.iterrows():
    house_id = row['house_id']
    num_feat = np.array([row['price_scaled'], row['area_scaled']], dtype=np.float32)
    cat_feat = np.array([row['district_idx'], row['bedroom_idx']], dtype=np.int64)
    tag_feat = tag_matrix[i].astype(np.float32)  # (TAG_DIM,)
    house_id_to_features[house_id] = {
        'num': num_feat,
        'cat': cat_feat,
        'tag': tag_feat
    }

# 建立房源ID到索引的映射（用于分类输出）
all_house_ids = houses['house_id'].tolist()
house2idx = {hid: i for i, hid in enumerate(all_house_ids)}
idx2house = {i: hid for hid, i in house2idx.items()}
num_items = len(all_house_ids)

print(f"房源总数: {num_items}")

# 构建用户行为序列
user_sequences = {}
for uid, group in interactions.groupby('user_id'):
    seq = group['house_id'].tolist()
    user_sequences[uid] = seq

print(f"用户数: {len(user_sequences)}")

# ================== 数据集 ==================
class SequenceDataset(Dataset):
    def __init__(self, user_sequences, house_id_to_features, max_len=20):
        self.samples = []
        self.house_id_to_features = house_id_to_features
        self.max_len = max_len
        for uid, seq in user_sequences.items():
            if len(seq) < 2:
                continue
            for i in range(1, len(seq)):
                input_seq = seq[:i]
                if len(input_seq) > max_len:
                    input_seq = input_seq[-max_len:]
                target = seq[i]
                self.samples.append((input_seq, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        input_seq, target = self.samples[idx]
        # 收集序列中每个房源的特征
        seq_num = []
        seq_cat = []
        seq_tag = []
        for hid in input_seq:
            feat = self.house_id_to_features.get(hid)
            if feat is None:
                # 如果房源特征缺失，用零向量代替
                seq_num.append(np.zeros(2, dtype=np.float32))
                seq_cat.append(np.array([-1, -1], dtype=np.int64))
                seq_tag.append(np.zeros(TAG_DIM, dtype=np.float32))
            else:
                seq_num.append(feat['num'])
                seq_cat.append(feat['cat'])
                seq_tag.append(feat['tag'])
        # 堆叠成数组 (seq_len, *)
        seq_num = np.stack(seq_num, axis=0)
        seq_cat = np.stack(seq_cat, axis=0)
        seq_tag = np.stack(seq_tag, axis=0)
        target_idx = house2idx.get(target, 0)
        return torch.tensor(seq_num, dtype=torch.float32), torch.tensor(seq_cat, dtype=torch.long), torch.tensor(seq_tag, dtype=torch.float32), torch.tensor(target_idx, dtype=torch.long)

# 划分数据集
dataset = SequenceDataset(user_sequences, house_id_to_features)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
print(f"训练样本数: {train_size}, 测试样本数: {test_size}")

# ================== 模型定义 ==================
class ContentTransformerRecommender(nn.Module):
    def __init__(self, num_numerical=2, num_districts=len(district2idx), num_bedrooms=len(bedroom2idx), tag_dim=TAG_DIM, d_model=128, nhead=4, num_layers=3, max_len=20, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        # 嵌入层
        self.district_embed = nn.Embedding(num_districts, d_model // 4)
        self.bedroom_embed = nn.Embedding(num_bedrooms, d_model // 4)
        # 数值特征和标签特征线性投影
        self.num_proj = nn.Linear(num_numerical, d_model // 4)
        self.tag_proj = nn.Linear(tag_dim, d_model // 4)
        # 合并后的特征再投影到 d_model
        self.combine_proj = nn.Linear(d_model, d_model)  # 因为四个部分各 d_model/4，拼接后为 d_model

        # 位置编码
        self.pos_encoder = nn.Embedding(max_len, d_model)

        # Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出层
        self.fc = nn.Linear(d_model, num_items)

    def forward(self, num, cat, tag):
        """
        num: (batch, seq_len, num_numerical)
        cat: (batch, seq_len, 2)  第一列为区域索引，第二列为卧室索引
        tag: (batch, seq_len, tag_dim)
        """
        # 对类别特征嵌入
        district_emb = self.district_embed(cat[:, :, 0])  # (batch, seq_len, d_model/4)
        bedroom_emb = self.bedroom_embed(cat[:, :, 1])    # (batch, seq_len, d_model/4)
        # 投影数值和标签
        num_proj = self.num_proj(num)                     # (batch, seq_len, d_model/4)
        tag_proj = self.tag_proj(tag)                     # (batch, seq_len, d_model/4)
        # 拼接所有特征
        x = torch.cat([district_emb, bedroom_emb, num_proj, tag_proj], dim=-1)  # (batch, seq_len, d_model)
        # 可选：加一层全连接融合
        x = self.combine_proj(x)                           # (batch, seq_len, d_model)

        # 位置编码
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(x.size(0), -1)
        x = x + self.pos_encoder(positions)

        # Transformer
        x = self.transformer(x)  # (batch, seq_len, d_model)
        # 取最后一个时间步
        x = x[:, -1, :]          # (batch, d_model)
        logits = self.fc(x)      # (batch, num_items)
        return logits

# 超参数
NUM_NUM = 2
NUM_DISTRICTS = len(district2idx)
NUM_BEDROOMS = len(bedroom2idx)
D_MODEL = 128
NHEAD = 4
NUM_LAYERS = 3
MAX_LEN = 20
BATCH_SIZE = 32
EPOCHS = 20
LR = 0.001
DROPOUT = 0.1

model = ContentTransformerRecommender(NUM_NUM, NUM_DISTRICTS, NUM_BEDROOMS, TAG_DIM, D_MODEL, NHEAD, NUM_LAYERS, MAX_LEN, DROPOUT)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# 数据加载器
def collate_fn(batch):
    num_list, cat_list, tag_list, targets = zip(*batch)
    # 获取序列长度
    lengths = [n.shape[0] for n in num_list]
    max_len = max(lengths)
    # 填充
    padded_num = []
    padded_cat = []
    padded_tag = []
    for i in range(len(num_list)):
        pad_len = max_len - lengths[i]
        if pad_len > 0:
            pad_num = torch.zeros(pad_len, NUM_NUM, dtype=num_list[i].dtype)
            padded_num.append(torch.cat([num_list[i], pad_num], dim=0))
            pad_cat = torch.zeros(pad_len, 2, dtype=cat_list[i].dtype)
            padded_cat.append(torch.cat([cat_list[i], pad_cat], dim=0))
            pad_tag = torch.zeros(pad_len, TAG_DIM, dtype=tag_list[i].dtype)  # 使用正确的 TAG_DIM
            padded_tag.append(torch.cat([tag_list[i], pad_tag], dim=0))
        else:
            padded_num.append(num_list[i])
            padded_cat.append(cat_list[i])
            padded_tag.append(tag_list[i])
    padded_num = torch.stack(padded_num, dim=0)
    padded_cat = torch.stack(padded_cat, dim=0)
    padded_tag = torch.stack(padded_tag, dim=0)
    targets = torch.stack(targets)
    return padded_num, padded_cat, padded_tag, targets

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# ================== 训练 ==================
print("开始训练...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for num, cat, tag, targets in train_loader:
        num, cat, tag, targets = num.to(device), cat.to(device), tag.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(num, cat, tag)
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
        for num, cat, tag, targets in test_loader:
            num, cat, tag, targets = num.to(device), cat.to(device), tag.to(device), targets.to(device)
            outputs = model(num, cat, tag)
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
    print(f"\n评估结果 (Improved Content Transformer, Top-{top_n}):")
    print(f"HR@{top_n} = {hr:.4f}")
    print(f"NDCG@{top_n} = {ndcg:.4f}")
    return hr, ndcg

evaluate(model, test_loader, top_n=10)