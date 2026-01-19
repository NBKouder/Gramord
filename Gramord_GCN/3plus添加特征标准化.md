3plus添加特征标准化-——模型训练

**特征标准化 (Feature Scaling)**：

- 引入 `sklearn.preprocessing.StandardScaler`。
- **关键点**：必须遵循 "Fit on Train, Transform on All" 原则。即只利用训练集的数据计算均值和方差（防止数据泄露），然后将其应用到验证集和测试集。
- 由于药物和辅料都是分子，共享同一个 Encoder，我们将把训练集中的药物特征和辅料特征合并起来拟合 Scaler。

**早停策略 (Early Stopping)**：

- 设置 `patience`（耐心值）：如果验证集 AUC 在 X 个 Epoch 内没有提升，则提前终止训练，防止过拟合。

**增加 Epochs**：

- 将最大 Epoch 设为 200，配合早停策略使用。



```
# 在原来基础上增加了特征标准化 (StandardScaler) 以及早停 (Early Stopping) 功能

# 文件名: train.py
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import numpy as np
import random
import os
import copy

from model import Gramord

# --- 1. 自定义 PairData (保持不变，解决 Batching 报错) ---
class PairData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'drug_edge_index':
            return self.drug_x.size(0)
        if key == 'excipient_edge_index':
            return self.excipient_x.size(0)
        return super().__inc__(key, value, *args, **kwargs)

# --- 2. 早停类 (EarlyStopping) ---
class EarlyStopping:
    """早停策略：当验证集指标不再提升时停止训练"""
    def __init__(self, patience=20, verbose=False, delta=0, path='../outputs/models/best_gramord_model_plus.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path

    def __call__(self, val_auc, model):
        # 注意：这里我们监控 AUC，AUC 越大越好
        score = val_auc

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_auc, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_auc, model)
            self.counter = 0

    def save_checkpoint(self, val_auc, model):
        '''保存模型'''
        if self.verbose:
            print(f'Validation AUC increased ({self.best_score:.6f} --> {val_auc:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def transform_data(raw_list):
    pyg_list = []
    for item in raw_list:
        d = PairData(
            drug_x=item['drug_x'],
            drug_edge_index=item['drug_edge_index'],
            drug_mordred=item['drug_mordred'],
            excipient_x=item['excipient_x'],
            excipient_edge_index=item['excipient_edge_index'],
            excipient_mordred=item['excipient_mordred'],
            y=item['y']
        )
        pyg_list.append(d)
    return pyg_list

# --- 3. 特征标准化函数 ---
def scale_features(train_data, val_data, test_data):
    print("正在进行特征标准化 (StandardScaler)...")
    scaler = StandardScaler()
    
    # 1. 收集训练集中的所有 Mordred 特征用于拟合 (Fit)
    # 注意：药物和辅料应该处于同一特征空间，所以合并在一起 fit
    all_train_mordred = []
    for data in train_data:
        all_train_mordred.append(data.drug_mordred)
        all_train_mordred.append(data.excipient_mordred)
    
    # 拼接成大矩阵 [N_samples * 2, Feature_Dim]
    train_matrix = torch.cat(all_train_mordred, dim=0).numpy()
    
    # 拟合 Scaler
    scaler.fit(train_matrix)
    print(f"Scaler 拟合完成。均值: {scaler.mean_[:5]}... (展示前5个)")

    # 2. 定义转换函数
    def apply_transform(dataset):
        for data in dataset:
            # 转换 Drug
            d_feat = data.drug_mordred.numpy()
            d_scaled = scaler.transform(d_feat)
            data.drug_mordred = torch.tensor(d_scaled, dtype=torch.float)
            
            # 转换 Excipient
            e_feat = data.excipient_mordred.numpy()
            e_scaled = scaler.transform(e_feat)
            data.excipient_mordred = torch.tensor(e_scaled, dtype=torch.float)
        return dataset

    # 3. 应用到所有数据集 (Transform)
    train_data = apply_transform(train_data)
    val_data = apply_transform(val_data)
    test_data = apply_transform(test_data)
    
    return train_data, val_data, test_data

def train():
    seed_everything(2025)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载数据
    print("Loading data...")
    try:
        raw_data = torch.load('../data/processed/processed_gramord_data.pt')
    except FileNotFoundError:
        print("错误：找不到 processed_gramord_data.pt")
        return

    dataset = transform_data(raw_data)
    
    # 划分数据集 (8:1:1)
    random.shuffle(dataset)
    n = len(dataset)
    train_split = int(n * 0.8)
    val_split = int(n * 0.9)
    
    train_data = dataset[:train_split]
    val_data = dataset[train_split:val_split]
    test_data = dataset[val_split:]
    
    # --- 执行标准化 ---
    train_data, val_data, test_data = scale_features(train_data, val_data, test_data)
    
    print(f"Data split: Train {len(train_data)}, Val {len(val_data)}, Test {len(test_data)}")

    # DataLoader (保留 follow_batch)
    follow_keys = ['drug_x', 'excipient_x']
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, follow_batch=follow_keys)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False, follow_batch=follow_keys)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False, follow_batch=follow_keys)

    # 初始化模型
    # 这里的维度保持与 check_data 一致 (e.g., 10, 1826)
    # Scaler 不会改变特征维度，只会改变数值分布
    mordred_dim = train_data[0].drug_mordred.shape[1]
    model = Gramord(gcn_in_dim=10, mordred_in_dim=mordred_dim).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4) # 稍微调低 LR 以适应更长的训练
    criterion = nn.BCEWithLogitsLoss()

    # 初始化早停
    early_stopping = EarlyStopping(patience=25, verbose=True, path='../outputs/models/best_gramord_model_plus.pth')
    
    epochs = 200 # 增加 epoch
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            logits = model(batch)
            loss = criterion(logits.view(-1), batch.y.view(-1))
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        
        # 验证
        val_auc, val_acc, _ = evaluate(model, val_loader, device)
        
        print(f"Epoch {epoch+1:03d} | Loss: {avg_loss:.4f} | Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f}")
        
        # --- 调用早停策略 ---
        # EarlyStopping 会自动保存最佳模型
        early_stopping(val_auc, model)
        
        if early_stopping.early_stop:
            print("Early stopping triggered! ")
            break

    print("\nTraining Finished. Testing on Test Set...")
    # 加载早停策略保存的最佳模型
    model.load_state_dict(torch.load('../outputs/models/best_gramord_model_plus.pth'))
    test_auc, test_acc, cm = evaluate(model, test_loader, device)
    print(f"Test AUC: {test_auc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print("Confusion Matrix:")
    print(cm)

def evaluate(model, loader, device):
    model.eval()
    y_true = []
    y_scores = []
    y_pred = []
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probs = torch.sigmoid(logits).view(-1)
            
            y_true.extend(batch.y.view(-1).cpu().numpy())
            y_scores.extend(probs.cpu().numpy())
            y_pred.extend((probs > 0.5).float().cpu().numpy())
            
    try:
        auc = roc_auc_score(y_true, y_scores)
    except:
        auc = 0
        
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return auc, acc, cm

if __name__ == "__main__":
    train()
```

**运行训练**：

```
nohup python train_plus.py > ../outputs/logs/output_train_plus.log 2>&1 &
```

**监控进度**：

```
tail -f ../outputs/logs/output_train_plus.log
```



输出：

```
Training Finished. Testing on Test Set...
Test AUC: 0.8247
Test Accuracy: 0.9444
Confusion Matrix:
[[133   2]
 [  6   3]]
```