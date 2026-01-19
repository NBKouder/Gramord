# 文件名: train.py
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
import numpy as np
import random
import os

from model import Gramord


class PairData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        # 告诉 DataLoader：drug_edge_index 应该根据 drug_x 的节点数量进行累加
        if key == 'drug_edge_index':
            return self.drug_x.size(0)
        # 告诉 DataLoader：excipient_edge_index 应该根据 excipient_x 的节点数量进行累加
        if key == 'excipient_edge_index':
            return self.excipient_x.size(0)
        # 其他属性（如 mordred）使用默认行为
        return super().__inc__(key, value, *args, **kwargs)
    

# --- 设置随机种子以保证复现性 ---
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

    

# --- 自定义数据转换 ---
# 我们需要将 list of dicts 转换为 list of PyG Data objects
# 这样 DataLoader 才能正确地对 Graph 进行 Batch 处理
def transform_data(raw_list):
    pyg_list = []
    for item in raw_list:
        # 创建一个 Data 对象，把所有属性都塞进去
        # PyG 会自动识别以 "_index" 结尾的键作为图连接关系进行增量 Batching
        # PyG 会自动识别以 "_x" 结尾的键作为节点特征，生成对应的 _batch 向量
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

def train():
    seed_everything(2025)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 加载数据
    print("Loading data...")
    raw_data = torch.load('../data/processed/processed_gramord_data.pt')
    dataset = transform_data(raw_data)
    
    # 2. 划分数据集 (8:1:1)
    random.shuffle(dataset)
    n = len(dataset)
    train_split = int(n * 0.8)
    val_split = int(n * 0.9)
    
    train_data = dataset[:train_split]
    val_data = dataset[train_split:val_split]
    test_data = dataset[val_split:]
    
    # 3. 创建 DataLoader
    # batch_size 稍微大一点可以稳定 BN 层（如果有）
    # 添加 follow_batch 参数
    follow_keys = ['drug_x', 'excipient_x']
    
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, follow_batch=follow_keys)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False, follow_batch=follow_keys)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False, follow_batch=follow_keys)
    
    print(f"Data split: Train {len(train_data)}, Val {len(val_data)}, Test {len(test_data)}")

    # 4. 初始化模型
    # 这里填入我们 check_data.py 得到的数值
    model = Gramord(gcn_in_dim=10, mordred_in_dim=1826).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss() # 结合了 Sigmoid 和 BCELoss，数值更稳定

    # 5. 训练循环
    best_auc = 0
    epochs = 100
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            logits = model(batch) # Forward
            loss = criterion(logits.view(-1), batch.y.view(-1))
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        
        # --- 验证环节 ---
        val_auc, val_acc, _ = evaluate(model, val_loader, device)
        
        print(f"Epoch {epoch+1:03d} | Loss: {avg_loss:.4f} | Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f}")
        
        # 保存最佳模型
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), '../outputs/models/best_gramord_model.pth')
            print("  >>> Best model saved!")

    print("\nTraining Finished. Testing on Test Set...")
    # 加载最佳权重进行测试
    model.load_state_dict(torch.load('../outputs/models/best_gramord_model.pth'))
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
        auc = 0 # 只有一个类别时无法计算AUC
        
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return auc, acc, cm

if __name__ == "__main__":
    train()