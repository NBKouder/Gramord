4plus特征标准化优化

**优化后的 `evaluate.py`**

这个脚本在逻辑上做了一件重要的事情：**重新加载训练数据 -> 拟合 Scaler -> 用这个 Scaler 转换测试数据** -> 放入模型评估。

```
# 文件名: evaluate.py
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from sklearn.metrics import (
    roc_auc_score, 
    accuracy_score, 
    f1_score, 
    recall_score, 
    precision_score, 
    roc_curve, 
    precision_recall_curve, 
    auc,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import seaborn as sns

from model import Gramord

# --- 1. PairData 类 (必须与 train.py 完全一致) ---
class PairData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'drug_edge_index':
            return self.drug_x.size(0)
        if key == 'excipient_edge_index':
            return self.excipient_x.size(0)
        return super().__inc__(key, value, *args, **kwargs)

# --- 2. 随机种子 (必须与 train.py 完全一致) ---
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

# --- 3. 重建标准化器 (核心修改) ---
def get_scaler_and_transform_test(train_data, test_data):
    print("正在重建 StandardScaler (基于训练集)...")
    scaler = StandardScaler()
    
    # 1. 仅使用训练集数据拟合 (Fit on Train)
    all_train_mordred = []
    for data in train_data:
        all_train_mordred.append(data.drug_mordred)
        all_train_mordred.append(data.excipient_mordred)
    
    train_matrix = torch.cat(all_train_mordred, dim=0).numpy()
    scaler.fit(train_matrix)
    print(f"Scaler 重建完成。Mean[0]: {scaler.mean_[0]:.4f}")

    # 2. 将标准化应用到测试集 (Transform Test)
    print("正在转换测试集特征...")
    for data in test_data:
        # Drug
        d_feat = data.drug_mordred.numpy()
        d_scaled = scaler.transform(d_feat)
        data.drug_mordred = torch.tensor(d_scaled, dtype=torch.float)
        
        # Excipient
        e_feat = data.excipient_mordred.numpy()
        e_scaled = scaler.transform(e_feat)
        data.excipient_mordred = torch.tensor(e_scaled, dtype=torch.float)
        
    return test_data

def plot_curves(y_true, y_scores):
    """绘制并保存 ROC 和 PR 曲线"""
    plt.figure(figsize=(12, 5))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)
    
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('../outputs/plots/evaluation_curves_plus.png', dpi=300)
    print("\n 图表已保存为: evaluation_curves.png")
    return pr_auc

def main():
    # 1. 设置环境与种子 (确保复现)
    seed_everything(2025) 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. 加载数据
    print("Loading data...")
    if not os.path.exists('../data/processed/processed_gramord_data.pt'):
        print("错误: 找不到数据文件 processed_gramord_data.pt")
        return
    
    raw_data = torch.load('../data/processed/processed_gramord_data.pt')
    dataset = transform_data(raw_data)
    
    # 3. 划分数据集 (必须与 Train 逻辑一致)
    random.shuffle(dataset)
    n = len(dataset)
    train_split = int(n * 0.8)
    val_split = int(n * 0.9)
    
    # 获取 训练集(仅用于拟合Scaler) 和 测试集(用于评估)
    train_subset = dataset[:train_split]
    test_subset = dataset[val_split:]
    
    print(f"Train Set Size (for Scaler): {len(train_subset)}")
    print(f"Test Set Size (for Eval):    {len(test_subset)}")

    # 4. 执行标准化 (关键步骤！)
    test_subset = get_scaler_and_transform_test(train_subset, test_subset)

    # 5. 创建 DataLoader (记得加 follow_batch)
    follow_keys = ['drug_x', 'excipient_x']
    test_loader = DataLoader(test_subset, batch_size=32, shuffle=False, follow_batch=follow_keys)

    # 6. 加载模型
    print("Loading model...")
    if not os.path.exists('../outputs/models/best_gramord_model_plus.pth'):
        print(" 错误: 找不到模型权重 best_gramord_model_plus.pth")
        return

    # 获取维度
    mordred_dim = test_subset[0].drug_mordred.shape[1]
    model = Gramord(gcn_in_dim=10, mordred_in_dim=mordred_dim).to(device)
    
    # 加载权重
    model.load_state_dict(torch.load('../outputs/models/best_gramord_model_plus.pth', map_location=device))
    model.eval()

    # 7. 推理 (Inference)
    y_true = []
    y_scores = []
    y_preds = []

    print("Evaluating...")
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            
            logits = model(batch)
            probs = torch.sigmoid(logits).view(-1)
            
            y_true.extend(batch.y.view(-1).cpu().numpy())
            y_scores.extend(probs.cpu().numpy())
            y_preds.extend((probs > 0.5).float().cpu().numpy())

    # 8. 计算指标
    acc = accuracy_score(y_true, y_preds)
    rec = recall_score(y_true, y_preds)
    prec = precision_score(y_true, y_preds)
    f1 = f1_score(y_true, y_preds)
    
    try:
        roc_auc = roc_auc_score(y_true, y_scores)
    except:
        roc_auc = 0.0

    cm = confusion_matrix(y_true, y_preds)
    pr_auc = plot_curves(y_true, y_scores)

    # 9. 输出报告
    print("\n" + "="*35)
    print("       Gramord 最终评估报告 (Optimized)       ")
    print("="*35)
    print(f"Accuracy (准确率):    {acc:.4f}")
    print(f"Recall (召回率):      {rec:.4f}")
    print(f"Precision (精确率):   {prec:.4f}")
    print(f"F1-Score:            {f1:.4f}")
    print("-" * 35)
    print(f"ROC-AUC:             {roc_auc:.4f}")
    print(f"PR-AUC:              {pr_auc:.4f}")
    print("="*35)
    print("\nConfusion Matrix:")
    print(cm)
    if cm.shape == (2, 2):
        print(f" [TN: {cm[0][0]}, FP: {cm[0][1]}]")
        print(f" [FN: {cm[1][0]}, TP: {cm[1][1]}]")

if __name__ == "__main__":
    main()
```

输出：

```
===================================
       Gramord 最终评估报告 (Optimized)       
===================================
Accuracy (准确率):    0.9444
Recall (召回率):      0.3333
Precision (精确率):   0.6000
F1-Score:            0.4286
-----------------------------------
ROC-AUC:             0.8247
PR-AUC:              0.3143
===================================

Confusion Matrix:
[[133   2]
 [  6   3]]
 [TN: 133, FP: 2]
 [FN: 6, TP: 3]
```

![](G:\a-绿色农药\小分子自组装gramord\Gramord\Gramord_GCN\outputs\plots\evaluation_curves_plus.png)
