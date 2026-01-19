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
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import seaborn as sns

from model import Gramord

# --- 1. 必须重新定义 PairData (与 train.py 保持一致) ---
class PairData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'drug_edge_index':
            return self.drug_x.size(0)
        if key == 'excipient_edge_index':
            return self.excipient_x.size(0)
        return super().__inc__(key, value, *args, **kwargs)

# --- 2. 必须使用相同的随机种子以复现测试集划分 ---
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

def plot_curves(y_true, y_scores):
    """绘制 ROC 和 PR 曲线并保存"""
    plt.figure(figsize=(12, 5))

    # --- 1. ROC Curve ---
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

    # --- 2. Precision-Recall Curve ---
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
    plt.savefig('../outputs/plots/evaluation_curves.png', dpi=300)
    print("\n 图表已保存为: evaluation_curves.png")
    return pr_auc

def main():
    # 1. 设置环境与种子 (确保 Test Set 与训练时一致)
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
    
    # 3. 划分数据集 (复现 train.py 的逻辑)
    random.shuffle(dataset)
    n = len(dataset)
    train_split = int(n * 0.8)
    val_split = int(n * 0.9)
    
    # 获取测试集
    test_data = dataset[val_split:]
    print(f"Test Set Size: {len(test_data)}")

    # 4. 创建 DataLoader (别忘了 follow_batch!)
    follow_keys = ['drug_x', 'excipient_x']
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False, follow_batch=follow_keys)

    # 5. 加载模型
    print("Loading model...")
    if not os.path.exists('../outputs/models/best_gramord_model.pth'):
        print("错误: 找不到模型权重 best_gramord_model.pth，请先运行 train.py")
        return

    # 确保这里的参数与 model.py / check_data.py 一致
    model = Gramord(gcn_in_dim=10, mordred_in_dim=1826).to(device)
    model.load_state_dict(torch.load('../outputs/models/best_gramord_model.pth', map_location=device))
    model.eval()

    # 6. 推理 (Inference)
    y_true = []
    y_scores = []  # 概率值 (0~1)
    y_preds = []   # 类别值 (0或1)

    print("Evaluating...")
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            
            # 前向传播
            logits = model(batch)
            probs = torch.sigmoid(logits).view(-1)
            
            y_true.extend(batch.y.view(-1).cpu().numpy())
            y_scores.extend(probs.cpu().numpy())
            y_preds.extend((probs > 0.5).float().cpu().numpy())

    # 7. 计算指标
    acc = accuracy_score(y_true, y_preds)
    rec = recall_score(y_true, y_preds)
    prec = precision_score(y_true, y_preds)
    f1 = f1_score(y_true, y_preds)
    roc_auc = roc_auc_score(y_true, y_scores)
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_preds)

    # 绘制曲线并获取 PR-AUC
    pr_auc = plot_curves(y_true, y_scores)

    # 8. 输出结果
    print("\n" + "="*30)
    print("       Gramord 最终评估报告       ")
    print("="*30)
    print(f"Accuracy (准确率):    {acc:.4f}")
    print(f"Recall (召回率):      {rec:.4f}")
    print(f"Precision (精确率):   {prec:.4f}")
    print(f"F1-Score:            {f1:.4f}")
    print("-" * 30)
    print(f"ROC-AUC:             {roc_auc:.4f}")
    print(f"PR-AUC:              {pr_auc:.4f}")
    print("="*30)
    print("\nConfusion Matrix:")
    print(cm)
    print(f" [TN: {cm[0][0]}, FP: {cm[0][1]}]")
    print(f" [FN: {cm[1][0]}, TP: {cm[1][1]}]")

if __name__ == "__main__":
    main()