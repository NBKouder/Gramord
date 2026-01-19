import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, recall_score, f1_score, precision_recall_curve, average_precision_score
)
from model_2D_only import GramordNet
import os

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用设备: {device} 进行评估...")

    # 1. 加载模型和权重
    model_path = "../models/gramord_best_2D_only.pth"
    if not os.path.exists(model_path):
        print(f"错误：找不到模型文件 {model_path}")
        return

    checkpoint = torch.load(model_path, map_location=device)
    model = GramordNet(input_dim=3226).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 2. 加载并准备数据
    data_path = "../data/processed/dataset_1440_2D_only.pt"
    data_dict = torch.load(data_path)
    X_raw = data_dict['X'].numpy()
    y_true = data_dict['y'].numpy().flatten()

    # 使用训练时保存的 scaler 进行标准化 (确保推理数据分布一致)
    scaler = checkpoint['scaler']
    X_scaled = scaler.transform(X_raw)
    X_tensor = torch.from_numpy(X_scaled).float().to(device)

    # 3. 执行推理
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        preds = (probs > 0.5).astype(int) # 以0.5为阈值转为类别

    # 4. 计算各项核心指标
    accuracy = accuracy_score(y_true, preds)
    recall = recall_score(y_true, preds)
    f1 = f1_score(y_true, preds)
    
    # ROC-AUC
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr, tpr)
    
    # PR-AUC (Precision-Recall Area Under Curve)
    precision_points, recall_points, _ = precision_recall_curve(y_true, probs)
    pr_auc = auc(recall_points, precision_points)

    # 5. 打印评估报告
    print("\n" + "="*30)
    print("模型评估报告")
    print("="*30)
    print(f"准确率 (Accuracy):  {accuracy:.4f}")
    print(f"召回率 (Recall):    {recall:.4f}")
    print(f"F1 分数 (F1-Score): {f1:.4f}")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"PR-AUC (AP):       {pr_auc:.4f}")
    print("="*30)

    # 6. 可视化输出 (三合一图表)
    plt.figure(figsize=(18, 5))

    # 子图1：ROC 曲线
    plt.subplot(1, 3, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")

    # 子图2：PR 曲线 (对样本不平衡更敏感)
    plt.subplot(1, 3, 2)
    plt.plot(recall_points, precision_points, color='green', lw=2, label=f'PR curve (AUC = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")

    # 子图3：混淆矩阵
    plt.subplot(1, 3, 3)
    cm = confusion_matrix(y_true, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')

    plt.tight_layout()
    output_fig = "../outputs/plots/detailed_evaluation_2D_only.png"
    plt.savefig(output_fig, dpi=300)
    print(f"\n可视化结果已保存至: {output_fig}")

if __name__ == "__main__":
    evaluate()