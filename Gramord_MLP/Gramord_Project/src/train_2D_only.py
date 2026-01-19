import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.cuda.amp import GradScaler, autocast  # 混合精度训练，大幅提升V100效率
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
import numpy as np
import random
import os
from tqdm import tqdm # 进度条显示
from model_2D_only import GramordNet


# 固定随机种子 (保证结果可复现)
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 针对卷积等操作的确定性设置
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载数据
    data_path = "../data/processed/dataset_1440_2D_only.pt"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"未找到 {data_path}，请先运行预处理脚本。")
    
    data_dict = torch.load(data_path)
    X = data_dict['X'].numpy()
    y = data_dict['y'].numpy()

    # 特征标准化 (对MLP收敛至关重要)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_tensor = torch.from_numpy(X_scaled).float()
    y_tensor = torch.from_numpy(y).float().view(-1, 1)

    dataset = TensorDataset(X_tensor, y_tensor)
    
    # 划分数据集 (8:2)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_db, val_db = random_split(dataset, [train_size, val_size])

    # 优化 DataLoader: 使用 pin_memory 加快数据从内存到 GPU 的传输
    train_loader = DataLoader(train_db, batch_size=64, shuffle=True, pin_memory=True, num_workers=4)
    val_loader = DataLoader(val_db, batch_size=64, pin_memory=True, num_workers=4)


    #  架构与优化器
 
    model = GramordNet(input_dim=3226).to(device)
    criterion = nn.BCEWithLogitsLoss() # 自动整合了 Sigmoid，且对 FP16 安全
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5) # 使用 AdamW 防止过拟合
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5) # 学习率衰减
    
    # 混合精度加速器
    scaler_cuda = GradScaler()

    #  训练循环与早停
    epochs = 200
    best_auc = 0
    patience_counter = 0
    early_stop_patience = 20  # 如果连续20代AUC不提升，则停止

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_x, batch_y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            
            # 使用混合精度训练 (V100 Tensor Core 优化)
            with autocast():
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
            
            scaler_cuda.scale(loss).backward()
            scaler_cuda.step(optimizer)
            scaler_cuda.update()
            
            train_loss += loss.item()

        # 验证阶段
        model.eval()
        all_preds = []
        all_labels = []
        val_loss = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                with autocast():
                    v_logits = model(vx)
                    loss = criterion(v_logits, vy)
                val_loss += loss.item()

                # 计算指标时，需要手动对 logits 取 Sigmoid 得到概率
                v_probs = torch.sigmoid(v_logits) 
                all_preds.extend(v_probs.cpu().numpy())
                all_labels.extend(vy.cpu().numpy())

        # 计算指标
        val_auc = roc_auc_score(all_labels, all_preds)
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        # 更新学习率
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val AUC: {val_auc:.4f}")

        # 保存最佳模型逻辑
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'auc': val_auc,
                'scaler': scaler # 保存标准化器用于推理
            }, "../models/gramord_best_2D_only.pth")
            patience_counter = 0
            print(f"--- 发现更好的模型，已保存！AUC: {val_auc:.4f}")
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print("触发早停机制，训练结束。")
            break

if __name__ == "__main__":
    train()