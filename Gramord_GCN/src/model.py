# 文件名: model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool

class MolecularEncoder(nn.Module):
    """
    分子编码器：同时处理图结构(GCN)和分子描述符(Mordred MLP)
    该模块将被药物和辅料复用（权重共享）。
    """
    def __init__(self, gcn_in_dim, mordred_in_dim, gcn_hidden=64, mlp_hidden=128, out_dim=128):
        super(MolecularEncoder, self).__init__()
        
        # --- 分支1: Graph Convolutional Network (提取拓扑结构) ---
        self.gcn1 = GCNConv(gcn_in_dim, gcn_hidden)
        self.gcn2 = GCNConv(gcn_hidden, gcn_hidden * 2)
        self.gcn3 = GCNConv(gcn_hidden * 2, gcn_hidden * 2)
        
        # --- 分支2: Mordred Descriptor MLP (提取理化性质) ---
        # 1826维 -> 压缩
        self.mordred_fc1 = nn.Linear(mordred_in_dim, 512)
        self.mordred_fc2 = nn.Linear(512, mlp_hidden)
        
        # --- 特征融合与映射 ---
        # GCN输出(gcn_hidden*2) + Mordred输出(mlp_hidden) -> 最终分子向量
        self.fusion_fc = nn.Linear(gcn_hidden * 2 + mlp_hidden, out_dim)
        
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, edge_index, batch, mordred_features):
        # 1. GCN 路径
        h_g = self.gcn1(x, edge_index)
        h_g = F.relu(h_g)
        h_g = self.gcn2(h_g, edge_index)
        h_g = F.relu(h_g)
        h_g = self.gcn3(h_g, edge_index)
        
        # 全局池化：将原子级特征聚合成分子级特征
        # 同时使用 Mean 和 Max Pooling 可以捕获更多信息，这里为了稳定性使用 Mean
        h_g = global_mean_pool(h_g, batch) # [Batch_Size, gcn_hidden*2]
        
        # 2. Mordred 路径
        # mordred_features shape: [Batch_Size, 1, 1826] -> squeeze -> [Batch_Size, 1826]
        if len(mordred_features.shape) == 3:
            h_m = mordred_features.squeeze(1)
        else:
            h_m = mordred_features
            
        h_m = F.relu(self.mordred_fc1(h_m))
        h_m = self.dropout(h_m)
        h_m = F.relu(self.mordred_fc2(h_m)) # [Batch_Size, mlp_hidden]
        
        # 3. 融合
        combined = torch.cat([h_g, h_m], dim=1)
        out = F.relu(self.fusion_fc(combined)) # [Batch_Size, out_dim]
        
        return out

class Gramord(nn.Module):
    """
    Gramord 主模型：双塔结构
    """
    def __init__(self, gcn_in_dim=10, mordred_in_dim=1826):
        super(Gramord, self).__init__()
        
        # 实例化分子编码器
        self.encoder = MolecularEncoder(gcn_in_dim, mordred_in_dim, out_dim=128)
        
        # 预测头 (Interaction Predictor)
        # 输入是 药物向量(128) + 辅料向量(128) = 256
        self.predictor = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1) # 输出 Logits
        )

    def forward(self, data):
        """
        data: PyG 的 Batch 对象，包含 drug 和 excipient 的所有信息
        """
        # --- 编码药物 ---
        drug_vec = self.encoder(
            x=data.drug_x, 
            edge_index=data.drug_edge_index, 
            batch=data.drug_x_batch, # PyG DataLoader 自动生成的 batch索引
            mordred_features=data.drug_mordred
        )
        
        # --- 编码辅料 ---
        # 注意：这里调用的是同一个 self.encoder，实现了权重共享
        excipient_vec = self.encoder(
            x=data.excipient_x, 
            edge_index=data.excipient_edge_index, 
            batch=data.excipient_x_batch, # PyG DataLoader 自动生成的 batch索引
            mordred_features=data.excipient_mordred
        )
        
        # --- 拼接并预测 ---
        interaction_vec = torch.cat([drug_vec, excipient_vec], dim=1)
        logits = self.predictor(interaction_vec)
        
        return logits