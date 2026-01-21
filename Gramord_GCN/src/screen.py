# 文件名: screen.py
import torch
import pandas as pd
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from tqdm import tqdm
import os

from model import Gramord

# --- 必须定义 PairData (与训练一致) ---
class PairData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'drug_edge_index':
            return self.drug_x.size(0)
        if key == 'excipient_edge_index':
            return self.excipient_x.size(0)
        return super().__inc__(key, value, *args, **kwargs)

def create_screening_dataset(drugs, excipients):
    """生成所有两两组合的数据集"""
    dataset = []
    # 存储元数据以便后续对应结果
    meta_info = [] 
    
    print(f"正在生成 {len(drugs)} x {len(excipients)} = {len(drugs)*len(excipients)} 个组合...")
    
    for d in drugs:
        for e in excipients:
            # 构造 PairData
            data = PairData(
                drug_x=d['x'],
                drug_edge_index=d['edge_index'],
                drug_mordred=d['mordred'],
                
                excipient_x=e['x'],
                excipient_edge_index=e['edge_index'],
                excipient_mordred=e['mordred'],
                
                # 虚拟标签，推理时不需要，但占位
                y=torch.tensor([0.0]) 
            )
            dataset.append(data)
            meta_info.append((d['name'], e['name']))
            
    return dataset, meta_info

def main():
    # 1. 硬件配置
    # 既然你有8张卡，简单的筛选可以用第一张卡，它足够快
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. 加载准备好的数据
    if not os.path.exists('../data/processed/ready_for_screening.pt'):
        print("请先运行 prepare_screening.py")
        return
        
    data_dict = torch.load('../data/processed/ready_for_screening.pt')
    drugs = data_dict['drugs']
    excipients = data_dict['excipients']
    
    # 3. 构造组合数据集
    dataset, meta_info = create_screening_dataset(drugs, excipients)
    
    # 4. DataLoader
    # V100 32GB 显存非常大，我们可以开大 Batch Size
    BATCH_SIZE = 1024 
    follow_keys = ['drug_x', 'excipient_x']
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, follow_batch=follow_keys)
    
    # 5. 加载模型
    # 确保维度参数正确
    mordred_dim = drugs[0]['mordred'].shape[1]
    model = Gramord(gcn_in_dim=10, mordred_in_dim=mordred_dim).to(device)
    
    model_path = '../outputs/models/best_gramord_model_plus.pth'
    if not os.path.exists(model_path):
        print("找不到模型文件！")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 6. 推理循环
    print("开始筛选推理...")
    scores = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            batch = batch.to(device)
            logits = model(batch)
            probs = torch.sigmoid(logits).view(-1).cpu().numpy()
            scores.extend(probs)
            
    # 7. 保存结果
    results_df = pd.DataFrame(meta_info, columns=['Drug', 'Excipient'])
    results_df['Score'] = scores
    
    # 按分数降序排列
    results_df = results_df.sort_values(by='Score', ascending=False)
    
    output_file = 'screening_results.csv'
    results_df.to_csv(output_file, index=False)
    
    print("\n" + "="*30)
    print("       筛选完成       ")
    print("="*30)
    print(f"Top 5 推荐组合:")
    print(results_df.head(5))
    print(f"\n完整结果已保存至: {output_file}")

if __name__ == "__main__":
    main()