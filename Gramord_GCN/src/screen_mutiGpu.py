# 文件名: screen_multi_gpu.py
import torch
import pandas as pd
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from tqdm import tqdm
import os
import torch.multiprocessing as mp 

from model import Gramord

# --- PairData 定义 ---
# 必须保留在全局，否则 torch.load 会找不到类定义
class PairData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'drug_edge_index':
            return self.drug_x.size(0)
        if key == 'excipient_edge_index':
            return self.excipient_x.size(0)
        return super().__inc__(key, value, *args, **kwargs)

def run_inference_on_device(rank, world_size):
    """
    运行在单个 GPU 上的推理函数
    """
    # 1. 设置设备
    device = torch.device(f'cuda:{rank}')
    
    # 2. 在子进程内部加载数据 (避免文件描述符爆炸)
    data_path = '../data/processed/ready_for_screening.pt'
    if not os.path.exists(data_path):
        return

    # 加载数据
    data_dict = torch.load(data_path)
    drugs = data_dict['drugs']
    excipients = data_dict['excipients']
    mordred_dim = drugs[0]['mordred'].shape[1]

    # 3. 任务分配
    num_drugs = len(drugs)
    chunk_size = num_drugs // world_size
    start_idx = rank * chunk_size
    
    if rank == world_size - 1:
        end_idx = num_drugs
    else:
        end_idx = start_idx + chunk_size
    
    my_drugs = drugs[start_idx:end_idx]
    
    if len(my_drugs) == 0:
        return
    
    print(f"[GPU {rank}] 启动: 处理药物 {start_idx}-{end_idx} (与 {len(excipients)} 种辅料组合)")

    # 4. 构建数据集
    dataset = []
    meta_info = []
    
    for d in my_drugs:
        for e in excipients:
            data = PairData(
                drug_x=d['x'], drug_edge_index=d['edge_index'], drug_mordred=d['mordred'],
                excipient_x=e['x'], excipient_edge_index=e['edge_index'], excipient_mordred=e['mordred'],
                y=torch.tensor([0.0]) 
            )
            dataset.append(data)
            meta_info.append((d['name'], e['name']))
            
    # 5. DataLoader
    BATCH_SIZE = 4096 
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, 
                        follow_batch=['drug_x', 'excipient_x'],
                        num_workers=0)
    
    # 6. 加载模型
    model = Gramord(gcn_in_dim=10, mordred_in_dim=mordred_dim).to(device)
    model.load_state_dict(torch.load('../outputs/models/best_gramord_model_plus.pth', map_location=device))
    model.eval()
    
    # 7. 推理
    scores = []
    with torch.no_grad():
        iterator = tqdm(loader, desc=f"GPU {rank}", position=rank) if rank == 0 else loader
        for batch in iterator:
            batch = batch.to(device)
            logits = model(batch)
            probs = torch.sigmoid(logits).view(-1).cpu().numpy()
            scores.extend(probs)
            
    # 8. 结果整理与过滤
    results_df = pd.DataFrame(meta_info, columns=['Drug', 'Excipient'])
    results_df['Score'] = scores
    
    # --- 【优化核心】只保留分数 >= 0.5 的行 ---
    original_count = len(results_df)
    results_df = results_df[results_df['Score'] >= 0.5]
    filtered_count = len(results_df)
    
    # 只有当有结果时才保存
    if filtered_count > 0:
        temp_file = f'temp_results_part_{rank}.csv'
        results_df.to_csv(temp_file, index=False)
        print(f"[GPU {rank}] 完成。筛选出 {filtered_count}/{original_count} 个高分组合 (>=0.5)")
    else:
        print(f"[GPU {rank}] 完成。未发现 Score >= 0.5 的组合，不生成文件。")

def main():
    if not os.path.exists('../data/processed/ready_for_screening.pt'):
        print("请先运行 prepare_screen.py")
        return
        
    world_size = torch.cuda.device_count()
    print(f"检测到 {world_size} 张 GPU。正在启动并行推理...")
    print("注意：将自动丢弃 Score < 0.5 的组合。")
    
    mp.spawn(
        run_inference_on_device,
        args=(world_size,), 
        nprocs=world_size,
        join=True
    )
    
    print("\n所有 GPU 任务完成，正在合并有效结果...")
    
    all_dfs = []
    for rank in range(world_size):
        fname = f'temp_results_part_{rank}.csv'
        # 只读取生成了的文件（即有结果的文件）
        if os.path.exists(fname):
            try:
                df = pd.read_csv(fname)
                all_dfs.append(df)
            except Exception:
                pass
            os.remove(fname) # 合并后删除临时文件，保持目录整洁
            
    if len(all_dfs) > 0:
        final_df = pd.concat(all_dfs, ignore_index=True)
        # 按分数降序排列
        final_df = final_df.sort_values(by='Score', ascending=False)
        
        output_file = '../outputs/plots/screening_results_filtered.csv'
        final_df.to_csv(output_file, index=False)
        
        print(f" 筛选完成！")
        print(f"  - 输出文件: {output_file}")
        print(f"  - 命中组合数 (Score>=0.5): {len(final_df)}")
        print("\nTop 5 Results:")
        print(final_df.head())
    else:
        print(" 筛选完成，但没有找到任何 Score >= 0.5 的组合。")

if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()