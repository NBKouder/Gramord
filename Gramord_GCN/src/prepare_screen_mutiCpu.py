# 文件名: prepare_screen.py
import torch
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
import numpy as np
import os
import multiprocessing as mp

# 导入特征提取器
from preprocess_new import CompoundFeaturizer 

# --- 全局变量 ---
featurizer_instance = None

def init_worker():
    """子进程初始化"""
    global featurizer_instance
    try:
        featurizer_instance = CompoundFeaturizer()
    except Exception as e:
        print(f"Worker init failed: {e}")

def process_single_molecule(data):
    """
    单个分子的处理函数
    【关键修改】：返回 Numpy 数组而不是 Tensor，避免 IPC 报错
    """
    name, smiles = data
    global featurizer_instance
    
    try:
        # 1. 预检查：跳过可能导致 RDKit 崩溃的金属离子或过短 SMILES
        if '.' in smiles or len(smiles) < 2: 
            # 简单的过滤：如果包含 '.' 通常是盐类（如 Na+ Cl-），容易报错
            # 你可以根据需要决定是否保留这行
            pass 

        graph_data, mordred_vec = featurizer_instance.get_features(smiles)
        
        if graph_data is not None:
            # 【核心修复】：将 Tensor 转为 Numpy 再传输
            return {
                'name': name,
                'smiles': smiles,
                'x': graph_data.x.numpy(),                   # Tensor -> Numpy
                'edge_index': graph_data.edge_index.numpy(), # Tensor -> Numpy
                'mordred': mordred_vec.numpy()               # Tensor -> Numpy
            }
    except Exception:
        # 捕获所有异常，防止单个分子搞挂整个进程池
        return None
    return None

def parallel_load_and_featurize(csv_path, desc, n_jobs=None):
    """多进程读取并特征化"""
    if n_jobs is None:
        # 保守一点，留出更多核心给系统，避免文件描述符耗尽
        n_jobs = max(1, os.cpu_count() - 4) 
    
    print(f"正在读取 {csv_path} ...")
    df = pd.read_csv(csv_path)
    
    tasks = list(zip(df['NAME'], df['SMILES']))
    
    print(f" 启动 {n_jobs} 个进程并行处理 {desc} (共 {len(tasks)} 个分子)...")
    
    results = []
    # 使用 chunksize 可以减少通信频率，提高稳定性
    chunk_size = 10 
    
    with mp.Pool(processes=n_jobs, initializer=init_worker) as pool:
        for res in tqdm(pool.imap_unordered(process_single_molecule, tasks, chunksize=chunk_size), total=len(tasks)):
            if res is not None:
                # 【核心修复】：接收到 Numpy 后，在主进程转回 Tensor
                # 这样 Tensor 的创建都在主进程，完全规避 ancdata 错误
                res['x'] = torch.from_numpy(res['x'])
                res['edge_index'] = torch.from_numpy(res['edge_index']).long() # 确保是 Long 类型
                res['mordred'] = torch.from_numpy(res['mordred']).float()
                
                results.append(res)
                
    print(f" {desc} 处理完成，有效数据: {len(results)}/{len(tasks)}")
    return results

def main():
    # 1. 并行提取特征
    drugs = parallel_load_and_featurize('../data/raw/screening_drugs.csv', "药物")
    excipients = parallel_load_and_featurize('../data/raw/screening_excipients.csv', "辅料")
    
    if len(drugs) == 0 or len(excipients) == 0:
        print("错误：没有提取到有效的特征数据。")
        return

    # --- 2. 恢复标准化器 ---
    print("\n正在加载训练数据以恢复 StandardScaler...")
    if not os.path.exists('../data/processed/processed_gramord_data.pt'):
        print(" 错误: 找不到 processed_gramord_data.pt")
        return

    train_data_raw = torch.load('../data/processed/processed_gramord_data.pt')
    
    all_train_mordred = []
    for item in train_data_raw:
        all_train_mordred.append(item['drug_mordred'])
        all_train_mordred.append(item['excipient_mordred'])
    
    scaler = StandardScaler()
    print("Fitting scaler...")
    train_matrix = torch.cat(all_train_mordred, dim=0).numpy()
    scaler.fit(train_matrix)
    print(f"Scaler 恢复完成。")

    # --- 3. 应用标准化 ---
    print("正在对筛选数据进行标准化...")
    
    def transform_list(data_list):
        for item in data_list:
            feat = item['mordred'].numpy()
            scaled_feat = scaler.transform(feat)
            item['mordred'] = torch.tensor(scaled_feat, dtype=torch.float)
        return data_list

    drugs = transform_list(drugs)
    excipients = transform_list(excipients)

    # --- 4. 保存 ---
    save_dict = {
        'drugs': drugs,
        'excipients': excipients
    }
    
    torch.save(save_dict, '../data/processed/ready_for_screening.pt')
    print(f"\n 数据准备完成！保存为: ready_for_screening.pt")
    
    # 计算并打印组合数，格式化显示
    total_combos = len(drugs) * len(excipients)
    print(f"预计组合总数: {total_combos:,}")

if __name__ == "__main__":
    # 强制使用 spawn 启动方式，对 RDKit 更安全
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()