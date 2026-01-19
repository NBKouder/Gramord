import pandas as pd
import numpy as np
from rdkit import Chem
from mordred import Calculator, descriptors
import torch
import os
from multiprocessing import Pool, cpu_count

# 初始化计算器（全局定义，避免重复初始化）
calc = Calculator(descriptors, ignore_3D=True)

def calc_single_mol(smiles):
    """单个分子特征提取函数，供多进程调用"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return [0.0] * len(calc.descriptors)
        # 计算描述符并填充缺失值
        res = calc(mol)
        return [float(val) if not isinstance(val, (str, Exception)) else 0.0 for val in res]
    except:
        return [0.0] * len(calc.descriptors)

def generate_features_parallel(smiles_list):
    """使用原生多进程进行并行计算"""
    # 自动获取服务器核心数，预留1-2个核心避免系统卡死
    num_cores = max(1, cpu_count() - 2)
    print(f"检测到核心数: {cpu_count()}, 启动进程数: {num_cores}")
    
    with Pool(num_cores) as pool:
        results = pool.map(calc_single_mol, smiles_list)
    
    return pd.DataFrame(results, columns=[str(d) for d in calc.descriptors])

# --- 主逻辑 ---
if __name__ == "__main__":
    raw_path = "../data/raw/"
    output_path = "../data/processed/"
    if not os.path.exists(output_path): os.makedirs(output_path)

    print("1. 加载数据...")
    drug_df = pd.read_csv(os.path.join(raw_path, "selected_drugs_smiles.tsv"), sep='\t')
    excipient_df = pd.read_csv(os.path.join(raw_path, "selected_excipients_smiles.tsv"), sep='\t')
    sim_results = pd.read_csv(os.path.join(raw_path, "simulation_results.tsv"), sep='\t')
    labels_df = pd.read_csv(os.path.join(raw_path, "screening_data.tsv"), sep='\t')

    print("2. 并行提取药物特征...")
    drug_feats = generate_features_parallel(drug_df['SMILES'].tolist())
    drug_feats.index = drug_df['NAME']

    print("3. 并行提取辅料特征...")
    excipient_feats = generate_features_parallel(excipient_df['SMILES'].tolist())
    excipient_feats.index = excipient_df['NAME']

    print("4. 特征融合与对齐...")
    final_features = []
    final_labels = []
    
    # 将物理仿真特征转为字典加快查询速度
    sim_dict = {}
    for _, row in sim_results.iterrows():
        key = (row['drug'], row['excipient'])
        sim_dict[key] = row.iloc[2:].values.astype(float)

    for _, row in labels_df.iterrows():
        d_name, e_name = row['DRUG'], row['EXCIPIENT']
        label = row['CLASS']
        
        key = (d_name, e_name)
        if key in sim_dict and d_name in drug_feats.index and e_name in excipient_feats.index:
            combined = np.concatenate([
                drug_feats.loc[d_name].values,
                excipient_feats.loc[e_name].values,
                sim_dict[key]
            ])
            final_features.append(combined)
            final_labels.append(label)

    # 5. 保存结果
    X = torch.tensor(np.array(final_features), dtype=torch.float32)
    y = torch.tensor(np.array(final_labels), dtype=torch.float32).view(-1, 1)
    
    torch.save({'X': X, 'y': y}, os.path.join(output_path, "dataset_1440.pt"))
    print(f"\n[成功] 预处理完成！")
    print(f"最终特征张量形状: {X.shape}")
    print(f"数据文件已保存至: {os.path.join(output_path, 'dataset_1440.pt')}")