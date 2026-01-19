import pandas as pd
import numpy as np
from rdkit import Chem
from mordred import Calculator, descriptors
import torch
import os
from multiprocessing import Pool, cpu_count

# 初始化计算器（全局定义，避免重复初始化）
# 注意：ignore_3D=True 确保只计算 2D 描述符 (约 1613 维)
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
    
    # 不再加载 simulation_results.tsv
    # sim_results = pd.read_csv(os.path.join(raw_path, "simulation_results.tsv"), sep='\t')
    
    labels_df = pd.read_csv(os.path.join(raw_path, "screening_data.tsv"), sep='\t')

    print("2. 并行提取药物特征...")
    drug_feats = generate_features_parallel(drug_df['SMILES'].tolist())
    drug_feats.index = drug_df['NAME']

    print("3. 并行提取辅料特征...")
    excipient_feats = generate_features_parallel(excipient_df['SMILES'].tolist())
    excipient_feats.index = excipient_df['NAME']

    print("4. 特征融合与对齐 (仅保留 2D 描述符)...")
    final_features = []
    final_labels = []
    
    # 移除了 sim_dict 构建过程
    
    valid_count = 0
    for _, row in labels_df.iterrows():
        d_name, e_name = row['DRUG'], row['EXCIPIENT']
        label = row['CLASS']
        
        # 判断条件移除 'key in sim_dict'，只检查药物和辅料是否存在
        if d_name in drug_feats.index and e_name in excipient_feats.index:
            # 拼接特征时移除 sim_dict[key]
            # 维度预测: 1613 (drug) + 1613 (excipient) = 3226
            combined = np.concatenate([
                drug_feats.loc[d_name].values,
                excipient_feats.loc[e_name].values
            ])
            final_features.append(combined)
            final_labels.append(label)
            valid_count += 1

    # 5. 保存结果
    if valid_count > 0:
        X = torch.tensor(np.array(final_features), dtype=torch.float32)
        y = torch.tensor(np.array(final_labels), dtype=torch.float32).view(-1, 1)
        
        # 为了区分文件名，我建议在文件名中标记 'no_sim' 或维度信息，这里保持原名或您可以自行修改
        save_file = os.path.join(output_path, "dataset_1440_2D_only.pt")
        
        torch.save({'X': X, 'y': y}, save_file)
        print(f"\n[成功] 预处理完成！")
        print(f"最终特征张量形状: {X.shape}") # 预期输出: (N, 3226)
        print(f"数据文件已保存至: {save_file}")
    else:
        print("\n[警告] 未生成有效数据，请检查名称匹配情况。")