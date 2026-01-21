# 文件名: prepare_screening.py
import torch
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
import numpy as np
import os

# 导入之前的特征提取器
# 确保 preprocess.py 在同一目录下
from preprocess_new import CompoundFeaturizer 

def load_and_featurize(csv_path, featurizer, desc):
    # """读取TSV并计算特征"""
    # df = pd.read_csv(tsv_path, sep='\t')

    """读取CSV并计算特征"""
    df = pd.read_csv(csv_path)

    data_list = []
    print(f"正在为 {desc} 计算 GCN 和 Mordred 特征...")
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        name = row['NAME']
        smiles = row['SMILES']
        
        try:
            # 获取 PyG 数据对象 (包含 x, edge_index) 和 mordred
            graph_data, mordred_vec = featurizer.get_features(smiles)
            if graph_data is not None:
                data_list.append({
                    'name': name,
                    'smiles': smiles,
                    'x': graph_data.x,
                    'edge_index': graph_data.edge_index,
                    'mordred': mordred_vec
                })
        except Exception as e:
            print(f"跳过分子 {name}: {e}")
            
    return data_list

def main():
    # 1. 初始化特征提取器
    featurizer = CompoundFeaturizer()
    
    # 2. 提取待筛选药物和辅料的特征
    drugs = load_and_featurize('../data/raw/screening_drugs.csv', featurizer, "药物")
    excipients = load_and_featurize('../data/raw/screening_excipients.csv', featurizer, "辅料")

    if len(drugs) == 0 or len(excipients) == 0:
        print("错误：没有提取到有效的特征数据。")
        return

    # --- 核心步骤：恢复标准化器 (Scaler) ---
    print("\n正在加载训练数据以恢复 StandardScaler...")
    if not os.path.exists('../data/processed/processed_gramord_data.pt'):
        print("错误: 找不到 processed_gramord_data.pt，无法进行正确的标准化。")
        return

    train_data_raw = torch.load('../data/processed/processed_gramord_data.pt')
    
    # 收集训练集所有 Mordred 特征进行 fit
    all_train_mordred = []
    for item in train_data_raw:
        all_train_mordred.append(item['drug_mordred'])
        all_train_mordred.append(item['excipient_mordred'])
    
    scaler = StandardScaler()
    train_matrix = torch.cat(all_train_mordred, dim=0).numpy()
    scaler.fit(train_matrix)
    print(f"Scaler 恢复完成。训练集均值示例: {scaler.mean_[:3]}")

    # --- 应用标准化到筛选数据 ---
    print("正在对筛选数据进行标准化...")
    
    # 转换函数
    def transform_list(data_list):
        for item in data_list:
            feat = item['mordred'].numpy()
            scaled_feat = scaler.transform(feat)
            item['mordred'] = torch.tensor(scaled_feat, dtype=torch.float)
        return data_list

    drugs = transform_list(drugs)
    excipients = transform_list(excipients)

    # --- 生成筛选对 (笛卡尔积) ---
    # 我们不在这里生成巨大的列表，而是保存处理好的药物和辅料列表
    # 在推理脚本中动态组合，以节省内存
    
    save_dict = {
        'drugs': drugs,
        'excipients': excipients
    }
    
    torch.save(save_dict, '../data/processed/ready_for_screening.pt')
    print(f"\n✅ 数据准备完成！")
    print(f"有效药物数: {len(drugs)}")
    print(f"有效辅料数: {len(excipients)}")
    print(f"预计筛选组合数: {len(drugs) * len(excipients)}")
    print("保存为: ready_for_screening.pt")

if __name__ == "__main__":
    main()