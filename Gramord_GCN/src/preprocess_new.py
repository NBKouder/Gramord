# 预处理数据生成模型需要的.pt文件

# 文件名: preprocess.py
import pandas as pd
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import rdmolops, AllChem
from mordred import Calculator, descriptors
import numpy as np
import os
import warnings

# 忽略部分 RDKit 警告
warnings.filterwarnings("ignore")

class CompoundFeaturizer:
    """
    分子特征提取器类
    封装了 RDKit 图特征提取和 Mordred 分子描述符提取逻辑
    """
    def __init__(self):
        # 1. 初始化 Mordred 计算器
        # ignore_3D=False 表示如果分子有 3D 坐标，将计算 3D 描述符
        self.calc = Calculator(descriptors, ignore_3D=False)
        print(f"Mordred 描述符总数: {len(self.calc.descriptors)}")

    def get_atom_features(self, mol):
        """提取原子特征 (GCN部分)"""
        permitted_atoms = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P']
        features = []
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            if symbol not in permitted_atoms:
                vec = [0] * len(permitted_atoms) + [1]
            else:
                vec = [0] * (len(permitted_atoms) + 1)
                vec[permitted_atoms.index(symbol)] = 1
            features.append(vec)
        return torch.tensor(features, dtype=torch.float)

    def get_mordred_features(self, mol):
        """计算 Mordred 描述符 (MLP部分)"""
        # 尝试生成 3D 构象
        mol_3d = Chem.AddHs(mol) # 加氢
        try:
            # 使用 ETKDG 生成 3D 坐标
            res = AllChem.EmbedMolecule(mol_3d, AllChem.ETKDG())
            if res != 0: # 生成失败，退回 2D
                 mol_3d = mol
        except:
            mol_3d = mol

        # 计算描述符
        try:
            raw_features = self.calc(mol_3d)
            features = []
            for val in raw_features:
                try:
                    f = float(val)
                    if np.isnan(f) or np.isinf(f):
                        features.append(0.0)
                    else:
                        features.append(f)
                except:
                    features.append(0.0)
            
            return torch.tensor([features], dtype=torch.float) # Shape: [1, 1826]
        except Exception as e:
            # print(f"Mordred 计算失败: {e}")
            return torch.zeros((1, len(self.calc.descriptors)), dtype=torch.float)

    def get_features(self, smiles):
        """
        对外接口：输入 SMILES，返回 (Graph_Data, Mordred_Tensor)
        专门供 prepare_screening.py 调用
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None
        
        # --- GCN 分支特征 ---
        x = self.get_atom_features(mol)
        adj = rdmolops.GetAdjacencyMatrix(mol)
        edge_index = torch.tensor(adj).nonzero().t().contiguous()
        
        # 构造临时的 Data 对象 (仅包含图信息)
        graph_data = Data(x=x, edge_index=edge_index)
        
        # --- Mordred 分支特征 ---
        mordred_vec = self.get_mordred_features(mol)
        
        return graph_data, mordred_vec

    def smiles_to_data(self, smiles, label=None):
        """
        旧接口兼容：用于生成训练数据，返回完整的 Data 对象
        """
        graph_data, mordred_vec = self.get_features(smiles)
        
        if graph_data is None:
            return None

        # 构造完整的 PyG Data 对象
        if label is not None:
            y = torch.tensor([label], dtype=torch.float)
            return Data(x=graph_data.x, 
                        edge_index=graph_data.edge_index, 
                        x_mordred=mordred_vec, 
                        y=y)
        else:
            return Data(x=graph_data.x, 
                        edge_index=graph_data.edge_index, 
                        x_mordred=mordred_vec)

# --- 主处理流程 (用于生成训练数据) ---
def process_data():
    print("正在初始化特征提取器...")
    featurizer = CompoundFeaturizer()

    print("正在加载数据...")
    df_pairs = pd.read_csv('/home/liujdlab07/Gramord_Project/data/raw/screening_data.tsv', sep='\t')
    df_drugs = pd.read_csv('/home/liujdlab07/Gramord_Project/data/raw/selected_drugs_smiles.tsv', sep='\t')
    df_excipients = pd.read_csv('/home/liujdlab07/Gramord_Project/data/raw/selected_excipients_smiles.tsv', sep='\t')

    drug_map = dict(zip(df_drugs['NAME'], df_drugs['SMILES']))
    excipient_map = dict(zip(df_excipients['NAME'], df_excipients['SMILES']))
    
    print("正在预计算分子特征 (Drug & Excipient)...")
    mol_cache = {} 
    all_smiles = set(drug_map.values()) | set(excipient_map.values())
    
    total_mols = len(all_smiles)
    for i, s in enumerate(all_smiles):
        if i % 10 == 0:
            print(f"处理分子: {i}/{total_mols}", end='\r')
        if pd.isna(s): continue
        # 使用类方法
        mol_cache[s] = featurizer.smiles_to_data(s)
    print("\n分子特征预计算完成。")

    data_list = []
    skipped_count = 0

    print("正在组装成对数据...")
    for idx, row in df_pairs.iterrows():
        drug_name = row['DRUG']
        excipient_name = row['EXCIPIENT']
        label = row['CLASS']

        drug_smiles = drug_map.get(drug_name)
        excipient_smiles = excipient_map.get(excipient_name)

        if not drug_smiles or not excipient_smiles:
            skipped_count += 1
            continue

        drug_data = mol_cache.get(drug_smiles)
        excipient_data = mol_cache.get(excipient_smiles)

        if drug_data is None or excipient_data is None:
            skipped_count += 1
            continue

        data_list.append({
            'drug_x': drug_data.x,
            'drug_edge_index': drug_data.edge_index,
            'drug_mordred': drug_data.x_mordred,
            'excipient_x': excipient_data.x,
            'excipient_edge_index': excipient_data.edge_index,
            'excipient_mordred': excipient_data.x_mordred,
            'y': torch.tensor([label], dtype=torch.float)
        })

    print(f"处理完成! 成功: {len(data_list)}, 跳过: {skipped_count}")
    torch.save(data_list, '../data/processed/processed_gramord_data.pt')
    print("数据已保存为 processed_gramord_data.pt")

if __name__ == "__main__":
    process_data()