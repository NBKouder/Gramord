import torch
import os
import sys

def check_ready_data():
    file_path = '../data/processed/ready_for_screening.pt'
    
    print(f"正在加载 {file_path} ...")
    if not os.path.exists(file_path):
        print(f" 错误: 文件不存在！")
        return

    try:
        data_dict = torch.load(file_path)
    except Exception as e:
        print(f" 错误: 无法加载文件 (可能是文件损坏): {e}")
        return

    # 1. 检查顶层结构
    if not isinstance(data_dict, dict):
        print(" 错误: 顶层数据不是字典 (dict)！")
        return
    
    keys = data_dict.keys()
    print(f" 包含的键: {list(keys)}")
    
    if 'drugs' not in keys or 'excipients' not in keys:
        print(" 错误: 缺少 'drugs' 或 'excipients' 键！")
        return

    drugs = data_dict['drugs']
    excipients = data_dict['excipients']

    print(f" 药物数量: {len(drugs)}")
    print(f" 辅料数量: {len(excipients)}")

    if len(drugs) == 0 or len(excipients) == 0:
        print(" 错误: 药物或辅料列表为空！")
        return

    # 2. 检查内部数据类型 (抽取第一个药物检查)
    print("\n---  抽样检查 (Drug #0) ---")
    sample_drug = drugs[0]
    
    expected_keys = ['name', 'x', 'edge_index', 'mordred']
    missing_keys = [k for k in expected_keys if k not in sample_drug]
    
    if missing_keys:
        print(f" 错误: 样本缺少必要的键: {missing_keys}")
        return
    else:
        print(" 样本键完整。")

    # 3. 检查 Tensor 类型 (最关键的一步)
    # screen_multi_gpu.py 需要的是 Torch Tensor，而不是 Numpy Array
    is_valid = True
    
    # 检查 x (Node Features)
    if torch.is_tensor(sample_drug['x']):
        print(f" x 是 Tensor (Shape: {sample_drug['x'].shape})")
    else:
        print(f" 错误: x 不是 Tensor，而是 {type(sample_drug['x'])}。请检查 prepare_screen.py 是否正确执行了 torch.from_numpy()")
        is_valid = False

    # 检查 edge_index
    if torch.is_tensor(sample_drug['edge_index']):
        # edge_index 必须是 Long (int64) 类型
        if sample_drug['edge_index'].dtype == torch.long or sample_drug['edge_index'].dtype == torch.int64:
             print(f" edge_index 是 Long Tensor (Shape: {sample_drug['edge_index'].shape})")
        else:
             print(f" 错误: edge_index 数据类型不对 ({sample_drug['edge_index'].dtype})，必须是 torch.long")
             is_valid = False
    else:
        print(f" 错误: edge_index 不是 Tensor")
        is_valid = False

    # 检查 mordred
    if torch.is_tensor(sample_drug['mordred']):
        print(f" mordred 是 Tensor (Shape: {sample_drug['mordred'].shape})")
    else:
        print(f" 错误: mordred 不是 Tensor")
        is_valid = False

    # 4. 检查 Mordred 维度一致性
    mordred_dim = sample_drug['mordred'].shape[1]
    print(f"\n 检测到的 Mordred 特征维度: {mordred_dim}")
    
    # 简单检查辅料是否一致
    sample_excipient = excipients[0]
    ex_dim = sample_excipient['mordred'].shape[1]
    
    if ex_dim != mordred_dim:
        print(f" 错误: 药物 ({mordred_dim}) 和辅料 ({ex_dim}) 的 Mordred 维度不一致！")
        is_valid = False
    else:
        print(f" 药物和辅料特征维度一致。")

    if is_valid:
        print("\n 数据文件检查通过！完全适用于 screen_multi_gpu.py。")
        print(f"预计生成组合数: {len(drugs) * len(excipients)}")
    else:
        print("\n 数据文件存在严重问题，请修复 prepare_screen.py 后重新生成。")

if __name__ == "__main__":
    check_ready_data()