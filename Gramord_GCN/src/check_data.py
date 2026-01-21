# 文件名: check_data.py
# 检查 preprocess.py 生成的数据是否正确
import torch
import sys

def check_data():
    file_path = '../data/processed/processed_gramord_data.pt'
    
    print(f"正在加载 {file_path} ...")
    try:
        data_list = torch.load(file_path)
    except FileNotFoundError:
        print("错误: 找不到文件。请先运行 preprocess.py")
        return

    # 1. 检查数据总量
    num_samples = len(data_list)
    print(f"数据加载成功! 总样本数: {num_samples}")
    
    if num_samples == 0:
        print("错误: 数据集为空！")
        return

    # 2. 抽取第一个样本进行详细检查
    sample = data_list[0]
    print("\n--- 样本 #0 结构检查 ---")
    
    expected_keys = [
        'drug_x', 'drug_edge_index', 'drug_mordred',
        'excipient_x', 'excipient_edge_index', 'excipient_mordred', 
        'y'
    ]
    
    # 检查键是否存在
    keys = sample.keys()
    missing_keys = [k for k in expected_keys if k not in keys]
    if missing_keys:
        print(f"错误: 缺少键: {missing_keys}")
    else:
        print("所有必要的键都存在。")

    # 3. 检查维度 (Shapes)
    print("\n--- 维度与数值检查 ---")
    
    # 检查 Mordred 维度一致性
    mordred_dim = sample['drug_mordred'].shape[1]
    print(f"Detected Mordred Feature Dim: {mordred_dim}")
    
    has_nan = False
    
    for key, tensor in sample.items():
        if torch.is_tensor(tensor):
            print(f"{key:<25} Shape: {list(tensor.shape)}")
            
            # 检查 NaN
            if torch.isnan(tensor).any():
                print(f"警告: {key} 包含 NaN (Not a Number) 值!")
                has_nan = True
            if torch.isinf(tensor).any():
                print(f"警告: {key} 包含 Inf (无穷大) 值!")
                has_nan = True
    
    if not has_nan:
        print("样本 #0 数值正常 (无 NaN/Inf)。")

    # 4. 批量一致性检查 (随机抽查 100 个或全部)
    print("\n--- 批量一致性检查 ---")
    mismatch_count = 0
    for i, item in enumerate(data_list):
        # 检查 Mordred 维度是否所有样本都一样
        d_dim = item['drug_mordred'].shape[1]
        e_dim = item['excipient_mordred'].shape[1]
        
        if d_dim != mordred_dim or e_dim != mordred_dim:
            print(f"样本 {i} Mordred 维度不匹配! (期望 {mordred_dim}, 实际 D:{d_dim}/E:{e_dim})")
            mismatch_count += 1
            if mismatch_count > 5: break
    
    if mismatch_count == 0:
        print(f"所有样本的 Mordred 特征维度一致 ({mordred_dim})。")
        print("\n数据检查通过！可以开始构建模型。")
        # 顺便把维度打印出来，给写 model.py 用
        print(f"\n[记下来] 模型参数参考:")
        print(f"GCN Node Input Dim: {sample['drug_x'].shape[1]}")
        print(f"Mordred Input Dim:  {mordred_dim}")
    else:
        print("数据存在不一致，请检查 preprocess.py。")

if __name__ == "__main__":
    check_data()