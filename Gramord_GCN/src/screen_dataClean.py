import pandas as pd
from rdkit import Chem
import os

# ================= 配置区域 =================
# 1. 这里填您 Excel 文件的确切名称 (确保文件和脚本在同一个文件夹下)
input_file = '../anti-cancer.xlsx' 

# 2. 这里填 Excel 中存储数据的那个工作表名称
sheet_name = 'Compound Information'

# 3. 输出文件名
output_file = '../data/raw/gramord_screening_input.csv'
# ===========================================

print(f"正在读取文件: {input_file} (工作表: {sheet_name}) ...")

# 检查文件是否存在
if not os.path.exists(input_file):
    print(f"\n错误: 找不到文件 '{input_file}'")
    print("请检查以下两点：")
    print("1. 文件名是否完全正确（注意大小写和后缀 .xlsx）。")
    print("2. 请确保该 Excel 文件和本 Python 脚本放在同一个文件夹内。")
    exit()

try:
    # 修改点：使用 read_excel 读取特定工作表
    df = pd.read_excel(input_file, sheet_name=sheet_name, engine='openpyxl')
except ValueError as e:
    print(f"\n错误: 找不到名为 '{sheet_name}' 的工作表。")
    print("请打开 Excel 确认底部的 Sheet 名称是否完全一致（注意空格）。")
    print(f"系统报错信息: {e}")
    exit()
except Exception as e:
    print(f"\n读取错误: {e}")
    exit()

# 下面的逻辑与之前保持一致
# ===========================================

# 提取需要的列 (根据您之前的描述，列名应该是这些)
required_columns = ['Product Name', 'SMILES']

# 检查列是否存在
missing_cols = [col for col in required_columns if col not in df.columns]
if missing_cols:
    print(f"\n错误: 在表中找不到以下列名: {missing_cols}")
    print(f"当前表中的列名有: {list(df.columns)}")
    print("请检查 Excel 第一行是否为标题行。")
    exit()

df_clean = df[required_columns].copy()
original_count = len(df_clean)
print(f"成功读取！原始数据共有: {original_count} 条记录")

# --- 数据清洗 ---

# 1. 去除 SMILES 为空的行
df_clean = df_clean.dropna(subset=['SMILES'])

# 2. SMILES 标准化与验证 (使用 RDKit)
valid_smiles_list = []
valid_indices = []

print("正在验证并标准化 SMILES (这可能需要几秒钟)...")
for index, row in df_clean.iterrows():
    smiles = row['SMILES']
    try:
        mol = Chem.MolFromSmiles(str(smiles)) # 确保转为字符串
        if mol:
            canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            valid_smiles_list.append(canonical_smiles)
            valid_indices.append(index)
    except:
        continue

df_final = df_clean.loc[valid_indices].copy()
df_final['SMILES_Cleaned'] = valid_smiles_list

# 3. 去重
df_final = df_final.drop_duplicates(subset=['SMILES_Cleaned'])
print(f"清洗完成，剩余有效分子: {len(df_final)} 条")

# --- 保存结果 ---
output_data = df_final[['Product Name', 'SMILES_Cleaned']]
output_data.columns = ['NAME', 'SMILES']

output_data.to_csv(output_file, index=False)

print(f"\n处理完成！")
print(f"结果已保存至: {output_file}")