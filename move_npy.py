import os
import shutil

src1 = 'eval/processed/SCG_7p_50200_2'
src2 = 'eval/processed/SCG_7p_50200'
dst = 'eval/processed/SCG_7p_mix'

os.makedirs(dst, exist_ok=True)

# 第一组
for name in ['KUANG', 'SYW', 'ZYW', 'YPQ']:
    for fname in os.listdir(src1):
        if fname.endswith('.npy') and name in fname:
            shutil.copy2(os.path.join(src1, fname), os.path.join(dst, fname))

# 第二组
for name in ['WYF', 'LHB', 'ZXYX']:
    for fname in os.listdir(src2):
        if fname.endswith('.npy') and name in fname:
            shutil.copy2(os.path.join(src2, fname), os.path.join(dst, fname))