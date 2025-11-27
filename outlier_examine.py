import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity

from utils import compute_spectral_overlap_index

# 配置
data_dir = "eval/processed/SCG_7p_mix"  # 修改为你的目录
file_name = "ZYW_12_1"
gt_file = f"groundtruth_{file_name}.npy"   # groundtruth文件名
pred_file = f"prediction_{file_name}.npy"  # prediction文件名
input_file = f"input_{file_name}.npy"      # input文件名
sample_index = 13                  # 你想看的batch内的索引

# 读取数据
gt = np.load(os.path.join(data_dir, gt_file))        # (batch_size, time_length)
pred = np.load(os.path.join(data_dir, pred_file))    # (batch_size, time_length)
inp = np.load(os.path.join(data_dir, input_file))    # (batch_size, time_length)

# 取出指定样本
gt_seg = gt[sample_index]
pred_seg = pred[sample_index]
inp_seg = inp[sample_index]

gt_pk = gt_seg[50:200]
pred_pk = pred_seg[50:200]
pearson = round(pearsonr(gt_pk, pred_pk)[0], 3)
soi = round(compute_spectral_overlap_index(gt_pk.flatten(), pred_pk.flatten()), 3)
cos = round(cosine_similarity(gt_pk.reshape(1, -1), pred_pk.reshape(1, -1))[0][0], 3)

# 绘图
plt.figure(figsize=(10, 4))
plt.plot(inp_seg, label='Input', color='green', alpha=0.5)
plt.plot(gt_seg, label='Groundtruth', color='blue')
plt.plot(pred_seg, label='Prediction', color='red')
plt.legend()
plt.title(f'{file_name}_Sample {sample_index}, Pearson {pearson}, soi {soi}, cos {cos}')
plt.xlabel('Time')
plt.ylabel('Amplitude')
plt.tight_layout()
plt.savefig(f'{file_name}_sample{sample_index}_outlier_examine.png')
plt.show()