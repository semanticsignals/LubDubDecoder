import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
from utils import compute_spectral_overlap_index

# folder = "eval/processed/SCG_7p_mix"
folder = 'eval/ECG_ccycle/ECG_7p'
files = os.listdir(folder)
participants = ['WYF', 'LHB', 'ZXYX', 'KUANG', 'SYW', 'ZYW', 'YPQ']
epoch_participants = {
    'WYF': 2,
    'LHB': 4,
    'ZXYX': 12, 
    'KUANG': 4,
    'SYW': 8,
    'ZYW': 4,
    'YPQ': 2
}
participant_bmi = {
    'YPQ': 21.3,
    'SYW': 17.3,
    'KUANG': 22.2,
    'LHB': 19.7,
    'WYF': 29.5,
    'ZYW': 20.7,
    'ZXYX': 30.4
}

# Group participants by BMI
bmi_groups = {
    "Under": [],
    "Normal": [],
    "Over": [],
    "Obese": []
}
for p, bmi in participant_bmi.items():
    if bmi < 18.5:
        bmi_groups["Under"].append(p)
    elif 18.5 <= bmi <= 24.9:
        bmi_groups["Normal"].append(p)
    elif 25.0 <= bmi <= 29.9:
        bmi_groups["Over"].append(p)
    else:
        bmi_groups["Obese"].append(p)

# Collect metrics for each participant
participant_metrics = {}
for participant in participants:
    epoch = epoch_participants[participant]
    gt_files = sorted([f for f in files if f.startswith(f'groundtruth_{participant}_{epoch}_') and f.endswith('.npy')])
    pred_files = sorted([f for f in files if f.startswith(f'prediction_{participant}_{epoch}_') and f.endswith('.npy')])

    soi_list = []
    pearson_list = []
    cosine_list = []
    for gt_file, pred_file in zip(gt_files, pred_files):
        gt = np.load(os.path.join(folder, gt_file))  # (batch_size, time_length)
        pred = np.load(os.path.join(folder, pred_file))  # (batch_size, time_length)
        for i in range(gt.shape[0]):
            gt_seg = gt[i]
            pred_seg = pred[i]
            soi = compute_spectral_overlap_index(gt_seg.flatten(), pred_seg.flatten())
            pear, _ = pearsonr(gt_seg, pred_seg)
            cos = cosine_similarity(gt_seg.reshape(1, -1), pred_seg.reshape(1, -1))[0][0]
            soi_list.append(soi)
            pearson_list.append(pear)
            cosine_list.append(cos)
    participant_metrics[participant] = {
        "soi": soi_list,
        "pearson": pearson_list,
        "cosine": cosine_list
    }

# Aggregate metrics by BMI group
group_labels = ["Under", "Normal", "Over", "Obese"]
metric_names = ["SOI", "Pearson", "Cosine"]
group_medians = {metric: [] for metric in metric_names}
group_stds = {metric: [] for metric in metric_names}

for group in group_labels:
    soi_all, pearson_all, cosine_all = [], [], []
    for p in bmi_groups[group]:
        soi_all.extend(participant_metrics[p]["soi"])
        pearson_all.extend(participant_metrics[p]["pearson"])
        cosine_all.extend(participant_metrics[p]["cosine"])
    group_medians["SOI"].append(np.median(soi_all) if soi_all else 0)
    group_stds["SOI"].append(np.std(soi_all) if soi_all else 0)
    group_medians["Pearson"].append(np.median(pearson_all) if pearson_all else 0)
    group_stds["Pearson"].append(np.std(pearson_all) if pearson_all else 0)
    group_medians["Cosine"].append(np.median(cosine_all) if cosine_all else 0)
    group_stds["Cosine"].append(np.std(cosine_all) if cosine_all else 0)

for idx, group in enumerate(group_labels):
    soi_vals = []
    pearson_vals = []
    cosine_vals = []
    for p in bmi_groups[group]:
        soi_vals.extend(participant_metrics[p]["soi"])
        pearson_vals.extend(participant_metrics[p]["pearson"])
        cosine_vals.extend(participant_metrics[p]["cosine"])
    if soi_vals:
        print(f"{group}: SOI = {np.mean(soi_vals):.3f} ± {np.std(soi_vals):.3f}, "
              f"Pearson = {np.mean(pearson_vals):.3f} ± {np.std(pearson_vals):.3f}, "
              f"Cosine = {np.mean(cosine_vals):.3f} ± {np.std(cosine_vals):.3f}")
    else:
        print(f"{group}: No data")

# Bar chart for all metrics by BMI group
x = np.arange(len(group_labels))
bar_width = 0.22
colors = ['#299d8f', '#e7c66b', '#e66d50']

plt.figure(figsize=(10, 6))
for i, metric in enumerate(metric_names):
    plt.bar(x + i*bar_width - bar_width, group_medians[metric], yerr=group_stds[metric], 
            width=bar_width, color=colors[i], capsize=5, label=metric)

plt.xticks(x, group_labels, fontsize=18)
plt.xlabel('BMI Group', fontsize=20)
plt.ylabel('Metric Value (Median ± Std)', fontsize=20)
plt.yticks(fontsize=16)
plt.legend(fontsize=16)
plt.tight_layout()
filename = folder.split('/')[-1]
os.makedirs('graphs/bar', exist_ok=True)
plt.savefig(f'graphs/bar/{filename}_bar_BMI_allmetrics.png')
# plt.show()