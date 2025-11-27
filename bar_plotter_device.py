import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

signal_type = 'scg'
identifiers = ['jiangyifei', 'xiwen', 'yuxing']
device_list = ['mic_wired', 'mic_wireless', 'spk_earphones', 'spk_headphones', 'spk_bone_conduction']
target_devices = [d for d in device_list if d != 'spk_earphones']

means = {user: [] for user in identifiers}
stds = {user: [] for user in identifiers}

for identifier in identifiers:
    mean_path = f'eval/device/{signal_type}/{identifier}/{identifier}_cross_device_metrics.csv'
    std_path = f'eval/device/{signal_type}/{identifier}/{identifier}_cross_device_metrics_std.csv'
    # mean_path = f'eval/device/{identifier}/corr_scores_{identifier}_matrix.csv'
    # std_path = f'eval/device/{identifier}/corr_scores_{identifier}_std.csv'
    # Read mean
    with open(mean_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        col_idx = header.index('spk_earphones')
        for row in reader:
            src = row[0]
            if src != 'spk_earphones':
                val = row[col_idx]
                means[identifier].append(float(val) if val else np.nan)
    # Read std
    with open(std_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        col_idx = header.index('spk_earphones')
        for row in reader:
            src = row[0]
            if src != 'spk_earphones':
                val = row[col_idx]
                stds[identifier].append(float(val) if val else 0.0)

colors = ['#297270','#fcb431','#eb7852']
device_labels = ['Wired earbud \n(mic)', 'Wireless earbud \n(mic)', 'Headphones \n(speaker)', 'Bone conduction \n(speaker)']
hatch_designs = ['//', '..', '\\']
legend_labels = [f'S{i+1}' for i in range(len(identifiers))]
# Plot
x = np.arange(len(target_devices))
width = 0.25
fig, ax = plt.subplots(figsize=(11,7))
for i, identifier in enumerate(identifiers):
    ax.bar(x + i*width, means[identifier], width, yerr=stds[identifier], label=legend_labels[i], capsize=5, color=colors[i], hatch=hatch_designs[i], edgecolor='white', linewidth=0)
    # Plot horizontal dashed line for average
    avg = np.nanmean(means[identifier])
    std = np.nanstd(means[identifier])
    print(f'{identifier} average: {avg:.3f} ± {std:.3f}')
    ax.axhline(avg, color=colors[i], linestyle='--', linewidth=2, label=f'{legend_labels[i]} Avg')

ax.set_xticks(x + width)
ax.set_xticklabels(device_labels, fontsize=20)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
ax.set_yticklabels([f'{tick:.1f}' for tick in ax.get_yticks()], fontsize=20)
ax.set_ylabel('Pearson Correlation', fontsize=24)
ax.set_xlabel('Target Device', fontsize=24, labelpad=90)
# ax.set_title('Cross-device Similarity (from spk_earphones)', fontsize=20)
ax.legend(fontsize=18, loc='lower right', framealpha=0.9)
plt.tight_layout()
plt.savefig('graphs/bar/device_spk_earphones.png')
plt.show()
