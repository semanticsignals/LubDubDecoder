import os
import re
import numpy as np
import matplotlib.pyplot as plt

# Path to eval/music directory
base_dir = 'eval/music'
levels = list(range(2, 9))
sim_means_scg = []
sim_stds_scg = []
sim_means_gcg = []
sim_stds_gcg = []

for lvl in levels:
    if lvl == 3:
        continue
    # SCG
    folder_scg = f'scg_train_1_test_{lvl}'
    summary_path_scg = os.path.join(base_dir, folder_scg, f'{folder_scg}_summary.txt')
    if not os.path.exists(summary_path_scg):
        sim_means_scg.append(None)
        sim_stds_scg.append(None)
    else:
        with open(summary_path_scg, 'r') as f:
            line = f.readline().strip()
            match = re.search(r'Similarity: ([0-9.]+) ± ([0-9.]+)', line)
            if match:
                sim_means_scg.append(float(match.group(1)))
                sim_stds_scg.append(float(match.group(2)))
            else:
                sim_means_scg.append(None)
                sim_stds_scg.append(None)
    # # GCG
    # folder_gcg = f'scg_unfiltered_train_1_test_{lvl}'
    # summary_path_gcg = os.path.join(base_dir, folder_gcg, f'{folder_gcg}_summary.txt')
    # if not os.path.exists(summary_path_gcg):
    #     sim_means_gcg.append(None)
    #     sim_stds_gcg.append(None)
    # else:
    #     with open(summary_path_gcg, 'r') as f:
    #         line = f.readline().strip()
    #         match = re.search(r'Similarity: ([0-9.]+) ± ([0-9.]+)', line)
    #         if match:
    #             sim_means_gcg.append(float(match.group(1)))
    #             sim_stds_gcg.append(float(match.group(2)))
    #         else:
    #             sim_means_gcg.append(None)
    #             sim_stds_gcg.append(None)

x_labels = [6, 9, 12, 15, 18, 21]

# Filter out missing data
plot_levels_scg = [lvl for lvl, mean in zip(levels, sim_means_scg) if mean is not None]
plot_means_scg = [mean for mean in sim_means_scg if mean is not None]
plot_stds_scg = [std for std, mean in zip(sim_stds_scg, sim_means_scg) if mean is not None]

# plot_levels_gcg = [lvl for lvl, mean in zip(levels, sim_means_gcg) if mean is not None]
# plot_means_gcg = [mean for mean in sim_means_gcg if mean is not None]
# plot_stds_gcg = [std for std, mean in zip(sim_stds_gcg, sim_means_gcg) if mean is not None]

print(f'SCG plot means: {plot_means_scg}')
print(f'SCG plot stds: {plot_stds_scg}')
print(f"SCG Overall Avg Similarity: {np.mean(plot_means_scg):.4f} ± {np.std(plot_means_scg):.4f}")
# print(f'GCG plot means: {plot_means_gcg}')
# print(f'GCG plot stds: {plot_stds_gcg}')
# print(f"GCG Overall Avg Similarity: {np.mean(plot_means_gcg):.4f} ± {np.std(plot_means_gcg):.4f}")

plt.figure(figsize=(5, 5))
plt.errorbar(plot_levels_scg, plot_means_scg, yerr=plot_stds_scg, capsize=5, color='#eb7852', linewidth=2, marker='o', markersize=8, label='SCG')
# plt.errorbar(plot_levels_gcg, plot_means_gcg, yerr=plot_stds_gcg, capsize=5, color='#16058b', linewidth=2, marker='s', markersize=8, label='unfiltered SCG')
plt.xlabel('Relative Sound Level (dB)', fontsize=18)
plt.ylabel('Pearson Correlation', fontsize=18)
plt.ylim(0, 1.1)
ax = plt.gca()
ax.set_xticks(plot_levels_scg)
ax.set_xticklabels(x_labels, fontsize=18)
ax.set_yticklabels([f"{tick:.1f}" for tick in ax.get_yticks()], fontsize=18)
# plt.legend(fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'music_similarity.png'))
plt.show()
