# Participants' BMI
participant_bmi = {
    'david': 21.22000905,
    'jiangyifei': 21.70512943,
    'xiwen': 20.76124567,
    'yiwen': 18.16620425,
    'paul': 20.77562327,
    'qiushi': 24.89706023,
    'daniel': 28.87149675,
    'art': 21.79820239,
    'caroline': 19.4921875,
    'saksham': 25.1063327,
    'duc': 21.71806609,
    'allison': 54000,
    'sarah': 24.96106649,
    'bert': 21.2585034,
    'akshay': 35.2194957,
    'yuxing': 31.09789075
}

participant_gender = {
    'daniel': 'Male',
    'david': 'Male',
    'duc': 'Male',
    'jiangyifei': 'Male',
    'lauraine': 'Female',
    'lydia': 'Female',
    'xiwen': 'Female',
    'yibo': 'Female',
    'yiwen': 'Male',
    'nicholas': 'Male',
    'shivam': 'Male',
    'paul': 'Male',
    'qiushi': 'Male',
    'art': 'Male',
    'caroline': 'Female',
    'saksham': 'Male',
    'bert': 'Male',
    'yuxing': "Male",
    'zhaofeng': 'Male',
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

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

def get_similarity_scores(signal_type, device, group, subject):
    folder = f"eval/cross/{signal_type}/{device}/{signal_type}_{group}_{device}"
    gt_files = [f for f in os.listdir(folder) if f.startswith(f'groundtruth_{subject}_{device}_') and 'calibrated' in f and f.endswith('.npy')]
    pred_files = [f for f in os.listdir(folder) if f.startswith(f'prediction_{subject}_{device}_') and 'calibrated' in f and f.endswith('.npy')]
    gt_files = sorted(gt_files)
    pred_files = sorted(pred_files)
    sim_scores = []
    for gt_file in gt_files:
        parts = gt_file.split('_')
        idx = parts[-1].replace('.npy', '')
        pred_candidates = [f for f in pred_files if f.endswith(f'_{idx}.npy')]
        if not pred_candidates:
            continue
        pred_file = pred_candidates[0]
        gt_batch = np.load(os.path.join(folder, gt_file))
        pred_batch = np.load(os.path.join(folder, pred_file))
        if gt_batch.shape[0] != pred_batch.shape[0]:
            raise ValueError(f"Batch size mismatch: {gt_file} vs {pred_file}")
        for i in range(gt_batch.shape[0]):
            gt = gt_batch[i].flatten()[20:200]
            pred = pred_batch[i].flatten()[20:200]
            sim, _ = pearsonr(gt, pred)
            sim_scores.append(sim)
    return sim_scores

def plot_bmi_subgroup_bar(device, group):
    signal_types = ['scg', 'gcg']
    bmi_labels = ['Under', 'Normal', 'Over', 'Obese']
    sim_means_scg = []
    sim_stds_scg = []
    sim_means_gcg = []
    sim_stds_gcg = []
    user_counts = []
    for i, bmi_group in enumerate(bmi_labels):
        subjects = bmi_groups[bmi_group]
        used_subjects = []
        # SCG
        scg_scores = []
        for subject in subjects:
            scores = get_similarity_scores('scg', device, group, subject)
            if scores:
                scg_scores.extend(scores)
                used_subjects.append(subject)
        # GCG
        gcg_scores = []
        for subject in subjects:
            scores = get_similarity_scores('gcg', device, group, subject)
            if scores:
                gcg_scores.extend(scores)
                if subject not in used_subjects and scores:
                    used_subjects.append(subject)
        # Only add if both have results
        if scg_scores and gcg_scores:
            mean_scg = np.mean(scg_scores)
            std_scg = np.std(scg_scores)
            mean_gcg = np.mean(gcg_scores)
            std_gcg = np.std(gcg_scores)
            sim_means_scg.append(mean_scg)
            sim_stds_scg.append(std_scg)
            sim_means_gcg.append(mean_gcg)
            sim_stds_gcg.append(std_gcg)
            user_counts.append(len(used_subjects))
            print(f"{device} | {bmi_group}: SCG SIM = {mean_scg:.4f} ± {std_scg:.4f}, GCG SIM = {mean_gcg:.4f} ± {std_gcg:.4f}")
            print(f"{device} | {bmi_group}: Users used: {used_subjects}")
        else:
            sim_means_scg.append(np.nan)
            sim_stds_scg.append(np.nan)
            sim_means_gcg.append(np.nan)
            sim_stds_gcg.append(np.nan)
            user_counts.append(len(used_subjects))
            print(f"{device} | {bmi_group}: Not enough data for both SCG and GCG.")
            print(f"{device} | {bmi_group}: Users used: {used_subjects}")
    N = len(bmi_labels)
    ind = np.arange(N)
    width = 0.35
    scg_color = '#16058b'
    gcg_color = '#eb7852'
    plt.figure(figsize=(8, 5))
    bar1 = plt.bar(ind - width/2, sim_means_scg, width, yerr=sim_stds_scg, capsize=6, label='SCG', color=scg_color, hatch='//', edgecolor='white', linewidth=0)
    bar2 = plt.bar(ind + width/2, sim_means_gcg, width, yerr=sim_stds_gcg, capsize=6, label='GCG', color=gcg_color, hatch='..', edgecolor='white', linewidth=0)
    if not np.isnan(sim_means_scg).all():
        mean_s = np.nanmean(sim_means_scg)
        plt.axhline(mean_s, color=scg_color, linestyle='--', linewidth=2, label='Mean SCG')
    if not np.isnan(sim_means_gcg).all():
        mean_g = np.nanmean(sim_means_gcg)
        plt.axhline(mean_g, color=gcg_color, linestyle='--', linewidth=2, label='Mean GCG')
    plt.ylabel('Pearson Correlation', fontsize=18)
    xtick_labels = [f'{bmi} (n={count})' for bmi, count in zip(bmi_labels, user_counts)]
    plt.xticks(ind, xtick_labels, rotation=0, fontsize=15)
    plt.yticks(fontsize=15)
    plt.tight_layout()
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.legend(fontsize=15, loc='lower left', framealpha=0.9)
    save_dir = f'graphs/bar/bmi_similarity_{device}.pdf'
    plt.savefig(save_dir)
    plt.show()
    plt.close()
    print(f'Plotted BMI subgroup similarity figure for {device} to {save_dir}')
    # Print mean and std for each metric
    if not np.isnan(sim_means_scg).all():
        print(f"{device}: Mean SCG SIM = {np.nanmean(sim_means_scg):.4f} ± {np.nanstd(sim_means_scg):.4f}")
    if not np.isnan(sim_means_gcg).all():
        print(f"{device}: Mean GCG SIM = {np.nanmean(sim_means_gcg):.4f} ± {np.nanstd(sim_means_gcg):.4f}")

def plot_gender_subgroup_bar(device, group):
    gender_labels = ['Male', 'Female']
    sim_means_scg = []
    sim_stds_scg = []
    sim_means_gcg = []
    sim_stds_gcg = []
    user_counts = []
    for gender in gender_labels:
        subjects = [p for p, g in participant_gender.items() if g == gender]
        used_subjects = []
        # SCG
        scg_scores = []
        for subject in subjects:
            scores = get_similarity_scores('scg', device, group, subject)
            if scores:
                scg_scores.extend(scores)
                used_subjects.append(subject)
        # GCG
        gcg_scores = []
        for subject in subjects:
            scores = get_similarity_scores('gcg', device, group, subject)
            if scores:
                gcg_scores.extend(scores)
                if subject not in used_subjects and scores:
                    used_subjects.append(subject)
        # Only add if both have results
        if scg_scores and gcg_scores:
            mean_scg = np.mean(scg_scores)
            std_scg = np.std(scg_scores)
            mean_gcg = np.mean(gcg_scores)
            std_gcg = np.std(gcg_scores)
            sim_means_scg.append(mean_scg)
            sim_stds_scg.append(std_scg)
            sim_means_gcg.append(mean_gcg)
            sim_stds_gcg.append(std_gcg)
            user_counts.append(len(used_subjects))
            print(f"{device} | {gender}: SCG SIM = {mean_scg:.4f} ± {std_scg:.4f}, GCG SIM = {mean_gcg:.4f} ± {std_gcg:.4f}")
            print(f"{device} | {gender}: Users used: {used_subjects}")
        else:
            sim_means_scg.append(np.nan)
            sim_stds_scg.append(np.nan)
            sim_means_gcg.append(np.nan)
            sim_stds_gcg.append(np.nan)
            user_counts.append(len(used_subjects))
            print(f"{device} | {gender}: Not enough data for both SCG and GCG.")
            print(f"{device} | {gender}: Users used: {used_subjects}")
    N = len(gender_labels)
    ind = np.arange(N)
    width = 0.35
    scg_color = '#16058b'
    gcg_color = '#eb7852'
    plt.figure(figsize=(5, 5))
    bar1 = plt.bar(ind - width/2, sim_means_scg, width, yerr=sim_stds_scg, capsize=6, label='SCG', color=scg_color, hatch='//', edgecolor='white', linewidth=0)
    bar2 = plt.bar(ind + width/2, sim_means_gcg, width, yerr=sim_stds_gcg, capsize=6, label='GCG', color=gcg_color, hatch='..', edgecolor='white', linewidth=0)
    if not np.isnan(sim_means_scg).all():
        mean_s = np.nanmean(sim_means_scg)
        plt.axhline(mean_s, color=scg_color, linestyle='--', linewidth=2, label='Mean SCG')
    if not np.isnan(sim_means_gcg).all():
        mean_g = np.nanmean(sim_means_gcg)
        plt.axhline(mean_g, color=gcg_color, linestyle='--', linewidth=2, label='Mean GCG')
    plt.ylabel('Pearson Correlation', fontsize=18)
    xtick_labels = [f'{gender} (n={count})' for gender, count in zip(gender_labels, user_counts)]
    plt.xticks(ind, xtick_labels, rotation=0, fontsize=15)
    plt.yticks(fontsize=15)
    plt.tight_layout()
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.legend(fontsize=15, loc='lower left', framealpha=0.9)
    save_dir = f'graphs/bar/gender_similarity_{device}.pdf'
    plt.savefig(save_dir)
    plt.show()
    plt.close()
    print(f'Plotted gender subgroup similarity figure for {device} to {save_dir}')
    # Print mean and std for each metric
    if not np.isnan(sim_means_scg).all():
        print(f"{device}: Mean SCG SIM = {np.nanmean(sim_means_scg):.4f} ± {np.nanstd(sim_means_scg):.4f}")
    if not np.isnan(sim_means_gcg).all():
        print(f"{device}: Mean GCG SIM = {np.nanmean(sim_means_gcg):.4f} ± {np.nanstd(sim_means_gcg):.4f}")


if __name__ == "__main__":
    devices = ['spk_earphones']
    group = 'cal_5_10ep'
    for device in devices:
        plot_bmi_subgroup_bar(device, group)
        plot_gender_subgroup_bar(device, group)

