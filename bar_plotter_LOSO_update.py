import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from utils import compute_spectral_overlap_index

def get_subjects(signal_type, device, group):
    folder = f"eval/cross/{signal_type}/{device}/{signal_type}_{group}_{device}"
    files = os.listdir(folder)
    subjects = set()
    for f in files:
        if f.startswith('groundtruth_') and f.endswith('.npy'):
            parts = f.split('_')
            subjects.add(parts[1])
    return sorted(subjects)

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

def plot_cross_user_bar(devices, group):
    for device in devices:
        signal_types = ['scg']
        subject_set = set()
        for signal_type in signal_types:
            subjects = get_subjects(signal_type, device, group)
            subject_set.update(subjects)
        subjects = sorted(subject_set)
        sim_means_scg = []
        sim_stds_scg = []
        sim_means_gcg = []
        sim_stds_gcg = []
        valid_subjects = []
        for idx, subject in enumerate(subjects):
            sim_scores_scg = get_similarity_scores('scg', device, group, subject)
            sim_scores_gcg = get_similarity_scores('gcg', device, group, subject)
            if sim_scores_scg and sim_scores_gcg:
                sim_means_scg.append(np.mean(sim_scores_scg))
                sim_stds_scg.append(np.std(sim_scores_scg))
                sim_means_gcg.append(np.mean(sim_scores_gcg))
                sim_stds_gcg.append(np.std(sim_scores_gcg))
                valid_subjects.append(subject)
        N = len(valid_subjects)
        ind = np.arange(N)
        width = 0.35
        scg_color = '#16058b'
        gcg_color = '#eb7852'
        plt.figure(figsize=(max(8, N*0.8), 5))
        bar1 = plt.bar(ind - width/2, sim_means_scg, width, yerr=sim_stds_scg, capsize=6, label='SCG', color=scg_color, hatch='//', edgecolor='white', linewidth=0)
        bar2 = plt.bar(ind + width/2, sim_means_gcg, width, yerr=sim_stds_gcg, capsize=6, label='GCG', color=gcg_color, hatch='..', edgecolor='white', linewidth=0)
        # Horizontal dashed lines for overall mean
        if sim_means_scg:
            mean_s = np.mean(sim_means_scg)
            plt.axhline(mean_s, color=scg_color, linestyle='--', linewidth=2, label='Mean SCG')
        if sim_means_gcg:
            mean_g = np.mean(sim_means_gcg)
            plt.axhline(mean_g, color=gcg_color, linestyle='--', linewidth=2, label='Mean GCG')
        plt.ylabel('Pearson Correlation', fontsize=18)
        subject_labels = [f'Subject {i+1}' for i in range(N)]
        plt.xticks(ind, subject_labels, rotation=30, fontsize=15)
        plt.yticks(fontsize=15)
        plt.tight_layout()
        ax = plt.gca()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.legend(fontsize=15)
        save_dir = f'graphs/bar/cross_similarity_{device}.png'
        plt.savefig(save_dir)
        plt.show()
        plt.close()
        print(f'Plotted cross-user similarity figure for {device} to {save_dir}')
        # Print mean and std for each metric
        if sim_means_scg:
            print(f"{device}: Mean SCG SIM = {np.mean(sim_means_scg):.4f} ± {np.std(sim_means_scg):.4f}")
        if sim_means_gcg:
            print(f"{device}: Mean GCG SIM = {np.mean(sim_means_gcg):.4f} ± {np.std(sim_means_gcg):.4f}")

if __name__ == "__main__":
    devices = ['spk_earphones']
    group = 'cal_180_10ep'
    plot_cross_user_bar(devices, group)
