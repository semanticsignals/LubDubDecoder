import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from utils import compute_spectral_overlap_index


def compute_metrics(identifiers, calibrated=False):
    sim_means, sim_stds, soi_means, soi_stds = [], [], [], []
    valid_identifiers = []
    for identifier in identifiers:
        # File pattern
        if calibrated:
            gt_files = [f for f in os.listdir(base_dir) if f.startswith(f'groundtruth_{identifier}_{device}_calibrated') and f.endswith('.npy')]
            pred_files = [f for f in os.listdir(base_dir) if f.startswith(f'prediction_{identifier}_{device}_calibrated') and f.endswith('.npy')]
        else:
            gt_files = [f for f in os.listdir(base_dir) if f.startswith(f'groundtruth_{identifier}_{device}_') and 'calibrated' not in f and f.endswith('.npy')]
            pred_files = [f for f in os.listdir(base_dir) if f.startswith(f'prediction_{identifier}_{device}_') and 'calibrated' not in f and f.endswith('.npy')]
        gt_files = sorted(gt_files)
        pred_files = sorted(pred_files)
        if not gt_files:
            continue  # Skip this identifier if no groundtruth files
        results = []
        for gt_file in gt_files:
            # Extract idx/epoch
            parts = gt_file.split('_')
            idx = parts[-1].replace('.npy', '')
            # Find pred file with same identifier, device, and idx, but allow any epoch in the middle
            pred_candidates = [f for f in pred_files if f.startswith(f'prediction_{identifier}_{device}_') and f.endswith(f'_{idx}.npy')]
            if len(pred_candidates) == 1:
                pred_file = pred_candidates[0]
            elif len(pred_candidates) > 1:
                pred_file = pred_candidates[0]
            else:
                continue
            gt_batch = np.load(os.path.join(base_dir, gt_file))
            pred_batch = np.load(os.path.join(base_dir, pred_file))
            if gt_batch.shape[0] != pred_batch.shape[0]:
                raise ValueError(f"Batch size mismatch: {gt_file} vs {pred_file}")
            for i in range(gt_batch.shape[0]):
                gt = gt_batch[i].flatten()
                pred = pred_batch[i].flatten()
                value_st = 20
                value_end = 200
                sim, _ = pearsonr(gt[value_st:value_end], pred[value_st:value_end])
                soi = compute_spectral_overlap_index(gt[value_st:value_end], pred[value_st:value_end])
                results.append({'sim': sim, 'soi': soi})
        if results:
            sim_scores = [r['sim'] for r in results]
            soi_scores = [r['soi'] for r in results]
            sim_means.append(np.mean(sim_scores))
            sim_stds.append(np.std(sim_scores))
            soi_means.append(np.mean(soi_scores))
            soi_stds.append(np.std(soi_scores))
            valid_identifiers.append(identifier)
    return sim_means, sim_stds, soi_means, soi_stds, valid_identifiers

# Plotting helper
def plot_bar(sim_means, sim_stds, soi_means, soi_stds, identifiers, title, save_path):
    N = len(identifiers)
    ind = np.arange(N)
    width = 0.35
    sim_color = '#16058b'
    soi_color = '#eb7852'
    plt.figure(figsize=(max(8, N*0.8), 5))
    bar1 = plt.bar(ind - width/2, sim_means, width, yerr=sim_stds, capsize=6, label='Pearson Similarity Score', color=sim_color, hatch='//', edgecolor='white', linewidth=0)
    bar2 = plt.bar(ind + width/2, soi_means, width, yerr=soi_stds, capsize=6, label='Spectral Overlap Index', color=soi_color, hatch='..', edgecolor='white', linewidth=0)
    plt.ylabel('Score', fontsize=18)
    subject_labels = [f'Subject {i+1}' for i in range(N)]
    plt.xticks(ind, subject_labels, rotation=30, fontsize=15)
    plt.yticks(fontsize=15)
    # Draw mean lines
    if sim_means:
        mean_sim = np.mean(sim_means)
        plt.axhline(mean_sim, color=sim_color, linestyle='--', linewidth=2, label='Mean SIM')
    if soi_means:
        mean_soi = np.mean(soi_means)
        plt.axhline(mean_soi, color=soi_color, linestyle='--', linewidth=2, label='Mean SOI')
    # plt.title(title, fontsize=20)
    plt.legend(fontsize=15)
    plt.tight_layout()
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.savefig(save_path)
    plt.show()

if __name__ == "__main__":
    identifiers = [
        'bert', 'david', 'lauraine', 'nicholas', 'saksham', 'xiwen', 'yuxing',
        'caroline', 'duc', 'lydia', 'paul', 'yibo', 'zhaofeng',
        'art', 'daniel', 'jiangyifei', 'qiushi', 'shivam', 'yiwen'
    ]
    identifiers = sorted(identifiers)
    group = 'cal_8'

    signal_types = ['scg']
    devices = ['spk_earphones']

    for signal_type in signal_types:
        for device in devices:
            save_dir_uncal = f'graphs/bar/cross_{signal_type}_{device}.png'
            save_dir_cal = f'graphs/bar/cross_{signal_type}_{device}_calibrated.png'

            # Path setup
            base_dir = f"eval/cross/{signal_type}/{device}/{signal_type}_{group}_{device}"

            # Helper to compute metrics for a set of files (calibrated or not)
            # Uncalibrated
            sim_means, sim_stds, soi_means, soi_stds, valid_identifiers = compute_metrics(identifiers, calibrated=False)
            plot_bar(sim_means, sim_stds, soi_means, soi_stds, valid_identifiers, f'Cross-user (Uncalibrated) {signal_type.upper()} {device}', save_dir_uncal)
            print(f"Plotted {signal_type} {device} uncalibrated results to {save_dir_uncal}")

            # Calibrated
            sim_means, sim_stds, soi_means, soi_stds, valid_identifiers = compute_metrics(identifiers, calibrated=True)
            plot_bar(sim_means, sim_stds, soi_means, soi_stds, valid_identifiers, f'Cross-user (Calibrated) {signal_type.upper()} {device}', save_dir_cal)
            print(f"Plotted {signal_type} {device} calibrated results to {save_dir_cal}")