import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from utils import compute_spectral_overlap_index

# Configuration
signal_types = ['scg']
devices = ['spk_earphones']
group = 'cal_150_10ep'
value_st = 20
value_end = 200

def get_within_user_results(signal_type, device):
    """Get within-user results similar to bar_plotter_within_user.py"""
    eval_parent = f"eval/within/{signal_type}/{device}"
    user_folders = [d for d in os.listdir(eval_parent) if os.path.isdir(os.path.join(eval_parent, d))]
    user_folders = sorted(user_folders)
    
    sim_means = []
    sim_stds = []
    
    for idx, user_folder in enumerate(user_folders):
        # Skip saksham for mic_wireless and gcg
        if signal_type == 'gcg' and device == 'mic_wireless' and 'saksham' in user_folder:
            continue
            
        eval_dir = os.path.join(eval_parent, user_folder)
        files = os.listdir(eval_dir)
        gt_files = sorted([f for f in files if f.startswith('groundtruth_') and f.endswith('.npy')])
        pred_files = sorted([f for f in files if f.startswith('prediction_') and f.endswith('.npy')])
        
        sim_scores = []
        for gt_file in gt_files:
            parts = gt_file.split('_')
            idx_file = parts[-1].replace('.npy', '')
            pred_file = f"prediction_{parts[1]}_{parts[2]}_{idx_file}.npy"
            if pred_file in pred_files:
                gt_batch = np.load(os.path.join(eval_dir, gt_file))
                pred_batch = np.load(os.path.join(eval_dir, pred_file))
                if gt_batch.shape[0] != pred_batch.shape[0]:
                    raise ValueError(f"Batch size mismatch: {gt_file} vs {pred_file}")
                for i in range(gt_batch.shape[0]):
                    gt = gt_batch[i].flatten()[value_st:value_end]
                    pred = pred_batch[i].flatten()[value_st:value_end]
                    sim, _ = pearsonr(gt, pred)
                    sim_scores.append(sim)
        
        if sim_scores:
            sim_means.append(np.mean(sim_scores))
            sim_stds.append(np.std(sim_scores))
    
    return sim_means, sim_stds

def get_cross_user_results(signal_type, device, group=group):
    """Get cross-user results similar to bar_plotter_LOSO_update.py"""
    folder = f"eval/cross/{signal_type}/{device}/{signal_type}_{group}_{device}"
    files = os.listdir(folder)
    
    # Get subjects
    subjects = set()
    for f in files:
        if f.startswith('groundtruth_') and f.endswith('.npy'):
            parts = f.split('_')
            subjects.add(parts[1])
    subjects = sorted(subjects)
    
    sim_means = []
    sim_stds = []
    
    for subject in subjects:
        gt_files = [f for f in files if f.startswith(f'groundtruth_{subject}_{device}_') and 'calibrated' in f and f.endswith('.npy')]
        pred_files = [f for f in files if f.startswith(f'prediction_{subject}_{device}_') and 'calibrated' in f and f.endswith('.npy')]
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
                gt = gt_batch[i].flatten()[value_st:value_end]
                pred = pred_batch[i].flatten()[value_st:value_end]
                sim, _ = pearsonr(gt, pred)
                sim_scores.append(sim)
        
        if sim_scores:
            sim_means.append(np.mean(sim_scores))
            sim_stds.append(np.std(sim_scores))
    
    return sim_means, sim_stds

def plot_comparison_bars(signal_type, device):
    """Plot comparison between within-user and cross-user results for a specific signal type"""
    # Get data
    within_means, within_stds = get_within_user_results(signal_type, device)
    cross_means, cross_stds = get_cross_user_results(signal_type, device)
    
    # Ensure same number of subjects
    min_subjects = min(len(within_means), len(cross_means))
    within_means = within_means[:min_subjects]
    within_stds = within_stds[:min_subjects]
    cross_means = cross_means[:min_subjects]
    cross_stds = cross_stds[:min_subjects]
    
    N = len(within_means)
    ind = np.arange(N)
    width = 0.35
    
    cross_color = '#16058b'
    within_color = '#eb7852'
    
    plt.figure(figsize=(max(8, N*0.8), 5))
    
    # Plot bars
    bar1 = plt.bar(ind - width/2, within_means, width, yerr=within_stds, capsize=6, 
                   label='Within-User', color=within_color, hatch='..', edgecolor='white', linewidth=0)
    bar2 = plt.bar(ind + width/2, cross_means, width, yerr=cross_stds, capsize=6, 
                   label='Cross-User', color=cross_color, hatch='//', edgecolor='white', linewidth=0)

    # Add mean lines
    if within_means:
        mean_within = np.mean(within_means)
        plt.axhline(mean_within, color=within_color, linestyle='--', linewidth=2, 
                   label=f'Mean Within-User')
    if cross_means:
        mean_cross = np.mean(cross_means)
        plt.axhline(mean_cross, color=cross_color, linestyle='--', linewidth=2, 
                   label=f'Mean Cross-User')
    
    plt.ylabel('Pearson Correlation', fontsize=20)
    # plt.xlabel('Subjects', fontsize=18)
    # plt.title(f'{signal_type.upper()} - {device.replace("_", " ").title()}', fontsize=20)
    
    subject_labels = [f'S{i+1}' for i in range(N)]
    plt.xticks(ind, subject_labels, rotation=0, fontsize=18)
    plt.yticks(fontsize=18)
    
    # Styling
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.legend(fontsize=15, loc='lower left', framealpha=0.9)
    plt.tight_layout()
    
    # Save
    save_dir = f'graphs/bar/comparison_{signal_type}_{device}.pdf'
    os.makedirs('graphs/bar', exist_ok=True)
    plt.savefig(save_dir, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    print(f'Plotted comparison figure for {signal_type} - {device} to {save_dir}')
    
    # Print statistics
    if within_means:
        print(f"{signal_type.upper()} - {device}: Within-User Mean = {np.mean(within_means):.4f} ± {np.std(within_means):.4f}")
    if cross_means:
        print(f"{signal_type.upper()} - {device}: Cross-User Mean = {np.mean(cross_means):.4f} ± {np.std(cross_means):.4f}")
    
    return within_means, cross_means

def plot_signal_comparison_bars(device):
    """Plot comparison between SCG and GCG for both within and cross user scenarios"""
    # Get data for both signal types
    scg_within_means, scg_within_stds = get_within_user_results('scg', device)
    scg_cross_means, scg_cross_stds = get_cross_user_results('scg', device)
    gcg_within_means, gcg_within_stds = get_within_user_results('gcg', device)
    gcg_cross_means, gcg_cross_stds = get_cross_user_results('gcg', device)
    
    # Ensure same number of subjects
    min_subjects = min(len(scg_within_means), len(scg_cross_means), 
                      len(gcg_within_means), len(gcg_cross_means))
    
    scg_within_means = scg_within_means[:min_subjects]
    scg_cross_means = scg_cross_means[:min_subjects]
    gcg_within_means = gcg_within_means[:min_subjects]
    gcg_cross_means = gcg_cross_means[:min_subjects]
    
    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    N = len(scg_within_means)
    ind = np.arange(N)
    width = 0.35
    
    scg_color = '#16058b'
    gcg_color = '#eb7852'
    
    # Plot 1: Within-User comparison
    ax1.bar(ind - width/2, scg_within_means, width, yerr=scg_within_stds, capsize=6,
            label='SCG', color=scg_color, hatch='//', edgecolor='white', linewidth=0)
    ax1.bar(ind + width/2, gcg_within_means, width, yerr=gcg_within_stds, capsize=6,
            label='GCG', color=gcg_color, hatch='..', edgecolor='white', linewidth=0)
    
    # Add mean lines for within-user
    if scg_within_means:
        mean_scg_within = np.mean(scg_within_means)
        ax1.axhline(mean_scg_within, color=scg_color, linestyle='--', linewidth=2, 
                   label=f'Mean SCG ({mean_scg_within:.3f})')
    if gcg_within_means:
        mean_gcg_within = np.mean(gcg_within_means)
        ax1.axhline(mean_gcg_within, color=gcg_color, linestyle='--', linewidth=2, 
                   label=f'Mean GCG ({mean_gcg_within:.3f})')
    
    ax1.set_ylabel('Pearson Correlation', fontsize=16)
    ax1.set_xlabel('Subjects', fontsize=16)
    ax1.set_title('Within-User Performance', fontsize=18)
    subject_labels = [f'S{i+1}' for i in range(N)]
    ax1.set_xticks(ind)
    ax1.set_xticklabels(subject_labels, rotation=30, fontsize=12)
    ax1.tick_params(axis='y', labelsize=12)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(fontsize=11)
    
    # Plot 2: Cross-User comparison
    ax2.bar(ind - width/2, scg_cross_means, width, yerr=scg_cross_stds, capsize=6,
            label='SCG', color=scg_color, hatch='//', edgecolor='white', linewidth=0)
    ax2.bar(ind + width/2, gcg_cross_means, width, yerr=gcg_cross_stds, capsize=6,
            label='GCG', color=gcg_color, hatch='..', edgecolor='white', linewidth=0)
    
    # Add mean lines for cross-user
    if scg_cross_means:
        mean_scg_cross = np.mean(scg_cross_means)
        ax2.axhline(mean_scg_cross, color=scg_color, linestyle='--', linewidth=2, 
                   label=f'Mean SCG ({mean_scg_cross:.3f})')
    if gcg_cross_means:
        mean_gcg_cross = np.mean(gcg_cross_means)
        ax2.axhline(mean_gcg_cross, color=gcg_color, linestyle='--', linewidth=2, 
                   label=f'Mean GCG ({mean_gcg_cross:.3f})')
    
    ax2.set_ylabel('Pearson Correlation', fontsize=16)
    ax2.set_xlabel('Subjects', fontsize=16)
    ax2.set_title('Cross-User Performance', fontsize=18)
    ax2.set_xticks(ind)
    ax2.set_xticklabels(subject_labels, rotation=30, fontsize=12)
    ax2.tick_params(axis='y', labelsize=12)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(fontsize=11)
    
    plt.suptitle(f'SCG vs GCG Performance Comparison - {device.replace("_", " ").title()}', 
                fontsize=20, y=1.02)
    plt.tight_layout()
    
    # Save
    save_dir = f'graphs/bar/signal_comparison_{device}.png'
    os.makedirs('graphs/bar', exist_ok=True)
    plt.savefig(save_dir, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    print(f'Plotted signal comparison figure for {device} to {save_dir}')
    
    # Print detailed statistics
    print(f"\n{device.replace('_', ' ').title()} Results:")
    print(f"Within-User SCG: {np.mean(scg_within_means):.4f} ± {np.std(scg_within_means):.4f}")
    print(f"Within-User GCG: {np.mean(gcg_within_means):.4f} ± {np.std(gcg_within_means):.4f}")
    print(f"Cross-User SCG: {np.mean(scg_cross_means):.4f} ± {np.std(scg_cross_means):.4f}")
    print(f"Cross-User GCG: {np.mean(gcg_cross_means):.4f} ± {np.std(gcg_cross_means):.4f}")

def main():
    """Main function to generate all plots"""
    print("Generating comprehensive bar plots...")
    
    for device in devices:
        print(f"\nProcessing device: {device}")
        
        # Plot individual comparisons (within vs cross for each signal type)
        for signal_type in signal_types:
            plot_comparison_bars(signal_type, device)
        
        # Plot signal type comparisons (SCG vs GCG for both scenarios)
        # plot_signal_comparison_bars(device)
    
    print("\nAll plots generated successfully!")

if __name__ == "__main__":
    main()