import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from utils import compute_spectral_overlap_index
import argparse

signal_types = ['scg', 'gcg']
devices = ['spk_earphones']
value_st = 20
value_end = 200

def single_group(signal_types, devices, value_st, value_end):
    for signal_type in signal_types:
        for device in devices:
            save_dir = f'graphs/bar/within_l_{signal_type}_{device}.png'

        # Path to all user folders
            eval_parent = f"eval/within_l/{signal_type}/{device}"
            user_folders = [d for d in os.listdir(eval_parent) if os.path.isdir(os.path.join(eval_parent, d))]
            user_folders = sorted(user_folders)

            user_labels = []
            sim_means = []
            sim_stds = []
            soi_means = []
            soi_stds = []

            for idx, user_folder in enumerate(user_folders):
                if signal_type == 'gcg' and device == 'mic_wireless' and idx == 9:
                    continue            
                eval_dir = os.path.join(eval_parent, user_folder)
                files = os.listdir(eval_dir)
                gt_files = sorted([f for f in files if f.startswith('groundtruth_') and f.endswith('.npy')])
                pred_files = sorted([f for f in files if f.startswith('prediction_') and f.endswith('.npy')])
                results = []
                for gt_file in gt_files:
                    parts = gt_file.split('_')
                    idx = parts[-1].replace('.npy', '')
                    pred_file = f"prediction_{parts[1]}_{parts[2]}_{idx}.npy"
                    if pred_file in pred_files:
                        gt_batch = np.load(os.path.join(eval_dir, gt_file))
                        pred_batch = np.load(os.path.join(eval_dir, pred_file))
                        if gt_batch.shape[0] != pred_batch.shape[0]:
                            raise ValueError(f"Batch size mismatch: {gt_file} vs {pred_file}")
                        for i in range(gt_batch.shape[0]):
                            gt = gt_batch[i].flatten()[value_st:value_end]
                            pred = pred_batch[i].flatten()[value_st:value_end]
                            sim, _ = pearsonr(gt, pred)
                            soi = compute_spectral_overlap_index(gt, pred)
                            results.append({'sim': sim, 'soi': soi})
                if results:
                    sim_scores = [r['sim'] for r in results]
                    soi_scores = [r['soi'] for r in results]
                    sim_means.append(np.mean(sim_scores))
                    sim_stds.append(np.std(sim_scores))
                    soi_means.append(np.mean(soi_scores))
                    soi_stds.append(np.std(soi_scores))
                # Extract user label from folder name
                    user_label = user_folder.split('_')[1] if '_' in user_folder else user_folder
                    user_labels.append(user_label)

        # Plot grouped bars: for each user, two bars (SIM, SOI)
            N = len(user_labels)
            ind = np.arange(N)
            width = 0.35
            sim_color = '#16058b'
            soi_color = '#eb7852'
            plt.figure(figsize=(max(8, N*0.8), 5))
            if sim_means:
                mean_sim = np.mean(sim_means)
                plt.axhline(mean_sim, color=sim_color, linestyle='--', linewidth=2, label='Mean SIM')
            if soi_means:
                mean_soi = np.mean(soi_means)
                plt.axhline(mean_soi, color=soi_color, linestyle='--', linewidth=2, label='Mean SOI')
            bar1 = plt.bar(ind - width/2, sim_means, width, yerr=sim_stds, capsize=6, label='SIM', color=sim_color, hatch='//', edgecolor='white', linewidth=0)
            bar2 = plt.bar(ind + width/2, soi_means, width, yerr=soi_stds, capsize=6, label='SOI', color=soi_color, hatch='..', edgecolor='white', linewidth=0)
            plt.ylabel('Score', fontsize=18)
            subject_labels = [f'Subject {i+1}' for i in range(N)]
            plt.xticks(ind, subject_labels, rotation=30, fontsize=15)
            plt.yticks(fontsize=15)
            plt.tight_layout()
            ax = plt.gca()
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.legend(fontsize=15)
            plt.savefig(save_dir)
            plt.show()
            plt.close()
            print(f'Plotted figure for {signal_type} - {device} to {save_dir}')

        # Print mean and std for this group
            if sim_means:
                print(f"{signal_type} - {device}: Mean SIM = {np.mean(sim_means):.4f} ± {np.std(sim_means):.4f}")
            if soi_means:
                print(f"{signal_type} - {device}: Mean SOI = {np.mean(soi_means):.4f} ± {np.std(soi_means):.4f}")

def new_func(signal_types, devices, value_st, value_end):
    for device in devices:
        eval_parent_scg = f"eval/within_avg/scg/{device}"
        eval_parent_gcg = f"eval/within_avg/gcg/{device}"
        def get_user_id(folder):
            parts = folder.split('_')
            return parts[1] if len(parts) > 1 else folder
        user_folders_scg = [d for d in os.listdir(eval_parent_scg) if os.path.isdir(os.path.join(eval_parent_scg, d))]
        user_folders_gcg = [d for d in os.listdir(eval_parent_gcg) if os.path.isdir(os.path.join(eval_parent_gcg, d))]
        # Exclude saksham for mic_wireless
        if device == 'mic_wireless':
            user_folders_scg = [d for d in user_folders_scg if 'saksham' not in d]
            user_folders_gcg = [d for d in user_folders_gcg if 'saksham' not in d]
        scg_map = {get_user_id(f): f for f in user_folders_scg}
        gcg_map = {get_user_id(f): f for f in user_folders_gcg}
        common_ids = sorted(set(scg_map.keys()) & set(gcg_map.keys()))
        subject_labels = []
        sim_means_scg = []
        sim_means_gcg = []
        sim_stds_scg = []
        sim_stds_gcg = []
        for idx, user_id in enumerate(common_ids):
            # print(user_id)
            user_folder_scg = scg_map[user_id]
            user_folder_gcg = gcg_map[user_id]
            # SCG
            eval_dir_scg = os.path.join(eval_parent_scg, user_folder_scg)
            files_scg = os.listdir(eval_dir_scg)
            gt_files_scg = sorted([f for f in files_scg if f.startswith('groundtruth_') and f.endswith('.npy')])
            pred_files_scg = sorted([f for f in files_scg if f.startswith('prediction_') and f.endswith('.npy')])
            sim_scores_scg = []
            for gt_file in gt_files_scg:
                parts = gt_file.split('_')
                idx_file = parts[-1].replace('.npy', '')
                pred_file = f"prediction_{parts[1]}_{parts[2]}_{idx_file}.npy"
                if pred_file in pred_files_scg:
                    gt_batch = np.load(os.path.join(eval_dir_scg, gt_file))
                    pred_batch = np.load(os.path.join(eval_dir_scg, pred_file))
                    if gt_batch.shape[0] != pred_batch.shape[0]:
                        raise ValueError(f"Batch size mismatch: {gt_file} vs {pred_file}")
                    for i in range(gt_batch.shape[0]):
                        gt = gt_batch[i].flatten()[value_st:value_end]
                        pred = pred_batch[i].flatten()[value_st:value_end]
                        sim, _ = pearsonr(gt, pred)
                        sim_scores_scg.append(sim)
            # GCG
            eval_dir_gcg = os.path.join(eval_parent_gcg, user_folder_gcg)
            files_gcg = os.listdir(eval_dir_gcg)
            gt_files_gcg = sorted([f for f in files_gcg if f.startswith('groundtruth_') and f.endswith('.npy')])
            pred_files_gcg = sorted([f for f in files_gcg if f.startswith('prediction_') and f.endswith('.npy')])
            sim_scores_gcg = []
            for gt_file in gt_files_gcg:
                parts = gt_file.split('_')
                idx_file = parts[-1].replace('.npy', '')
                pred_file = f"prediction_{parts[1]}_{parts[2]}_{idx_file}.npy"
                if pred_file in pred_files_gcg:
                    gt_batch = np.load(os.path.join(eval_dir_gcg, gt_file))
                    pred_batch = np.load(os.path.join(eval_dir_gcg, pred_file))
                    if gt_batch.shape[0] != pred_batch.shape[0]:
                        raise ValueError(f"Batch size mismatch: {gt_file} vs {pred_file}")
                    for i in range(gt_batch.shape[0]):
                        gt = gt_batch[i].flatten()[value_st:value_end]
                        pred = pred_batch[i].flatten()[value_st:value_end]
                        sim, _ = pearsonr(gt, pred)
                        sim_scores_gcg.append(sim)
            # Only add if both have results
            if sim_scores_scg and sim_scores_gcg:
                sim_means_scg.append(np.mean(sim_scores_scg))
                sim_stds_scg.append(np.std(sim_scores_scg))
                sim_means_gcg.append(np.mean(sim_scores_gcg))
                sim_stds_gcg.append(np.std(sim_scores_gcg))
                subject_labels.append(f"Subject {len(subject_labels)+1}")
        # Plot grouped bars: for each subject, two bars (SCG, GCG)
        N = len(subject_labels)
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
        plt.xticks(ind, subject_labels, rotation=30, fontsize=15)
        plt.yticks(fontsize=15)
        plt.tight_layout()
        ax = plt.gca()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.legend(fontsize=15)
        save_dir = f'graphs/bar/within_avg_similarity_{device}.png'
        plt.savefig(save_dir)
        plt.show()
        plt.close()
        print(f'Plotted similarity figure for {device} to {save_dir}')
        # Print mean and std for each metric
        if sim_means_scg:
            print(f"{device}: Mean SCG SIM = {np.mean(sim_means_scg):.4f} ± {np.std(sim_means_scg):.4f}")
        if sim_means_gcg:
            print(f"{device}: Mean GCG SIM = {np.mean(sim_means_gcg):.4f} ± {np.std(sim_means_gcg):.4f}")

if __name__ == "__main__":
    # single_group(signal_types, devices, value_st, value_end)
    new_func(signal_types, devices, value_st, value_end)
