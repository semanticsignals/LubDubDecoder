import os
import csv
import glob
import torch
import argparse
import statistics
import numpy as np
# import scipy.signal
# import pandas as pd
# import torch.nn as nn
# from tqdm import tqdm
# import torch.optim as optim
from scipy.stats import pearsonr
# from sklearn.model_selection import KFold
# from torch.utils.data import Dataset, DataLoader
# from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

from model_orig import PCGtoSCG_Orig
# from plot_npy import plot_eval_results
from dataset import MultiSignalSegmentDataset
from utils import compute_spectral_overlap_index

# Main function
if __name__ == "__main__":
    print('JOB STARTED\n')
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data", help='Path to the data folder')
    parser.add_argument('--config_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output", help='Path to the config folder')
    parser.add_argument('--label_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_cycle", help='Path to the label folder')
    parser.add_argument('--signal_type', type=str, default='gcg', help='Type of signal to process (e.g., scg)')
    parser.add_argument('--segment_length', type=int, default=400, help='Segment length in samples')
    parser.add_argument('--identifiers', nargs='+', default=['yuxing'], help='List of identifiers')
    parser.add_argument('--device_list', nargs='+', default=['mic_wired', 'mic_wireless', 'spk_earphones', 'spk_headphones', 'spk_bone_conduction'], help='List of devices')
    args = parser.parse_args()

    data_folder = args.data_folder
    config_folder = args.config_folder
    label_folder = args.label_folder
    signal_type = args.signal_type
    segment_length = args.segment_length
    identifiers = args.identifiers
    device_list = args.device_list
    batch_size = 16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)

    eval_device_dir = f'eval/device/{signal_type}'
    os.makedirs(eval_device_dir, exist_ok=True)

    src_device_list = [d for d in device_list if d != 'spk_earphones']
    tgt_device_list = ['spk_earphones']

    for identifier in identifiers:
        eval_save_dir = os.path.join(eval_device_dir, identifier)
        os.makedirs(eval_save_dir, exist_ok=True)
        metrics_matrix = [[None for _ in device_list] for _ in device_list]
        metrics_matrix_std = [[None for _ in device_list] for _ in device_list]
        for src_idx, src in enumerate(src_device_list):
            for tgt_idx, tgt in enumerate(tgt_device_list):
                if src == tgt:
                    continue
                recon_path = f"data/cross_device/{identifier}/{identifier}_{src}_from_{tgt}.npy"
                if not os.path.exists(recon_path):
                    print(f"Reconstruction file not found: {recon_path}")
                    continue
                recon_data = np.load(recon_path)  # shape (num_segments, segment_length)
                # Load ground truth segments using MultiSignalSegmentDataset
                gt_dataset = MultiSignalSegmentDataset(identifiers=[identifier], groups=[src], signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder, cycle_num=200)
                if len(gt_dataset) == 0:
                    print(f"No ground truth for {identifier} {src}")
                    continue
                gt_segments = []
                for i in range(min(len(gt_dataset), recon_data.shape[0])):
                    _, gt, _ = gt_dataset[i]
                    if torch.is_tensor(gt):
                        gt = gt.cpu().numpy()
                    else:
                        gt = np.array(gt)
                    if gt.shape[0] == segment_length:
                        gt_segments.append(gt)
                if len(gt_segments) == 0:
                    print(f"No valid ground truth segments for {identifier} {src}")
                    continue
                gt_segments = np.stack(gt_segments)
                # Get original input signal (from src device)
                orig_inputs = []
                for i in range(min(len(gt_dataset), recon_data.shape[0])):
                    orig_in, _ , _ = gt_dataset[i]
                    if torch.is_tensor(orig_in):
                        orig_in = orig_in.cpu().numpy()
                    else:
                        orig_in = np.array(orig_in)
                    if orig_in.shape[0] == segment_length:
                        orig_inputs.append(orig_in)
                orig_inputs = np.stack(orig_inputs)
                # Load best model weights 
                model_path = [f for f in os.listdir(f"pth/within_{signal_type}/{identifier}") if f.startswith(f"within_{identifier}_{src}_") and f.endswith('.pth')]
                if not model_path:
                    print(f"Model not found: {model_path}")
                    continue
                model_path = os.path.join(f"pth/within_{signal_type}/{identifier}", model_path[0])
                model = PCGtoSCG_Orig()
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.to(device)
                model.eval()
                num_segments = len(gt_segments)
                predictions = []
                groundtruth_batches = []
                for start in range(0, num_segments, batch_size):
                    end = min(start + batch_size, num_segments)
                    batch_inputs = torch.tensor(recon_data[start:end], dtype=torch.float32).to(device)
                    batch_gt = gt_segments[start:end]
                    with torch.no_grad():
                        batch_outputs = model(batch_inputs.unsqueeze(1))
                        batch_outputs = batch_outputs.squeeze(1).cpu().numpy()
                    predictions.append(batch_outputs)
                    groundtruth_batches.append(batch_gt)
                    # Save batch groundtruth and prediction
                    gt_save_path = os.path.join(eval_save_dir, f"groundtruth_{identifier}_{src}_batch{start//batch_size}.npy")
                    pred_save_path = os.path.join(eval_save_dir, f"prediction_{identifier}_{src}_batch{start//batch_size}.npy")
                    np.save(gt_save_path, batch_gt)
                    np.save(pred_save_path, batch_outputs)
                    # Only plot the first batch
                    if start == 0:
                        fig, axes = plt.subplots(batch_size, 1, figsize=(8, batch_size*2))
                        for i in range(batch_size):
                            if i >= end - start or i >= len(gt_segments) or i >= len(recon_data) or i >= len(orig_inputs):
                                break
                            ax = axes[i]
                            ax.plot(orig_inputs[i], color='darkgoldenrod', label='Original Input', alpha=0.7)
                            ax.plot(recon_data[i], color='green', label='Reconstructed Input', alpha=0.7)
                            ax.plot(batch_outputs[i], color='red', label='Prediction')
                            ax.plot(gt_segments[i], color='blue', label='Ground Truth')
                            ax.legend(loc='upper right', fontsize='small')
                            ax.set_title(f'Segment {i+1}')
                        plt.tight_layout()
                        plot_path = os.path.join(eval_save_dir, f"{identifier}_{src}_from_{tgt}_batch.png")
                        plt.savefig(plot_path)
                        plt.close(fig)
                        print(f"Saved batch plot to {plot_path}")
                predictions = np.concatenate(predictions, axis=0)
                # Metrics
                soi_ls, sim_ls, cos_ls = [], [], []
                for gt, pred in zip(gt_segments, predictions):
                    valuable_gt = gt[20:200]
                    valuable_pred = pred[20:200]
                    soi = compute_spectral_overlap_index(valuable_gt.flatten(), valuable_pred.flatten())
                    soi_ls.append(soi)
                    sim, _ = pearsonr(valuable_gt, valuable_pred)
                    sim_ls.append(sim)
                avg_sim = statistics.mean(sim_ls)
                std_sim = statistics.stdev(sim_ls)
                avg_soi = statistics.mean(soi_ls)
                metrics_matrix[src_idx][tgt_idx] = f"{avg_sim:.4f}"
                metrics_matrix_std[src_idx][tgt_idx] = f"{std_sim:.4f}"
                print(f"{identifier} {src} from {tgt} - SIM: {avg_sim:.4f}, SOI: {avg_soi:.4f} (std: {std_sim:.4f})")
        # Save metrics matrix as CSV for this user
        csv_path = os.path.join(eval_save_dir, f"{identifier}_{signal_type}_cross_device_metrics.csv")
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['to/from'] + tgt_device_list)
            for src_idx, src in enumerate(src_device_list):
                row = [src] + [metrics_matrix[src_idx][tgt_idx] if metrics_matrix[src_idx][tgt_idx] is not None else '' for tgt_idx in range(len(device_list))]
                writer.writerow(row)
        print(f"Saved cross-device metrics CSV to {csv_path}")
        csv_std_path = os.path.join(eval_save_dir, f"{identifier}_{signal_type}_cross_device_metrics_std.csv")
        with open(csv_std_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['to/from'] + tgt_device_list)
            for src_idx, src in enumerate(src_device_list):
                row = [src] + [metrics_matrix_std[src_idx][tgt_idx] if metrics_matrix_std[src_idx][tgt_idx] is not None else '' for tgt_idx in range(len(device_list))]
                writer.writerow(row)
        print(f"Saved cross-device metrics std CSV to {csv_std_path}")
