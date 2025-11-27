import os
import argparse
import numpy as np
import torch
import statistics
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from model_orig import PCGtoSCG_Orig
from utils import compute_spectral_overlap_index
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import csv

from dataset import MultiSignalSegmentDataset


def make_pairs(eartip_files, eartip_data, gt_segments):
    """Create input-output pairs from specified eartip files"""
    inear_list, gt_list = [], []
    for eartip_file in eartip_files:
        if eartip_file in eartip_data:
            eartip_segments = eartip_data[eartip_file]
            n = min(len(eartip_segments), len(gt_segments))
            inear_list.append(eartip_segments[:n])
            gt_list.append(gt_segments[:n])
    inear = np.concatenate(inear_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    return inear, gt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--eartips_folder', type=str, default='data/eartips', help='Path to eartips npy files')
    parser.add_argument('--signal_type', type=str, default='scg', help='Target signal type: scg or gcg')
    parser.add_argument('--groundtruth_identifier', type=str, default='xiwen', help='Identifier for groundtruth')
    parser.add_argument('--train_groundtruth_group', type=str, default='mic_wired', help='Group for training groundtruth')
    parser.add_argument('--eval_groundtruth_group', type=str, default='mic_wireless', help='Group for evaluation groundtruth')
    parser.add_argument('--segment_length', type=int, default=400, help='Segment length')
    parser.add_argument('--train_eartips', nargs='+', type=str, default=['white_tip.npy'], help='Eartip files to train on')
    parser.add_argument('--test_eartips', nargs='+', type=str, default=['black_foam.npy', 'black_tip.npy', 'gray_tip.npy'], help='Eartip files to test on')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    args = parser.parse_args()

    train_eartips = args.train_eartips
    test_eartips = args.test_eartips

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)

    # Read all eartip files
    eartip_data = {}
    eartip_files = [f for f in os.listdir(args.eartips_folder) if f.endswith('.npy')]
    for eartip_file in eartip_files:
        path = os.path.join(args.eartips_folder, eartip_file)
        eartip_data[eartip_file] = np.load(path)  # shape (num_segments, segment_length)
        print(f"Loaded {eartip_file}: {eartip_data[eartip_file].shape}")

    # Read groundtruth for training (SCG/GCG) - using spk_earphones
    train_gt_dataset = MultiSignalSegmentDataset(
        identifiers=[args.groundtruth_identifier], 
        groups=[args.train_groundtruth_group], 
        signal_type=args.signal_type, 
        data_path='data', 
        config_path='data_label/label_output', 
        label_path='data_label/label_cycle', 
        cycle_num=200
    )
    train_gt_segments = []
    for i in range(len(train_gt_dataset)):
        _, gt, _ = train_gt_dataset[i]
        if torch.is_tensor(gt):
            gt = gt.cpu().numpy()
        else:
            gt = np.array(gt)
        if gt.shape[0] == args.segment_length:
            train_gt_segments.append(gt)
    train_gt_segments = np.stack(train_gt_segments)
    print(f"Training groundtruth shape: {train_gt_segments.shape}")

    # Read groundtruth for evaluation (SCG/GCG) - using spk_bone_conduction
    eval_gt_dataset = MultiSignalSegmentDataset(
        identifiers=[args.groundtruth_identifier], 
        groups=[args.eval_groundtruth_group], 
        signal_type=args.signal_type, 
        data_path='data', 
        config_path='data_label/label_output', 
        label_path='data_label/label_cycle', 
        cycle_num=200
    )
    eval_gt_segments = []
    for i in range(len(eval_gt_dataset)):
        _, gt, _ = eval_gt_dataset[i]
        if torch.is_tensor(gt):
            gt = gt.cpu().numpy()
        else:
            gt = np.array(gt)
        if gt.shape[0] == args.segment_length:
            eval_gt_segments.append(gt)
    eval_gt_segments = np.stack(eval_gt_segments)
    print(f"Evaluation groundtruth shape: {eval_gt_segments.shape}")

    # Prepare train/test sets
    train_in, train_gt = make_pairs(train_eartips, eartip_data, train_gt_segments)
    test_in, test_gt = make_pairs(test_eartips, eartip_data, eval_gt_segments)
    print(f'Train shape: {train_in.shape}, Test shape: {test_in.shape}')

    # Dataloaders
    train_ds = TensorDataset(torch.tensor(train_in, dtype=torch.float32), torch.tensor(train_gt, dtype=torch.float32))
    test_ds = TensorDataset(torch.tensor(test_in, dtype=torch.float32), torch.tensor(test_gt, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Model
    model = PCGtoSCG_Orig()
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # Training
    for epoch in range(args.num_epochs):
        model.train()
        running_loss = 0.0
        for inear, target in tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.num_epochs}'):
            inear, target = inear.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(inear.unsqueeze(1))
            if output.size(2) > target.size(1):
                output = output[:, :, :target.size(1)]
            elif output.size(2) < target.size(1):
                target = target[:, :output.size(2)]
            loss = criterion(output.squeeze(1), target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f'Epoch {epoch+1}, Loss: {running_loss / len(train_loader):.4f}')

    # Evaluation
    model.eval()
    soi_ls, sim_ls, cos_ls = [], [], []
    train_eartips_str = '_'.join([name.replace('.npy', '') for name in train_eartips])
    test_eartips_str = '_'.join([name.replace('.npy', '') for name in test_eartips])
    eval_save_dir = f"eval/eartips/{args.signal_type}_train_{train_eartips_str}_test_{test_eartips_str}"
    os.makedirs(eval_save_dir, exist_ok=True)
    batch_plotted = False

    with torch.no_grad():
        for batch_idx, (inear, target) in enumerate(test_loader):
            inear, target = inear.to(device), target.to(device)
            output = model(inear.unsqueeze(1))
            if output.size(2) > target.size(1):
                output = output[:, :, :target.size(1)]
            elif output.size(2) < target.size(1):
                target = target[:, :output.size(2)]
            pred = output.squeeze(1).cpu().numpy()
            gt = target.cpu().numpy()
            inear_np = inear.cpu().numpy()

            # Plot first batch
            if not batch_plotted:
                batch_size = pred.shape[0]
                fig, axes = plt.subplots(batch_size, 1, figsize=(8, batch_size*2))
                if batch_size == 1:
                    axes = [axes]
                for i in range(batch_size):
                    ax = axes[i]
                    ax.plot(inear_np[i], color='green', label='Input', alpha=0.7)
                    ax.plot(pred[i], color='red', label='Prediction')
                    ax.plot(gt[i], color='blue', label='Ground Truth')
                    ax.legend(loc='upper right', fontsize='small')
                    ax.set_title(f'Segment {i+1}, similarity: {pearsonr(gt[i][20:200], pred[i][20:200])[0]:.4f}')
                plt.tight_layout()
                plot_path = os.path.join(eval_save_dir, 'eval_batch.png')
                plt.savefig(plot_path)
                plt.close(fig)
                print(f"Saved batch plot to {plot_path}")
                batch_plotted = True

            for g, p in zip(gt, pred):
                valuable_gt = g[20:200]
                valuable_pred = p[20:200]
                soi = compute_spectral_overlap_index(valuable_gt.flatten(), valuable_pred.flatten())
                soi_ls.append(soi)
                sim, _ = pearsonr(valuable_gt, valuable_pred)
                sim_ls.append(sim)
                cos = cosine_similarity(valuable_gt.reshape(1, -1), valuable_pred.reshape(1, -1))[0][0]
                cos_ls.append(cos)

    # Print results
    print(f"Test Avg Similarity: {statistics.mean(sim_ls):.4f} ± {statistics.stdev(sim_ls):.4f}")
    print(f"Test Avg SOI: {statistics.mean(soi_ls):.4f} ± {statistics.stdev(soi_ls):.4f}")
    print(f"Test Avg Cosine: {statistics.mean(cos_ls):.4f} ± {statistics.stdev(cos_ls):.4f}")

    # Save metrics to CSV
    metrics_path = os.path.join(eval_save_dir, f"{args.signal_type}_train_{train_eartips_str}_test_{test_eartips_str}_metrics.csv")
    with open(metrics_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Similarity', 'SOI', 'Cosine'])
        for s, soi, c in zip(sim_ls, soi_ls, cos_ls):
            writer.writerow([f"{s:.4f}", f"{soi:.4f}", f"{c:.4f}"])
    print(f"Saved metrics to {metrics_path}")

    # Save summary
    summary_path = os.path.join(eval_save_dir, f"{args.signal_type}_train_{train_eartips_str}_test_{test_eartips_str}_summary.txt")
    with open(summary_path, 'w') as f:
        f.write(
            f"Similarity: {statistics.mean(sim_ls):.4f} ± {statistics.stdev(sim_ls):.4f}, "
            f"SOI: {statistics.mean(soi_ls):.4f} ± {statistics.stdev(soi_ls):.4f}\n"
        )
    print(f"Saved summary to {summary_path}")
