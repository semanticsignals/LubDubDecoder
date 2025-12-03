from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
import argparse
import csv
import os
import statistics
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from scipy.signal import resample
from scipy.io import wavfile
import json
import pandas as pd

from model_orig import PCGtoSCG_Orig
from plot_npy import plot_eval_results
from dataset import MultiSignalSegmentDataset, MultiSignalAugmentDataset, bandpass_filter, normalize
from utils import compute_spectral_overlap_index, collate_fn_processed

import pdb


class LyingDownDataset(Dataset):
    """Dataset for lying down data with different file naming convention."""
    
    def __init__(self, identifiers, signal_type='scg', data_path='data/sqly', 
                 config_path='data_label/label_output/sqly', 
                 label_path='data_label/label_cycle/sqly', cycle_num=200):
        """
        Args:
            identifiers (list): List of 4-digit IDs (e.g., ['1914', '9779', '5391'])
            signal_type (str): 'scg' or 'gcg'
            data_path (str): Path to sqly data folder
            config_path (str): Path to config files
            label_path (str): Path to label files
            cycle_num (int): Number of cycles to process
        """
        self.segments = []
        self.subject_data = {}
        
        for identifier in identifiers:
            print(f"\nProcessing sqly_{identifier} (lying down)...")
            
            # 1. Load config
            config_file = os.path.join(config_path, f"sqly_{identifier}_config.json")
            if not os.path.exists(config_file):
                print(f"Config not found: {config_file}")
                continue
                
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            fs_target = config['target_fs']
            fs_scg = config['scg_fs']
            fs_gcg = config['gcg_fs']
            fs_inearpcg = config['left_inearpcg_fs']
            valid_ranges = config['valid_range_after_first_cutoff']
            cutoff_points = config['cutoff_points']
            inear_channel = config['inear_channel']
            distance_R_S1 = config.get('distance_R_S1', 0)
            distance_R_AO = config.get('distance_R_AO', 0)
            
            # 2. Find the full number prefix for acc/gyro files
            # Look for files matching pattern: *{identifier}-acc.txt
            acc_files = [f for f in os.listdir(data_path) if f.endswith(f'{identifier}-acc.txt')]
            gyro_files = [f for f in os.listdir(data_path) if f.endswith(f'{identifier}-gyro.txt')]
            
            if not acc_files or not gyro_files:
                print(f"Missing acc or gyro files for {identifier}")
                continue
            
            full_prefix = acc_files[0].replace('-acc.txt', '')
            
            # 3. Load signals
            if signal_type == 'scg':
                target_path = os.path.join(data_path, f"{full_prefix}-acc.txt")
            elif signal_type == 'gcg':
                target_path = os.path.join(data_path, f"{full_prefix}-gyro.txt")
            else:
                raise ValueError("signal_type must be 'scg' or 'gcg'")
            
            wav_path = os.path.join(data_path, f"sqly{identifier}.wav")
            
            if not (os.path.exists(target_path) and os.path.exists(wav_path)):
                print(f"Missing data files for {identifier}")
                print(f"  Target path: {target_path} - exists: {os.path.exists(target_path)}")
                print(f"  WAV path: {wav_path} - exists: {os.path.exists(wav_path)}")
                continue
            
            # Load target signal (SCG/GCG)
            if signal_type == 'scg':
                target_signal = np.loadtxt(target_path, delimiter=',')[:, 3]
            elif signal_type == 'gcg':
                target_signal = np.loadtxt(target_path, delimiter=',')[:, 2]
            
            # Load in-ear PCG
            fs, inearpcg = wavfile.read(wav_path)
            if inearpcg.ndim > 1:
                ch = 0 if inear_channel == 'l' else 1
                inearpcg_channels = inearpcg[:, ch]
                print(f"In-ear has {inearpcg.shape[1]} channels, taking {'RIGHT' if inear_channel == 'r' else 'LEFT'} channel.")
            else:
                inearpcg_channels = inearpcg
                print("In-ear has 1 channel")
            
            # 4. Resample
            if signal_type == 'scg':
                target_signal = resample(target_signal, int(len(target_signal) * fs_target / fs_scg))
            elif signal_type == 'gcg':
                target_signal = resample(target_signal, int(len(target_signal) * fs_target / fs_gcg))
            
            inearpcg_channels = resample(inearpcg_channels, int(len(inearpcg_channels) * fs_target / fs_inearpcg))
            
            # 5. Cutoff and align
            min_len = min(len(target_signal), len(inearpcg_channels))
            if signal_type == 'scg':
                target_signal = target_signal[cutoff_points['scg']:min_len]
            elif signal_type == 'gcg':
                target_signal = target_signal[cutoff_points['gcg']:min_len]
            inearpcg_channels = inearpcg_channels[cutoff_points['left']:min_len]
            
            min_len = min(len(target_signal), len(inearpcg_channels))
            target_signal = target_signal[:min_len]
            inearpcg_channels = inearpcg_channels[:min_len]
            
            # 6. Apply valid mask
            valid_mask = np.zeros(min_len, dtype=bool)
            for start, end in valid_ranges:
                valid_mask[start:end + 1] = True
            
            # 7. Filter and normalize
            target_signal = bandpass_filter(target_signal, 5, 45, fs_target)
            inearpcg_channels = bandpass_filter(inearpcg_channels, 5, 45, fs_target)
            target_signal = target_signal[valid_mask]
            inearpcg_channels = inearpcg_channels[valid_mask]
            target_signal = normalize(target_signal)
            inearpcg_channels = normalize(inearpcg_channels)
            
            # 8. Load labels
            label_file = os.path.join(label_path, f"sqly_{identifier}_cycle_segments.csv")
            if not os.path.exists(label_file):
                print(f"Label file not found: {label_file}")
                continue
            
            label_df = pd.read_csv(label_file)
            
            subject_segments = []
            for i, row in label_df.iterrows():
                if i >= cycle_num:
                    break
                
                # Get signal segment
                if signal_type == 'scg':
                    start = int(row['scg_start']) + distance_R_AO
                    end = int(row['scg_end']) + distance_R_AO
                    signal_seg = target_signal[start:end]
                elif signal_type == 'gcg':
                    start = int(row['gcg_start']) + distance_R_AO
                    end = int(row['gcg_end']) + distance_R_AO
                    signal_seg = target_signal[start:end]
                
                # Get in-ear PCG segment
                if 'left_inearpcg_start' in row:
                    left_start = int(row['left_inearpcg_start']) + distance_R_S1
                    left_end = int(row['left_inearpcg_end']) + distance_R_S1
                    right_start = int(row['right_inearpcg_start']) + distance_R_S1
                    right_end = int(row['right_inearpcg_end']) + distance_R_S1
                else:
                    left_start = int(row['left_start']) + distance_R_S1
                    left_end = int(row['left_end']) + distance_R_S1
                    right_start = int(row['right_start']) + distance_R_S1
                    right_end = int(row['right_end']) + distance_R_S1
                
                if inear_channel == 'r':
                    inearpcg_seg = inearpcg_channels[right_start:right_end]
                else:
                    inearpcg_seg = inearpcg_channels[left_start:left_end]
                
                if len(inearpcg_seg) != len(signal_seg):
                    continue
                
                subject_segments.append((
                    torch.tensor(inearpcg_seg, dtype=torch.float32),
                    torch.tensor(signal_seg, dtype=torch.float32),
                    [left_start, left_end, start, end]
                ))
            
            print(f"Processed sqly_{identifier}: {len(subject_segments)} samples")
            self.subject_data[f"sqly_{identifier}"] = subject_segments
            self.segments.extend(subject_segments)
    
    def __len__(self):
        return len(self.segments)
    
    def __getitem__(self, idx):
        return self.segments[idx]
    
    def get_subjects(self):
        return list(self.subject_data.keys())
    
    def get_data_for_subject(self, subject):
        return self.subject_data.get(subject, [])


def evaluate_model(model, dataloader, criterion, device, save_folder, epoch, subject, fold):
    model.eval()
    total_loss = 0.0
    groundtruths = []
    predictions = []

    os.makedirs(save_folder, exist_ok=True)
    
    with torch.no_grad():
        info_ls = []
        soi_ls = []
        sim_ls = []
        cos_ls = []
        for idx, (inearpcg_signal, target_signal, info) in enumerate(tqdm(dataloader, desc=f"Evaluating Lying down")):
            groundtruths = []
            predictions = []

            inearpcg_signal, target_signal = inearpcg_signal.to(device), target_signal.to(device)
            
            outputs = model(inearpcg_signal.unsqueeze(1))  
            
            if outputs.size(2) > target_signal.size(1):
                outputs = outputs[:, :, :target_signal.size(1)]
            elif outputs.size(2) < target_signal.size(1):
                target_signal = target_signal[:, :outputs.size(2)]

            loss = criterion(outputs.squeeze(1), target_signal)
            total_loss += loss.item()

            # Save ground truth and predictions
            groundtruths = target_signal.cpu().numpy()
            predictions = outputs.squeeze(1).cpu().numpy()

            if idx >= 0:
                # Save to files
                input_file = os.path.join(save_folder, f"input_{subject}_fold{fold}_{epoch}_{idx}.npy")
                groundtruth_file = os.path.join(save_folder, f"groundtruth_{subject}_fold{fold}_{epoch}_{idx}.npy")
                prediction_file = os.path.join(save_folder, f"prediction_{subject}_fold{fold}_{epoch}_{idx}.npy")
                
                np.save(input_file, inearpcg_signal.cpu().numpy())
                np.save(groundtruth_file, target_signal.cpu().numpy())
                np.save(prediction_file, outputs.squeeze(1).cpu().numpy())
                info_ls.append(info)

            # Compute metrics on valuable portion
            st_value = 20
            ed_value = 200
            for gt, pred in zip(groundtruths, predictions):
                valuable_gt = gt[st_value:ed_value]
                valuable_pred = pred[st_value:ed_value]
                
                # Check for constant arrays before computing correlation
                if len(np.unique(valuable_gt)) == 1 or len(np.unique(valuable_pred)) == 1:
                    sim = 0.0
                else:
                    sim, _ = pearsonr(valuable_gt, valuable_pred)
                    sim = float(sim)
                    if not np.isfinite(sim):
                        sim = 0.0
                
                soi = compute_spectral_overlap_index(valuable_gt.flatten(), valuable_pred.flatten())
                soi = float(soi) if np.isfinite(soi) else 0.0
                
                # Compute cosine similarity
                valuable_gt_reshaped = valuable_gt.reshape(1, -1)
                valuable_pred_reshaped = valuable_pred.reshape(1, -1)
                cosine_sim = cosine_similarity(valuable_gt_reshaped, valuable_pred_reshaped)[0][0]
                cosine_sim = float(cosine_sim) if np.isfinite(cosine_sim) else 0.0
                
                sim_ls.append(sim)
                soi_ls.append(soi)
                cos_ls.append(cosine_sim)
        
    avg_sim = statistics.mean(sim_ls) if sim_ls else 0.0
    med_sim = statistics.median(sim_ls) if sim_ls else 0.0
    print(f"Average Similarity Score: {avg_sim:.4f}, Median Similarity Score: {med_sim:.4f}")

    avg_soi = statistics.mean(soi_ls) if soi_ls else 0.0
    med_soi = statistics.median(soi_ls) if soi_ls else 0.0
    print(f"Average Spectral Overlap Index (SOI): {avg_soi:.4f}, Median SOI: {med_soi:.4f}")
    
    avg_cos = statistics.mean(cos_ls) if cos_ls else 0.0
    med_cos = statistics.median(cos_ls) if cos_ls else 0.0
    print(f"Average Cosine Similarity: {avg_cos:.4f}, Median Cosine Similarity: {med_cos:.4f}")
    
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    print(f"Evaluation Loss: {avg_loss:.4f}")

    # Plot evaluation results
    if info_ls:
        for idx in range(min(1, len(info_ls))):
            plot_eval_results(save_folder, f"{subject}_fold{fold}", epoch, idx, avg_sim, avg_soi, avg_loss, save_plot=True, info=info_ls[idx])
            input_file = os.path.join(save_folder, f"input_{subject}_fold{fold}_{epoch}_{idx}.npy")
            if os.path.exists(input_file):
                os.remove(input_file)

    return avg_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos


# Main function
if __name__ == "__main__":
    time_start = time.time()
    
    # Paths and parameters
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data", help='Path to the data folder')
    parser.add_argument('--lying_data_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data/sqly", help='Path to the lying down data folder')
    parser.add_argument('--config_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output", help='Path to the config folder')
    parser.add_argument('--lying_config_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output/sqly", help='Path to the lying down config folder')
    parser.add_argument('--label_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_cycle", help='Path to the label folder')
    parser.add_argument('--lying_label_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_cycle/sqly", help='Path to the lying down label folder')
    parser.add_argument('--target_fs', type=int, default=500, help='Target sampling frequency')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate for the optimizer')
    parser.add_argument('--num_epochs', type=int, default=40, help='Number of epochs for training')
    parser.add_argument('--cycle_num', type=int, default=60, help='Number of cycles for segmentation')
    parser.add_argument('--k_folds', type=int, default=5, help='Number of folds for cross-validation')
    parser.add_argument('--signal_type', type=str, default='scg', help='Type of signal to process (e.g., scg, gcg)')
    parser.add_argument('--groups', nargs='+', default=['spk_earphones'], help='List of groups to process')
    parser.add_argument('--lying_ids', nargs='+', default=['1914'], help='List of 4-digit IDs for lying down data (e.g., 1914, 9779, 5391)')
    parser.add_argument('--mode', type=str, default='ly', help='Mode of operation')
    args = parser.parse_args()

    data_folder = args.data_folder
    lying_data_folder = args.lying_data_folder
    config_folder = args.config_folder
    lying_config_folder = args.lying_config_folder
    label_folder = args.label_folder
    lying_label_folder = args.lying_label_folder
    target_fs = args.target_fs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    num_epochs = args.num_epochs
    cycle_num = args.cycle_num
    k_folds = args.k_folds
    
    signal_type = args.signal_type
    groups = args.groups
    lying_ids = args.lying_ids
    mode = args.mode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)
    
    # Set random seed for reproducibility
    random_seed = 42
    generator = torch.Generator().manual_seed(random_seed)

    # Process siqi's data
    identifier = 'siqi'
    print(f"\n{'='*80}")
    print(f"Longitudinal Study: Training on {identifier} normal data")
    print(f"Evaluating on lying down data: {', '.join(lying_ids)}")
    print(f"{'='*80}\n")
    
    identifier_list = [identifier]
    
    # Create save folders for each lying down ID
    for lying_id in lying_ids:
        eval_save_folder = f"/ocean/projects/cis250008p/szhang22/lubdub/eval/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_sqly{lying_id}"
        save_path = f"/ocean/projects/cis250008p/szhang22/lubdub/pth/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_sqly{lying_id}"
        
        os.makedirs(eval_save_folder, exist_ok=True)
        os.makedirs(save_path, exist_ok=True)
        print(f"Save path for sqly{lying_id}: {eval_save_folder}")
        
        # Load normal (training) dataset
        print("\nLoading normal (training) dataset...")
        train_dataset = MultiSignalSegmentDataset(
            identifiers=identifier_list, 
            groups=groups, 
            signal_type=signal_type, 
            data_path=data_folder, 
            config_path=config_folder, 
            label_path=label_folder,
            cycle_num=cycle_num
        )
        
        if len(train_dataset) == 0:
            print(f"No training data found for {identifier}. Skipping {lying_id}...")
            continue
        
        # Load lying down dataset for evaluation
        print(f"Loading lying down (evaluation) dataset for {lying_id}...")
        eval_dataset = LyingDownDataset(
            identifiers=[lying_id],
            signal_type=signal_type,
            data_path=lying_data_folder,
            config_path=lying_config_folder,
            label_path=lying_label_folder,
            cycle_num=cycle_num
        )
        
        if len(eval_dataset) == 0:
            print(f"No lying down data found for {lying_id}. Skipping...")
            continue
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Lying down samples (sqly{lying_id}): {len(eval_dataset)}")
        
        # Setup K-Fold cross-validation
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_seed)
        dataset_indices = list(range(len(train_dataset)))
        
        # Track results across folds
        crossfold_sim = {}
        crossfold_soi = {}
        crossfold_cos = {}
        best_sum_global = float('-inf')
        best_fold_global = -1
        best_epoch_global = -1
        
        # Cross-validation loop
        for fold, (train_indices, val_indices) in enumerate(kf.split(dataset_indices)):
            print(f"\n{'='*60}")
            print(f"Starting Fold {fold + 1}/{k_folds} for sqly{lying_id}")
            print(f"{'='*60}\n")
            
            # Initialize model for this fold
            model = PCGtoSCG_Orig()
            model.to(device)
            
            # Loss and optimizer
            criterion = nn.MSELoss()
            model_optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
            
            # Initialize the learning rate scheduler
            model_scheduler = ReduceLROnPlateau(model_optimizer, mode='min', factor=0.5, patience=5, verbose=True)

            # Create train and validation subsets for this fold
            train_subset = torch.utils.data.Subset(train_dataset, train_indices)
            val_subset = torch.utils.data.Subset(train_dataset, val_indices)
            
            train_dataloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_processed)
            val_dataloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_processed)
            eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_processed)
            
            # Track results for this fold
            crossfold_sim[fold] = {}
            crossfold_soi[fold] = {}
            crossfold_cos[fold] = {}
            best_sum_fold = float('-inf')
            best_epoch_fold = -1
            
            # Training loop for this fold
            for epoch in range(num_epochs):
                model.train()
                running_loss = 0.0
                
                for inearpcg_signal, target_signal, info in tqdm(train_dataloader, desc=f"Fold {fold+1}/{k_folds}, Epoch {epoch + 1}/{num_epochs}"):
                    inearpcg_signal, target_signal = inearpcg_signal.to(device), target_signal.to(device)
                    
                    model_optimizer.zero_grad()
                    outputs = model(inearpcg_signal.unsqueeze(1))
                    
                    if outputs.size(2) > target_signal.size(1):
                        outputs = outputs[:, :, :target_signal.size(1)]
                    elif outputs.size(2) < target_signal.size(1):
                        target_signal = target_signal[:, :outputs.size(2)]

                    loss = criterion(outputs.squeeze(1), target_signal)
                    loss.backward()
                    model_optimizer.step()

                    running_loss += loss.item()

                avg_train_loss = running_loss / len(train_dataloader)
                print(f"Fold {fold+1}/{k_folds}, Epoch [{epoch + 1}/{num_epochs}], Training Loss: {avg_train_loss:.4f}")

                # Evaluate on lying down data periodically
                if (epoch + 1) % 5 == 0 and epoch > 10:
                    print(f"\nEvaluating on lying down data (sqly{lying_id})...")
                    eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(
                        model, eval_dataloader, criterion, device, eval_save_folder, 
                        epoch=epoch + 1, subject=f"sqly{lying_id}", fold=fold+1
                    )
                    
                    # Step the scheduler based on eval loss
                    model_scheduler.step(eval_loss)
                    
                    # Store results for this fold and epoch
                    crossfold_sim[fold][epoch + 1] = {'avg': avg_sim, 'med': med_sim}
                    crossfold_soi[fold][epoch + 1] = {'avg': avg_soi, 'med': med_soi}
                    crossfold_cos[fold][epoch + 1] = {'avg': avg_cos, 'med': med_cos}
                    
                    # Check if this is the best epoch
                    current_sum = float(avg_sim) + float(avg_soi)
                    epoch_eval = epoch + 1
                    prefixes_current = [f"input_sqly{lying_id}_fold{fold+1}_{epoch_eval}_", 
                                      f"groundtruth_sqly{lying_id}_fold{fold+1}_{epoch_eval}_", 
                                      f"prediction_sqly{lying_id}_fold{fold+1}_{epoch_eval}_"]
                    graph_prefix_current = f"comparison_sqly{lying_id}_fold{fold+1}_epoch_{epoch_eval}_"
                    
                    if current_sum > best_sum_fold:
                        best_sum_fold = current_sum
                        best_epoch_fold = epoch + 1
                        
                        # Check if this is the best overall
                        if current_sum > best_sum_global:
                            # New global best: remove all previously saved files except current ones
                            best_sum_global = current_sum
                            best_fold_global = fold + 1
                            best_epoch_global = epoch + 1
                            print(f'New best (fold {fold+1}, epoch {epoch_eval}) with sim+soi = {current_sum:.4f} -> keeping files and removing previous ones')
                            
                            for root, dirs, files in os.walk(eval_save_folder):
                                for fname in files:
                                    if fname.startswith(('input_', 'groundtruth_', 'prediction_')):
                                        # Check if it's from current fold and epoch
                                        is_current = any(fname.startswith(p) for p in prefixes_current)
                                        if not is_current:
                                            file_path = os.path.join(root, fname)
                                            try:
                                                os.remove(file_path)
                                            except Exception as e:
                                                pass
                                    elif fname.startswith('comparison_'):
                                        # Keep only comparison graphs for the current best epoch
                                        if not fname.startswith(graph_prefix_current):
                                            file_path = os.path.join(root, fname)
                                            try:
                                                os.remove(file_path)
                                            except Exception as e:
                                                pass
                            
                            # Remove empty directories if any (except top folder)
                            for root, dirs, files in os.walk(eval_save_folder, topdown=False):
                                for d in dirs:
                                    dir_path = os.path.join(root, d)
                                    try:
                                        if not os.listdir(dir_path):
                                            os.rmdir(dir_path)
                                    except:
                                        pass
                            
                            # Save the best model
                            model_save_path = os.path.join(save_path, f"best_model_sqly{lying_id}.pth")
                            torch.save(model.state_dict(), model_save_path)
                            print(f"Best model saved at Fold {fold+1}, Epoch {epoch_eval}")
                        else:
                            # Better than previous best in this fold but not globally: keep files for now
                            print(f'Better in fold {fold+1} (sim+soi = {current_sum:.4f}) but not better than global best {best_sum_global:.4f}')
                    else:
                        # Not the best in this fold: remove files for this (fold, epoch)
                        print(f'Not better than fold best {best_sum_fold:.4f}, removing files for fold {fold+1} epoch {epoch_eval}')
                        for root, dirs, files in os.walk(eval_save_folder):
                            for fname in files:
                                if fname.startswith(('input_', 'groundtruth_', 'prediction_')):
                                    is_current = any(fname.startswith(p) for p in prefixes_current)
                                    if is_current:
                                        file_path = os.path.join(root, fname)
                                        try:
                                            os.remove(file_path)
                                        except Exception as e:
                                            pass
                                elif fname.startswith('comparison_'):
                                    if fname.startswith(graph_prefix_current):
                                        file_path = os.path.join(root, fname)
                                        try:
                                            os.remove(file_path)
                                        except Exception as e:
                                            pass
                    
                    print()
            
            print(f"\nFold {fold+1} completed. Best epoch: {best_epoch_fold} with sim+soi = {best_sum_fold:.4f}\n")
        
        # Write detailed CSV with all folds and epochs
        summary_file = os.path.join(eval_save_folder, f"sqly{lying_id}_kfold_detailed.csv")
        with open(summary_file, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Fold", "Epoch", "Metric", "Average", "Median"])
            
            for fold in crossfold_sim:
                for epoch in crossfold_sim[fold]:
                    writer.writerow([fold+1, epoch, "Similarity", 
                                   f"{crossfold_sim[fold][epoch]['avg']:.4f}",
                                   f"{crossfold_sim[fold][epoch]['med']:.4f}"])
                    writer.writerow([fold+1, epoch, "SOI", 
                                   f"{crossfold_soi[fold][epoch]['avg']:.4f}",
                                   f"{crossfold_soi[fold][epoch]['med']:.4f}"])
                    writer.writerow([fold+1, epoch, "Cosine", 
                                   f"{crossfold_cos[fold][epoch]['avg']:.4f}",
                                   f"{crossfold_cos[fold][epoch]['med']:.4f}"])
        
        print(f"\nDetailed results saved to {summary_file}")
        
        # Calculate cross-fold statistics
        avg_sim_list = []
        med_sim_list = []
        avg_soi_list = []
        med_soi_list = []
        avg_cos_list = []
        med_cos_list = []

        for fold in crossfold_sim:
            # Find the best epoch for each fold based on median SOI
            best_epoch = max(crossfold_soi[fold], key=lambda e: crossfold_soi[fold][e]['med'])
            
            avg_sim_list.append(crossfold_sim[fold][best_epoch]['avg'])
            med_sim_list.append(crossfold_sim[fold][best_epoch]['med'])
            avg_soi_list.append(crossfold_soi[fold][best_epoch]['avg'])
            med_soi_list.append(crossfold_soi[fold][best_epoch]['med'])
            avg_cos_list.append(crossfold_cos[fold][best_epoch]['avg'])
            med_cos_list.append(crossfold_cos[fold][best_epoch]['med'])

        # Calculate the averages and std devs across all folds
        average_avg_sim = sum(avg_sim_list) / k_folds
        average_med_sim = sum(med_sim_list) / k_folds
        average_avg_soi = sum(avg_soi_list) / k_folds
        average_med_soi = sum(med_soi_list) / k_folds
        average_avg_cos = sum(avg_cos_list) / k_folds
        average_med_cos = sum(med_cos_list) / k_folds

        std_avg_sim = statistics.stdev(avg_sim_list) if k_folds > 1 else 0.0
        std_med_sim = statistics.stdev(med_sim_list) if k_folds > 1 else 0.0
        std_avg_soi = statistics.stdev(avg_soi_list) if k_folds > 1 else 0.0
        std_med_soi = statistics.stdev(med_soi_list) if k_folds > 1 else 0.0
        std_avg_cos = statistics.stdev(avg_cos_list) if k_folds > 1 else 0.0
        std_med_cos = statistics.stdev(med_cos_list) if k_folds > 1 else 0.0

        # Print cross-fold statistics
        print(f"\n{'='*80}")
        print(f"Cross-Validation Results for sqly{lying_id}")
        print(f"{'='*80}")
        print(f"{signal_type} {groups[0]} {identifier}")
        print(f"Average of Avg Similarity Score across all folds: {average_avg_sim:.4f} ± {std_avg_sim:.4f}")
        print(f"Average of Med Similarity Score across all folds: {average_med_sim:.4f} ± {std_med_sim:.4f}")
        print(f"Average of Avg SOI across all folds: {average_avg_soi:.4f} ± {std_avg_soi:.4f}")
        print(f"Average of Med SOI across all folds: {average_med_soi:.4f} ± {std_med_soi:.4f}")
        print(f"Average of Avg COS across all folds: {average_avg_cos:.4f} ± {std_avg_cos:.4f}")
        print(f"Average of Med COS across all folds: {average_med_cos:.4f} ± {std_med_cos:.4f}")
        print(f"\nBest overall: Fold {best_fold_global}, Epoch {best_epoch_global} with sim+soi = {best_sum_global:.4f}")
        print(f"{'='*80}\n")
        
        # Write detailed summary to text file
        summary_txt_file = os.path.join(eval_save_folder, f"sqly{lying_id}_summary.txt")
        with open(summary_txt_file, 'w') as f:
            f.write(f"Longitudinal Study Results - Lying Down Evaluation\n")
            f.write(f"{'='*80}\n")
            f.write(f"Training Subject: {identifier}\n")
            f.write(f"Evaluation Subject: sqly{lying_id} (lying down)\n")
            f.write(f"Signal Type: {signal_type}\n")
            f.write(f"Device: {groups[0]}\n")
            f.write(f"Training Samples: {len(train_dataset)}\n")
            f.write(f"Lying Down Samples: {len(eval_dataset)}\n")
            f.write(f"K-Folds: {k_folds}\n\n")
            f.write(f"Cross-Validation Results:\n")
            f.write(f"Average of Avg Similarity Score: {average_avg_sim:.4f} ± {std_avg_sim:.4f}\n")
            f.write(f"Average of Med Similarity Score: {average_med_sim:.4f} ± {std_med_sim:.4f}\n")
            f.write(f"Average of Avg SOI: {average_avg_soi:.4f} ± {std_avg_soi:.4f}\n")
            f.write(f"Average of Med SOI: {average_med_soi:.4f} ± {std_med_soi:.4f}\n")
            f.write(f"Average of Avg COS: {average_avg_cos:.4f} ± {std_avg_cos:.4f}\n")
            f.write(f"Average of Med COS: {average_med_cos:.4f} ± {std_med_cos:.4f}\n\n")
            f.write(f"Best Overall Model: Fold {best_fold_global}, Epoch {best_epoch_global}\n")
            f.write(f"Best sim+soi: {best_sum_global:.4f}\n")
        
        print(f"Detailed summary saved to {summary_txt_file}")
        print(f"\nCompleted processing for sqly{lying_id}\n")
    
    time_end = time.time()
    total_time = round((time_end - time_start) / 60, 2)
    print(f"\n{'='*80}")
    print(f"Total time used: {total_time} minutes")
    print(f"{'='*80}\n")
