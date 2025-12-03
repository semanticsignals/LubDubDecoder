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

from model_orig import PCGtoSCG_Orig
from plot_npy import plot_eval_results
from dataset import MultiSignalSegmentDataset, MultiSignalAugmentDataset, MultiSignalChunkDataset
from utils import compute_spectral_overlap_index, collate_fn_processed, compute_all_offset_robust_metrics

import pdb

def evaluate_model(model, dataloader, criterion, device, save_folder, epoch, subject, fold, phase='longitudinal'):
    """
    Evaluate the model on the given dataloader.
    
    Args:
        model: The model to evaluate
        dataloader: DataLoader for evaluation data
        criterion: Loss function
        device: Device to run on
        save_folder: Folder to save evaluation results
        epoch: Current epoch number
        subject: Subject identifier
        fold: Current fold number
        phase: Phase name ('longitudinal', 'exercise', etc.)
    """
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
        for idx, (inearpcg_signal, target_signal, info) in enumerate(tqdm(dataloader, desc=f"Evaluating {phase}")):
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
                input_file = os.path.join(save_folder, f"input_{fold+1}_{epoch}_{idx}.npy")
                groundtruth_file = os.path.join(save_folder, f"groundtruth_{fold+1}_{epoch}_{idx}.npy")
                prediction_file = os.path.join(save_folder, f"prediction_{fold+1}_{epoch}_{idx}.npy")
                
                np.save(input_file, inearpcg_signal.cpu().numpy())
                np.save(groundtruth_file, target_signal.cpu().numpy())
                np.save(prediction_file, outputs.squeeze(1).cpu().numpy())
                info_ls.append(info)

            # Compute metrics on valuable portion
            st_value = 0
            ed_value = len(groundtruths[0])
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
            plot_eval_results(save_folder, fold+1, epoch, idx, avg_sim, avg_soi, avg_loss, save_plot=True, info=info_ls[idx])
            input_file = os.path.join(save_folder, f"input_{fold+1}_{epoch}_{idx}.npy")
            if os.path.exists(input_file):
                os.remove(input_file)

    return avg_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos


def evaluate_model_with_offset_robust_metrics(model, dataloader, criterion, device, save_folder, epoch, subject, fold, phase='longitudinal', fs=500):
    """
    NEW: Evaluate the model using offset-robust metrics.
    Handles time and amplitude offsets between prediction and ground truth.
    
    Args:
        model: The model to evaluate
        dataloader: DataLoader for evaluation data
        criterion: Loss function
        device: Device to run on
        save_folder: Folder to save evaluation results
        epoch: Current epoch number
        subject: Subject identifier
        fold: Current fold number
        phase: Phase name ('longitudinal', 'exercise', etc.)
        fs: Sampling frequency (default: 500 Hz)
    
    Returns:
        Tuple of (avg_loss, avg_cross_corr, avg_envelope_corr, avg_ssim, 
                  med_cross_corr, med_envelope_corr, med_ssim, all_metrics_dict)
    """
    model.eval()
    total_loss = 0.0
    
    os.makedirs(save_folder, exist_ok=True)
    
    # Initialize metric accumulators
    all_metrics = {
        'cross_corr': [], 'time_lag_ms': [], 'aligned_mse': [], 'best_shift': [],
        'envelope_corr': [], 'ssim': [], 'freq_corr': [], 'spectral_distance': [],
        'dtw_distance': [], 'normalized_dtw': [],
        'pearson_corr': [], 'raw_mse': []
    }
    
    info_ls = []
    
    with torch.no_grad():
        for idx, (inearpcg_signal, target_signal, info) in enumerate(tqdm(dataloader, desc=f"Evaluating {phase} (Offset-Robust)")):
            inearpcg_signal = inearpcg_signal.to(device)
            target_signal = target_signal.to(device)
            
            # Model prediction
            outputs = model(inearpcg_signal.unsqueeze(1))
            
            # Align tensor sizes
            if outputs.size(2) > target_signal.size(1):
                outputs = outputs[:, :, :target_signal.size(1)]
            elif outputs.size(2) < target_signal.size(1):
                target_signal = target_signal[:, :outputs.size(2)]
            
            # Compute loss
            loss = criterion(outputs.squeeze(1), target_signal)
            total_loss += loss.item()
            
            # Convert to numpy
            pred_np = outputs.squeeze(1).cpu().numpy()
            target_np = target_signal.cpu().numpy()
            
            # Save first batch for plotting
            if idx == 0:
                input_file = os.path.join(save_folder, f"input_{fold+1}_{epoch}_{idx}.npy")
                groundtruth_file = os.path.join(save_folder, f"groundtruth_{fold+1}_{epoch}_{idx}.npy")
                prediction_file = os.path.join(save_folder, f"prediction_{fold+1}_{epoch}_{idx}.npy")
                
                np.save(input_file, inearpcg_signal.cpu().numpy())
                np.save(groundtruth_file, target_np)
                np.save(prediction_file, pred_np)
                info_ls.append(info)
            
            # Compute offset-robust metrics for each sample in batch
            for i in range(pred_np.shape[0]):
                pred_sample = pred_np[i]
                target_sample = target_np[i]
                
                # Compute all offset-robust metrics
                sample_metrics = compute_all_offset_robust_metrics(pred_sample, target_sample, fs=fs)
                
                # Accumulate metrics
                for key in all_metrics.keys():
                    if key in sample_metrics and sample_metrics[key] is not None:
                        all_metrics[key].append(sample_metrics[key])
    
    # Compute average and median metrics
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    
    print(f"\n{'='*80}")
    print(f"Offset-Robust Evaluation Metrics (Epoch {epoch}, Fold {fold+1})")
    print(f"{'='*80}")
    
    # Primary metrics (most important)
    print("\n[PRIMARY METRICS - Offset Robust]")
    if all_metrics['cross_corr']:
        avg_cross_corr = np.mean(all_metrics['cross_corr'])
        med_cross_corr = np.median(all_metrics['cross_corr'])
        std_cross_corr = np.std(all_metrics['cross_corr'])
        print(f"  Cross-Correlation:     {avg_cross_corr:.4f} (±{std_cross_corr:.4f}) | Median: {med_cross_corr:.4f}")
        
        avg_time_lag = np.mean(all_metrics['time_lag_ms'])
        print(f"  Avg Time Offset:       {avg_time_lag:.2f} ms")
    else:
        avg_cross_corr = med_cross_corr = 0.0
    
    if all_metrics['envelope_corr']:
        avg_envelope_corr = np.mean(all_metrics['envelope_corr'])
        med_envelope_corr = np.median(all_metrics['envelope_corr'])
        std_envelope_corr = np.std(all_metrics['envelope_corr'])
        print(f"  Envelope Correlation:  {avg_envelope_corr:.4f} (±{std_envelope_corr:.4f}) | Median: {med_envelope_corr:.4f}")
    else:
        avg_envelope_corr = med_envelope_corr = 0.0
    
    if all_metrics['ssim']:
        avg_ssim = np.mean(all_metrics['ssim'])
        med_ssim = np.median(all_metrics['ssim'])
        std_ssim = np.std(all_metrics['ssim'])
        print(f"  SSIM:                  {avg_ssim:.4f} (±{std_ssim:.4f}) | Median: {med_ssim:.4f}")
    else:
        avg_ssim = med_ssim = 0.0
    
    # Secondary metrics
    print("\n[SECONDARY METRICS]")
    if all_metrics['freq_corr']:
        avg_freq_corr = np.mean(all_metrics['freq_corr'])
        med_freq_corr = np.median(all_metrics['freq_corr'])
        print(f"  Frequency Correlation: {avg_freq_corr:.4f} | Median: {med_freq_corr:.4f}")
    
    if all_metrics['aligned_mse']:
        avg_aligned_mse = np.mean(all_metrics['aligned_mse'])
        print(f"  Aligned MSE:           {avg_aligned_mse:.4f}")
    
    if all_metrics['normalized_dtw']:
        avg_norm_dtw = np.mean(all_metrics['normalized_dtw'])
        med_norm_dtw = np.median(all_metrics['normalized_dtw'])
        print(f"  Normalized DTW:        {avg_norm_dtw:.4f} | Median: {med_norm_dtw:.4f}")
    
    # Original metrics (for comparison)
    print("\n[ORIGINAL METRICS - For Comparison]")
    if all_metrics['pearson_corr']:
        avg_pearson = np.mean(all_metrics['pearson_corr'])
        print(f"  Pearson Correlation:   {avg_pearson:.4f}")
    if all_metrics['raw_mse']:
        avg_raw_mse = np.mean(all_metrics['raw_mse'])
        print(f"  Raw MSE:               {avg_raw_mse:.4f}")
    
    print(f"\n  Evaluation Loss:       {avg_loss:.4f}")
    print(f"{'='*80}\n")
    
    # Plot evaluation results
    if info_ls:
        for idx in range(min(1, len(info_ls))):
            # Use cross-correlation as primary metric for plotting
            plot_eval_results(save_folder, fold+1, epoch, idx, 
                            avg_cross_corr, avg_envelope_corr, avg_loss, 
                            save_plot=True, info=info_ls[idx])
            input_file = os.path.join(save_folder, f"input_{fold+1}_{epoch}_{idx}.npy")
            if os.path.exists(input_file):
                os.remove(input_file)
    
    # Return primary metrics + full metrics dict for detailed logging
    return avg_loss, avg_cross_corr, avg_envelope_corr, avg_ssim, med_cross_corr, med_envelope_corr, med_ssim, all_metrics



# Main function
if __name__ == "__main__":
    time_start = time.time()
    
    # Paths and parameters
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data", help='Path to the data folder')
    parser.add_argument('--config_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output", help='Path to the config folder')
    parser.add_argument('--label_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_cycle", help='Path to the label folder')
    parser.add_argument('--target_fs', type=int, default=500, help='Target sampling frequency')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate for the optimizer')
    parser.add_argument('--num_epochs', type=int, default=40, help='Number of epochs for training')
    parser.add_argument('--cycle_num', type=int, default=60, help='Number of cycles for segmentation')
    parser.add_argument('--k_folds', type=int, default=5, help='Number of folds for cross-validation')
    parser.add_argument('--signal_type', type=str, default='gcg', help='Type of signal to process (e.g., scg, gcg)')
    parser.add_argument('--groups', nargs='+', default=['spk_earphones'], help='List of groups to process')
    parser.add_argument('--identifiers', nargs='+', default=['siqi'], help='List of identifiers with longitudinal data')
    parser.add_argument('--mode', type=str, default='longitudinal_1202', help='Mode of operation: "longitudinal" or "exercise"')
    args = parser.parse_args()

    data_folder = args.data_folder
    config_folder = args.config_folder
    label_folder = args.label_folder
    target_fs = args.target_fs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    num_epochs = args.num_epochs
    cycle_num = args.cycle_num
    k_folds = args.k_folds
    
    signal_type = args.signal_type
    groups = args.groups
    identifiers = args.identifiers
    mode = args.mode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)
    
    # Set random seed for reproducibility
    random_seed = 42
    generator = torch.Generator().manual_seed(random_seed)

    # Process each subject with longitudinal data
    for identifier in identifiers:
        print(f"\n{'='*80}")
        print(f"Processing subject: {identifier}")
        print(f"Mode: {mode}")
        print(f"{'='*80}\n")
        
        identifier_list = [identifier]
        
        # Set up folder paths based on mode
        eval_save_folder = f"/ocean/projects/cis250008p/szhang22/lubdub/eval/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_{groups[0]}"
        save_path = f"/ocean/projects/cis250008p/szhang22/lubdub/pth/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_{groups[0]}"
        
        os.makedirs(eval_save_folder, exist_ok=True)
        os.makedirs(save_path, exist_ok=True)
        print(f"Save path: {eval_save_folder}")
        
        # Load baseline dataset for training (normal or exercise, depending on mode)
        print(f"\nLoading baseline (training) dataset...")
        if mode == 'exercise':
            train_dataset = MultiSignalAugmentDataset(
                identifiers=identifier_list, 
                groups=groups, 
                signal_type=signal_type, 
                data_path=data_folder, 
                config_path=config_folder, 
                label_path=label_folder,
                cycle_num=cycle_num,
                exercise=True
            )
        else:
            # Train on normal data
            # train_dataset = MultiSignalAugmentDataset(
            #     identifiers=identifier_list, 
            #     groups=groups, 
            #     signal_type=signal_type, 
            #     data_path=data_folder, 
            #     config_path=config_folder, 
            #     label_path=label_folder,
            #     cycle_num=cycle_num
            # )
            train_dataset = MultiSignalChunkDataset(
                identifiers=identifier_list,
                groups=groups,
                signal_type=signal_type,
                chunk_duration=3.0,      # 3 or 5 seconds for inter-beat learning
                window_stride=1.5,       # 1.5s stride for 50% overlap
                data_path=data_folder,
                config_path=config_folder,
                bpm_range=(60, 100),     # Time-stretching augmentation
                bpm_step=10,
                exercise=False           # or True for exercise data
            )
        
        if len(train_dataset) == 0:
            print(f"No training data found for {identifier}. Skipping...")
            continue
        
        # Load 1-week dataset for evaluation
        print(f"Loading 1-week (evaluation) dataset...")
        
        # Create a custom dataset class or modify groups to load 1-week data
        # We'll create the groups with '1week' suffix
        eval_groups = [g + '_1202' for g in groups]

        if mode == 'exercise':  # exercise mode
            # Evaluate on exercise data after 1 week
            # Need to use 'exercise_1week' files
            # The dataset class with exercise=True will add '_exercise' suffix
            # So we need to handle this specially
            eval_groups_exercise = [g + '_exercise_1week' for g in groups]
            eval_dataset = MultiSignalSegmentDataset(
                identifiers=identifier_list, 
                groups=eval_groups_exercise, 
                signal_type=signal_type, 
                data_path=data_folder, 
                config_path=config_folder, 
                label_path=label_folder,
                cycle_num=cycle_num,
                exercise=False  # Set to False because we already added '_exercise' in the group name
            )
        else:
            # Evaluate on normal data after 1 week
            # eval_dataset = MultiSignalSegmentDataset(
            #     identifiers=identifier_list, 
            #     groups=eval_groups, 
            #     signal_type=signal_type, 
            #     data_path=data_folder, 
            #     config_path=config_folder, 
            #     label_path=label_folder,
            #     cycle_num=cycle_num,
            #     exercise=False
            # )
            eval_dataset = MultiSignalChunkDataset(
                identifiers=identifier_list,
                groups=eval_groups,      # e.g., ['spk_earphones_1week']
                signal_type=signal_type,
                chunk_duration=3.0,      # Same as training
                window_stride=1.5,       # Can use larger stride for faster eval
                data_path=data_folder,
                config_path=config_folder,
                bpm_range=(75, 75),      # No augmentation for evaluation (single BPM)
                bpm_step=1,
                exercise=False
            )
        
        if len(eval_dataset) == 0:
            print(f"No 1-week data found for {identifier}. Skipping...")
            continue
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"1-week evaluation samples: {len(eval_dataset)}")
        
        # Setup K-Fold cross-validation
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_seed)
        dataset_indices = list(range(len(train_dataset)))
        
        # Track results across folds
        crossfold_sim = {}
        crossfold_soi = {}
        crossfold_cos = {}
        best_sum_global = float('-inf')
        
        # Cross-validation loop
        for fold, (train_indices, val_indices) in enumerate(kf.split(dataset_indices)):
            print(f"\n{'='*60}")
            print(f"Starting Fold {fold + 1}/{k_folds}")
            print(f"{'='*60}\n")
            
            # Initialize model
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
            eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_processed)
            
            # Track results for this fold
            crossfold_sim[str(fold+1)] = {}
            crossfold_soi[str(fold+1)] = {}
            crossfold_cos[str(fold+1)] = {}
            
            # Training loop
            for epoch in range(num_epochs):
                model.train()
                running_loss = 0.0
                
                for inearpcg_signal, target_signal, info in tqdm(train_dataloader, desc=f"Fold {fold + 1}, Epoch {epoch + 1}/{num_epochs}"):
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
                print(f"Fold {fold + 1}, Epoch [{epoch + 1}/{num_epochs}], Training Loss: {avg_train_loss:.4f}")

                # Evaluate on 1-week data periodically
                if (epoch + 1) % 5 == 0 and epoch > 10:
                    print(f"\nEvaluating on 1-week data...")
                    
                    # OLD EVALUATION (commented out - uses traditional metrics)
                    # eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(
                    #     model, eval_dataloader, criterion, device, eval_save_folder, 
                    #     epoch=epoch + 1, subject=identifier, fold=fold, phase=mode
                    # )
                    
                    # NEW EVALUATION (offset-robust metrics)
                    eval_loss, avg_cross_corr, avg_envelope_corr, avg_ssim, med_cross_corr, med_envelope_corr, med_ssim, all_metrics = evaluate_model_with_offset_robust_metrics(
                        model, eval_dataloader, criterion, device, eval_save_folder, 
                        epoch=epoch + 1, subject=identifier, fold=fold, phase=mode, fs=target_fs
                    )
                    
                    # Step the scheduler
                    model_scheduler.step(eval_loss)
                    
                    # Store results - NEW: using offset-robust metrics
                    # crossfold_sim now stores cross_corr, crossfold_soi stores envelope_corr, crossfold_cos stores ssim
                    if str(epoch+1) not in crossfold_sim[str(fold+1)]:
                        crossfold_sim[str(fold+1)][str(epoch+1)] = {}
                        crossfold_soi[str(fold+1)][str(epoch+1)] = {}
                        crossfold_cos[str(fold+1)][str(epoch+1)] = {}
                    
                    # OLD CODE (commented out - traditional metrics)
                    # crossfold_sim[str(fold+1)][str(epoch+1)]['avg'] = avg_sim
                    # crossfold_sim[str(fold+1)][str(epoch+1)]['med'] = med_sim
                    # crossfold_soi[str(fold+1)][str(epoch+1)]['avg'] = avg_soi
                    # crossfold_soi[str(fold+1)][str(epoch+1)]['med'] = med_soi
                    # crossfold_cos[str(fold+1)][str(epoch+1)]['avg'] = avg_cos
                    # crossfold_cos[str(fold+1)][str(epoch+1)]['med'] = med_cos
                    
                    # NEW CODE - offset-robust metrics
                    crossfold_sim[str(fold+1)][str(epoch+1)]['avg'] = avg_cross_corr
                    crossfold_sim[str(fold+1)][str(epoch+1)]['med'] = med_cross_corr
                    crossfold_soi[str(fold+1)][str(epoch+1)]['avg'] = avg_envelope_corr
                    crossfold_soi[str(fold+1)][str(epoch+1)]['med'] = med_envelope_corr
                    crossfold_cos[str(fold+1)][str(epoch+1)]['avg'] = avg_ssim
                    crossfold_cos[str(fold+1)][str(epoch+1)]['med'] = med_ssim
                    
                    # Check if this is the best epoch
                    # OLD: current_sum = float(avg_sim) + float(avg_soi)
                    # NEW: Using cross_corr + envelope_corr (both range 0-1, higher is better)
                    current_sum = float(avg_cross_corr) + float(avg_envelope_corr)
                    epoch_eval = epoch + 1
                    prefixes_current = [f"input_{fold+1}_{epoch_eval}_", f"groundtruth_{fold+1}_{epoch_eval}_", f"prediction_{fold+1}_{epoch_eval}_"]
                    graph_prefix_current = f"comparison_{fold+1}_epoch_{epoch_eval}_"
                    
                    if current_sum > best_sum_global:
                        # New global best: remove all previously saved .npy files and comparison graphs except the ones for this (fold,epoch)
                        best_sum_global = current_sum
                        print(f'New best (fold {fold+1}, epoch {epoch_eval}) with cross_corr+envelope_corr = {current_sum:.4f} -> keeping files and removing previous ones')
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
                        model_save_path = os.path.join(save_path, f"best_model_{identifier}_{mode}.pth")
                        torch.save(model.state_dict(), model_save_path)
                        print(f"Best model saved at fold {fold+1}, epoch {epoch_eval}")
                    else:
                        # Not the best: remove files for this (fold, epoch)
                        print(f'Not better than best {best_sum_global:.4f}, removing files for fold {fold+1} epoch {epoch_eval}')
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
        
        # Write detailed CSV with all folds and epochs
        output_file = os.path.join(eval_save_folder, f'{identifier}_{mode}_number.csv')
        with open(output_file, mode='w', newline='') as file:
            writer = csv.writer(file)
            # Write the header - UPDATED for offset-robust metrics
            writer.writerow(['Fold', 'Epoch', 'Metric', 'Average', 'Median'])
            # Write the data - NEW metric names
            for fold in crossfold_sim:
                for epoch in crossfold_sim[fold]:
                    # OLD: 'Similarity Score' -> NEW: 'Cross-Correlation'
                    sim_avg = round(crossfold_sim[fold][epoch]['avg'], 4)
                    sim_med = round(crossfold_sim[fold][epoch]['med'], 4)
                    writer.writerow([fold, epoch, 'Cross-Correlation', sim_avg, sim_med])

                    # OLD: 'SOI' -> NEW: 'Envelope Correlation'
                    soi_avg = round(crossfold_soi[fold][epoch]['avg'], 4)
                    soi_med = round(crossfold_soi[fold][epoch]['med'], 4)
                    writer.writerow([fold, epoch, 'Envelope Correlation', soi_avg, soi_med])

                    # OLD: 'Cosine Similarity' -> NEW: 'SSIM'
                    cos_avg = round(crossfold_cos[fold][epoch]['avg'], 4)
                    cos_med = round(crossfold_cos[fold][epoch]['med'], 4)
                    writer.writerow([fold, epoch, 'SSIM', cos_avg, cos_med])
        print(f"\n . . . Results saved to {output_file} \n")
        
        # Collect metrics for std dev calculation
        # NOTE: Variable names kept as sim/soi/cos for compatibility, but they now store:
        #   sim -> cross_corr, soi -> envelope_corr, cos -> ssim
        avg_sim_list = []
        med_sim_list = []
        avg_soi_list = []
        med_soi_list = []
        avg_cos_list = []
        med_cos_list = []

        for fold in crossfold_sim:
            # Find the epoch with the highest median envelope correlation (stored in crossfold_soi) in the current fold
            # OLD: max_epoch = max(crossfold_sim[fold], key=lambda epoch: crossfold_soi[fold][epoch]['med'])
            # NEW: Still using envelope_corr (stored in soi) as the selection criterion
            max_epoch = max(crossfold_sim[fold], key=lambda epoch: crossfold_soi[fold][epoch]['med'])
            
            # Extract metrics (cross_corr, envelope_corr, ssim)
            max_med_sim = crossfold_sim[fold][max_epoch]['med']  # median cross_corr
            corr_avg_sim = crossfold_sim[fold][max_epoch]['avg']  # avg cross_corr
            corr_avg_soi = crossfold_soi[fold][max_epoch]['avg']  # avg envelope_corr
            corr_med_soi = crossfold_soi[fold][max_epoch]['med']  # median envelope_corr
            corr_avg_cos = crossfold_cos[fold][max_epoch]['avg']  # avg ssim
            corr_med_cos = crossfold_cos[fold][max_epoch]['med']  # median ssim

            avg_sim_list.append(corr_avg_sim)
            med_sim_list.append(max_med_sim)
            avg_soi_list.append(corr_avg_soi)
            med_soi_list.append(corr_med_soi)
            avg_cos_list.append(corr_avg_cos)
            med_cos_list.append(corr_med_cos)

            # Print the fold-specific results with NEW metric names
            print(f"Fold {fold}: Med CrossCorr = {max_med_sim:.4f}, Avg CrossCorr = {corr_avg_sim:.4f} ; Avg EnvCorr = {corr_avg_soi:.4f}, Med EnvCorr = {corr_med_soi:.4f} ; Avg SSIM = {corr_avg_cos:.4f}, Med SSIM = {corr_med_cos:.4f}")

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

        # Print the averages and std devs - UPDATED with new metric names
        print(f'{signal_type} {groups[0]} {identifier}')
        print(f"Average of Avg Cross-Correlation across all folds: {average_avg_sim:.4f} ± {std_avg_sim:.4f}")
        print(f"Average of Med Cross-Correlation across all folds: {average_med_sim:.4f} ± {std_med_sim:.4f}")
        print(f"Average of Avg Envelope Correlation across all folds: {average_avg_soi:.4f} ± {std_avg_soi:.4f}")
        print(f"Average of Med Envelope Correlation across all folds: {average_med_soi:.4f} ± {std_med_soi:.4f}")
        print(f"Average of Avg SSIM across all folds: {average_avg_cos:.4f} ± {std_avg_cos:.4f}")
        print(f"Average of Med SSIM across all folds: {average_med_cos:.4f} ± {std_med_cos:.4f}")
        
        # Write detailed summary to text file - UPDATED with new metric names
        summary_txt_file = os.path.join(eval_save_folder, f"{identifier}_{mode}_summary.txt")
        with open(summary_txt_file, 'w') as f:
            f.write(f"{mode.capitalize()} Evaluation Results (K-Fold Cross-Validation)\n")
            f.write(f"{'='*80}\n")
            f.write(f"Subject: {identifier}\n")
            f.write(f"Signal Type: {signal_type}\n")
            f.write(f"Device: {groups[0]}\n")
            f.write(f"Mode: {mode}\n")
            f.write(f"Training Samples: {len(train_dataset)}\n")
            f.write(f"1-Week Samples: {len(eval_dataset)}\n")
            f.write(f"K-Folds: {k_folds}\n\n")
            f.write(f"Cross-Validation Results (Offset-Robust Metrics):\n")
            f.write(f"Average of Avg Cross-Correlation: {average_avg_sim:.4f} ± {std_avg_sim:.4f}\n")
            f.write(f"Average of Med Cross-Correlation: {average_med_sim:.4f} ± {std_med_sim:.4f}\n")
            f.write(f"Average of Avg Envelope Correlation: {average_avg_soi:.4f} ± {std_avg_soi:.4f}\n")
            f.write(f"Average of Med Envelope Correlation: {average_med_soi:.4f} ± {std_med_soi:.4f}\n")
            f.write(f"Average of Avg SSIM: {average_avg_cos:.4f} ± {std_avg_cos:.4f}\n")
            f.write(f"Average of Med SSIM: {average_med_cos:.4f} ± {std_med_cos:.4f}\n")
        
        print(f"Detailed summary saved to {summary_txt_file}")
        print(f"\nCompleted processing for {identifier}\n")
    
    time_end = time.time()
    total_time = round((time_end - time_start) / 60, 2)
    print(f"\n{'='*80}")
    print(f"Total time used: {total_time} minutes")
    print(f"{'='*80}\n")
