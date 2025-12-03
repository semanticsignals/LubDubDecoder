from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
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
from dataset import MultiSignalChunkDataset, MultiSignalSegmentDataset, MultiSignalAugmentDataset
from utils import compute_spectral_overlap_index, collate_fn_processed

import pdb

def evaluate_model(model, dataloader, criterion, device, save_folder, epoch, subject, phase='exercise'):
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
                input_file = os.path.join(save_folder, f"input_{subject}_{phase}_{epoch}_{idx}.npy")
                groundtruth_file = os.path.join(save_folder, f"groundtruth_{subject}_{phase}_{epoch}_{idx}.npy")
                prediction_file = os.path.join(save_folder, f"prediction_{subject}_{phase}_{epoch}_{idx}.npy")
                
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
    subject=subject+'_exercise'
    if info_ls:
        for idx in range(min(1, len(info_ls))):
            plot_eval_results(save_folder, subject, epoch, idx, avg_sim, avg_soi, avg_loss, save_plot=True, info=info_ls[idx])
            input_file = os.path.join(save_folder, f"input_{subject}_{phase}_{epoch}_{idx}.npy")
            if os.path.exists(input_file):
                os.remove(input_file)

    return avg_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos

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
    parser.add_argument('--signal_type', type=str, default='gcg', help='Type of signal to process (e.g., scg, gcg)')
    parser.add_argument('--groups', nargs='+', default=['spk_earphones'], help='List of groups to process')
    parser.add_argument('--identifiers', nargs='+', default=['siqi'], help='List of identifiers with exercise data')
    parser.add_argument('--mode', type=str, default='exercise', help='Mode of operation')
    args = parser.parse_args()

    data_folder = args.data_folder
    config_folder = args.config_folder
    label_folder = args.label_folder
    target_fs = args.target_fs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    num_epochs = args.num_epochs
    cycle_num = args.cycle_num
    
    signal_type = args.signal_type
    groups = args.groups
    identifiers = args.identifiers
    mode = args.mode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)
    
    # Set random seed for reproducibility
    random_seed = 42
    generator = torch.Generator().manual_seed(random_seed)

    # Process each subject with exercise data
    for identifier in identifiers:
        print(f"\n{'='*80}")
        print(f"Processing subject: {identifier}")
        print(f"{'='*80}\n")
        
        identifier_list = [identifier]
        eval_save_folder = f"/ocean/projects/cis250008p/szhang22/lubdub/eval/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_{groups[0]}"
        save_path = f"/ocean/projects/cis250008p/szhang22/lubdub/pth/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_{groups[0]}"
        
        os.makedirs(eval_save_folder, exist_ok=True)
        os.makedirs(save_path, exist_ok=True)
        print(f"Save path: {eval_save_folder}")
        
        # Load pre-exercise (normal) dataset for training
        print("\nLoading pre-exercise (training) dataset...")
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
        
        # Load post-exercise dataset for evaluation
        print("Loading post-exercise (evaluation) dataset...")
        # For exercise data, we need to specify a flag or modify the dataset to load exercise files
        # Assuming dataset can handle exercise files with proper naming convention
        # eval_dataset = MultiSignalSegmentDataset(
        #     identifiers=identifier_list, 
        #     groups=groups, 
        #     signal_type=signal_type, 
        #     data_path=data_folder, 
        #     config_path=config_folder, 
        #     label_path=label_folder,
        #     cycle_num = cycle_num,
        #     exercise=True  # This flag needs to be added to dataset.py to load exercise files
        # )
        eval_dataset = MultiSignalChunkDataset(
            identifiers=identifier_list,
            groups=groups,      # e.g., ['spk_earphones_1week']
            signal_type=signal_type,
            chunk_duration=3.0,      # Same as training
            window_stride=1.5,       # Can use larger stride for faster eval
            data_path=data_folder,
            config_path=config_folder,
            bpm_range=(75, 75),      # No augmentation for evaluation (single BPM)
            bpm_step=1,
            exercise=True
        )

        
        if len(eval_dataset) == 0:
            print(f"No exercise data found for {identifier}. Skipping...")
            continue
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Exercise samples: {len(eval_dataset)}")
        
        # Initialize model
        model = PCGtoSCG_Orig()
        model.to(device)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        model_optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
        
        # Initialize the learning rate scheduler
        model_scheduler = ReduceLROnPlateau(model_optimizer, mode='min', factor=0.5, patience=5, verbose=True)

        # Create dataloaders
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_processed)
        eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_processed)
        
        # Track results across epochs
        epoch_results = {}
        best_sum = float('-inf')
        best_epoch = -1
        
        # Training loop
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            
            for inearpcg_signal, target_signal, info in tqdm(train_dataloader, desc=f"Subject {identifier}, Epoch {epoch + 1}/{num_epochs}"):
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
            print(f"Subject {identifier}, Epoch [{epoch + 1}/{num_epochs}], Training Loss: {avg_train_loss:.4f}")

            # Evaluate on exercise data periodically
            if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
                print(f"\nEvaluating on exercise data...")
                eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(
                    model, eval_dataloader, criterion, device, eval_save_folder, 
                    epoch=epoch + 1, subject=identifier, phase='exercise'
                )
                
                # Step the scheduler
                model_scheduler.step(eval_loss)
                
                # Store results
                epoch_results[epoch + 1] = {
                    'avg_sim': avg_sim,
                    'med_sim': med_sim,
                    'avg_soi': avg_soi,
                    'med_soi': med_soi,
                    'avg_cos': avg_cos,
                    'med_cos': med_cos,
                    'eval_loss': eval_loss
                }
                
                # Check if this is the best epoch
                current_sum = float(avg_sim) + float(avg_soi)
                if current_sum > best_sum:
                    best_sum = current_sum
                    best_epoch = epoch + 1
                    
                    # Save the best model
                    model_save_path = os.path.join(save_path, f"best_model_{identifier}.pth")
                    torch.save(model.state_dict(), model_save_path)
                    print(f"New best model saved at epoch {best_epoch} with sim+soi = {best_sum:.4f}")
                    
                    # Remove old evaluation files and keep only the best
                    for root, dirs, files in os.walk(eval_save_folder):
                        for fname in files:
                            if fname.startswith(('input_', 'groundtruth_', 'prediction_', 'comparison_')):
                                # Keep files from current epoch
                                if f"_{epoch + 1}_" not in fname and f"_epoch_{epoch + 1}_" not in fname:
                                    file_path = os.path.join(root, fname)
                                    try:
                                        os.remove(file_path)
                                    except Exception as e:
                                        pass
                
                print()
        
        # Write summary to CSV
        summary_file = os.path.join(eval_save_folder, f"{identifier}_exercise_summary.csv")
        with open(summary_file, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Subject", "Epoch", "Avg Sim", "Med Sim", "Avg SOI", "Med SOI", "Avg Cos", "Med Cos", "Eval Loss"])
            
            for epoch, results in epoch_results.items():
                writer.writerow([
                    identifier,
                    epoch,
                    f"{results['avg_sim']:.4f}",
                    f"{results['med_sim']:.4f}",
                    f"{results['avg_soi']:.4f}",
                    f"{results['med_soi']:.4f}",
                    f"{results['avg_cos']:.4f}",
                    f"{results['med_cos']:.4f}",
                    f"{results['eval_loss']:.4f}"
                ])
        
        print(f"\nSummary saved to {summary_file}")
        
        # Print best results
        if best_epoch > 0:
            best_results = epoch_results[best_epoch]
            print(f"\nBest epoch: {best_epoch}")
            print(f"Best Avg Sim: {best_results['avg_sim']:.4f}")
            print(f"Best Med Sim: {best_results['med_sim']:.4f}")
            print(f"Best Avg SOI: {best_results['avg_soi']:.4f}")
            print(f"Best Med SOI: {best_results['med_soi']:.4f}")
            print(f"Best Avg Cos: {best_results['avg_cos']:.4f}")
            print(f"Best Med Cos: {best_results['med_cos']:.4f}")
        
        # Write detailed summary to text file
        summary_txt_file = os.path.join(eval_save_folder, f"{identifier}_exercise_summary.txt")
        with open(summary_txt_file, 'w') as f:
            f.write(f"Exercise Evaluation Results\n")
            f.write(f"{'='*80}\n")
            f.write(f"Subject: {identifier}\n")
            f.write(f"Signal Type: {signal_type}\n")
            f.write(f"Device: {groups[0]}\n")
            f.write(f"Training Samples: {len(train_dataset)}\n")
            f.write(f"Exercise Samples: {len(eval_dataset)}\n")
            f.write(f"\nBest Epoch: {best_epoch}\n")
            if best_epoch > 0:
                best_results = epoch_results[best_epoch]
                f.write(f"Best Avg Sim: {best_results['avg_sim']:.4f}\n")
                f.write(f"Best Med Sim: {best_results['med_sim']:.4f}\n")
                f.write(f"Best Avg SOI: {best_results['avg_soi']:.4f}\n")
                f.write(f"Best Med SOI: {best_results['med_soi']:.4f}\n")
                f.write(f"Best Avg Cos: {best_results['avg_cos']:.4f}\n")
                f.write(f"Best Med Cos: {best_results['med_cos']:.4f}\n")
        
        print(f"Detailed summary saved to {summary_txt_file}")
        print(f"\nCompleted processing for {identifier}\n")
    
    time_end = time.time()
    total_time = round((time_end - time_start) / 60, 2)
    print(f"\n{'='*80}")
    print(f"Total time used: {total_time} minutes")
    print(f"{'='*80}\n")
