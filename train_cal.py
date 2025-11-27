import os
import csv
import time
import argparse
import statistics
import pandas as pd
import numpy as np
import scipy.signal
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from model_orig import PCGtoSCG_Orig
from model_temp import PCGtoSCG_Temp
from plot_npy import plot_eval_results
from dataset import MultiSignalSegmentDataset, MultiSignalAugmentDataset
from utils import compute_similarity_score, compute_spectral_overlap_index, custom_collate_fn, collate_fn_processed, collate_fn_info

def evaluate_model(model, dataloader, criterion, device, save_folder, epoch, subject):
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
        for idx, (inearpcg_signal, target_signal, info) in enumerate(tqdm(dataloader, desc="Evaluating")):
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

            if idx>=0:
                # Save to files
                input_file = os.path.join(save_folder, f"input_{subject}_{epoch}_{idx}.npy")
                groundtruth_file = os.path.join(save_folder, f"groundtruth_{subject}_{epoch}_{idx}.npy")
                prediction_file = os.path.join(save_folder, f"prediction_{subject}_{epoch}_{idx}.npy")
                # Save to files
                np.save(input_file, inearpcg_signal.cpu().numpy())
                np.save(groundtruth_file, target_signal.cpu().numpy())
                np.save(prediction_file, outputs.squeeze(1).cpu().numpy())
                info_ls.append(info) # 如果有很多个batch，只保存第一个batch的信息

            # 只用有效的一小块进行评估
            # Compute SOI for each signal in the batch
            st_value = 20
            ed_value = 200
            for gt, pred in zip(groundtruths, predictions):
                valuable_gt =  gt[st_value:ed_value]
                valuable_pred = pred[st_value:ed_value]
                soi = compute_spectral_overlap_index(valuable_gt.flatten(), valuable_pred.flatten())
                soi_ls.append(soi)

            for gt, pred in zip(groundtruths, predictions):
                valuable_gt =  gt[st_value:ed_value]
                valuable_pred = pred[st_value:ed_value]
                sim, _ = pearsonr(valuable_gt, valuable_pred)
                sim_ls.append(sim)
            
            for gt, pred in zip(groundtruths, predictions):
                valuable_gt = gt[st_value:ed_value].reshape(1, -1)  # Reshape for sklearn's cosine_similarity
                valuable_pred = pred[st_value:ed_value].reshape(1, -1)
                cosine_sim = cosine_similarity(valuable_gt, valuable_pred)[0][0]  # Compute cosine similarity
                cos_ls.append(cosine_sim)

            # plot_eval_results(eval_save_folder, subject, epoch, idx, similarity_score, idx_soi, loss, original_signal=inearpcg_signal.cpu().numpy(), save_plot=True)
        
    avg_sim = statistics.mean(sim_ls)
    med_sim = statistics.median(sim_ls)
    print(f"Average Similarity Score: {avg_sim:.4f}, Median Similarity Score: {med_sim:.4f}")

    avg_soi = statistics.mean(soi_ls)
    med_soi = statistics.median(soi_ls)
    print(f"Average Spectral Overlap Index (SOI): {avg_soi:.4f}, Median SOI: {med_soi:.4f}")
    
    avg_cos = statistics.mean(cos_ls)
    med_cos = statistics.median(cos_ls)
    print(f"Average Cosine Similarity: {avg_cos:.4f}, Median Cosine Similarity: {med_cos:.4f}")
    
    avg_loss = total_loss / len(dataloader)
    print(f"Evaluation Loss: {avg_loss:.4f}")

    # plot_eval_results(eval_save_folder, subject, epoch, 0, med_sim, med_soi, avg_loss, save_plot=True, info=info_ls[0])
    for idx in range(1):
        plot_eval_results(save_folder, subject, epoch, idx, avg_sim, avg_soi, avg_loss, save_plot=True, info=info_ls[idx])
        input_file = os.path.join(save_folder, f"input_{subject}_{epoch}_{idx}.npy")
        groundtruth_file = os.path.join(save_folder, f"groundtruth_{subject}_{epoch}_{idx}.npy")
        prediction_file = os.path.join(save_folder, f"prediction_{subject}_{epoch}_{idx}.npy")
        os.remove(input_file)
        # os.remove(groundtruth_file)
        # os.remove(prediction_file)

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
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs for training')
    parser.add_argument('--cycle_num', type=int, default=200, help='Number of cycles to consider from each subject')
    parser.add_argument('--calibration_cycles', type=int, default=5, help='Number of cycles to use for calibration')
    parser.add_argument('--signal_type', type=str, default='scg', help='Type of signal to process (e.g., scg, pcg)')
    parser.add_argument('--groups', nargs='+', default=['mic_wireless'], help='List of groups to process')
    parser.add_argument('--identifiers', nargs='+', default=['bert', 'caroline', 'nicholas', 'saksham'], help='List of identifiers')
    parser.add_argument('--identifier', type=str, default='four', help='Identifier for the current run')
    parser.add_argument('--mode', type=str, default='cross', help='Mode of operation (e.g., cross, intra)')
    args = parser.parse_args()

    data_folder = args.data_folder
    config_folder = args.config_folder
    label_folder = args.label_folder
    target_fs = args.target_fs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    num_epochs = args.num_epochs
    cycle_num = args.cycle_num
    calibration_cycles = args.calibration_cycles
    
    signal_type = args.signal_type
    groups = args.groups
    identifiers = args.identifiers
    identifier = args.identifier
    mode = args.mode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)
    
    # data_folder = "/ocean/projects/cis250008p/szhang22/lubdub/data"
    # config_folder = "/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output"
    # label_folder = "/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_cycle"
    # target_fs = 500
    # batch_size = 16
    # learning_rate = 1e-4
    # num_epochs = 20
    
    # signal_type = 'scg'
    # groups = ['mic_wireless']
    # # identifiers = [
    # #     'bert', 'david', 'lauraine', 'nicholas', 'saksham', 'xiwen', 'yuxing',
    # #     'caroline', 'duc', 'lydia', 'paul', 'yibo', 'zhaofeng',
    # #     'art', 'daniel', 'jiangyifei', 'qiushi', 'shivam', 'yiwen'
    # # ]
    # identifiers = ['bert', 'caroline', 'nicholas', 'saksham']
    # identifier = 'four'
    # mode = 'cross'
    eval_save_folder = f"/ocean/projects/cis250008p/szhang22/lubdub/eval/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_{groups[0]}"
    save_path = f"/ocean/projects/cis250008p/szhang22/lubdubb/pth/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_{groups[0]}"
    processed_dataset_path = f"/ocean/projects/cis250008p/szhang22/lubdub/data/saved_dataset/{mode}_{signal_type}_{groups[0]}_{identifier}.pt"
    print("Save path:", eval_save_folder)

    random_seed = 42
    generator = torch.Generator().manual_seed(random_seed)

    # Load dataset and split into train and evaluation sets
    if os.path.exists(processed_dataset_path):
        print("Loading processed dataset from file...")
        dataset = torch.load(processed_dataset_path)
    else:
        print("\nProcessing DATASET...")
        # train_dataset = MultiSignalAugmentDataset(identifiers=identifiers, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder, cycle_num=cycle_num)
        eval_dataset = MultiSignalSegmentDataset(identifiers=identifiers, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder)
        train_dataset = eval_dataset
        # torch.save(dataset, processed_dataset_path)
        # print("Dataset saved.")
    subjects = train_dataset.get_subjects()
    print(f"\nSubjects (type: {type(subjects)}): {len(subjects)} {subjects}")
    
    crosssubj_sim = {}
    crosssubj_soi = {}
    crosssubj_cos = {}
    # Track best sum (sim + soi) seen so far for each subject to keep only best outputs
    best_sum_per_subject = {}
    for subject in subjects:
        print(f"\nLeaving out subject: {subject}")
        
        # Initialize models
        model = PCGtoSCG_Orig()
        model.to(device)
        
        # Loss and optimizers
        criterion = nn.MSELoss()
        model_optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
        
        # Initialize the learning rate scheduler
        model_scheduler = ReduceLROnPlateau(model_optimizer, mode='min', factor=0.5, patience=5, verbose=True)

        # Split data
        train_data = train_dataset.get_data_except_subject(subject)
        eval_data = eval_dataset.get_data_for_subject(subject)

        train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_info)
        eval_dataloader = DataLoader(eval_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_info)

        # Training loop for this subject (n-1 subjects)
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            for inearpcg_signal, target_signal, info in tqdm(train_dataloader, desc=f"Subject {subject}, Epoch {epoch + 1}/{num_epochs}"):
                inearpcg_signal, target_signal = inearpcg_signal.to(device), target_signal.to(device)
                model_optimizer.zero_grad()
                outputs = model(inearpcg_signal.unsqueeze(1)) 
                if outputs.size(2) > target_signal.size(1): 
                    outputs = outputs[:, :, :target_signal.size(1)] 
                elif outputs.size(2) < target_signal.size(1): 
                    target_signal = target_signal[:, :outputs.size(2)]
                reconstruction_loss = criterion(outputs.squeeze(1), target_signal)
                loss = reconstruction_loss
                loss.backward()
                model_optimizer.step()
                running_loss += loss.item()
            print(f"Subject {subject}, Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_dataloader):.4f}")

            # Evaluate the model periodically
            if (epoch + 1) % 4 == 0:
                os.makedirs(eval_save_folder, exist_ok=True)
                eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(model, eval_dataloader, criterion, device, eval_save_folder, epoch=epoch + 1, subject=subject)
                model_scheduler.step(eval_loss)
                
                # Decide whether to keep the saved files for this (subject, epoch)
                current_sum = float(avg_sim) + float(avg_soi)
                epoch_eval = epoch + 1
                prefixes_current = [f"input_{subject}_{epoch_eval}_", f"groundtruth_{subject}_{epoch_eval}_", f"prediction_{subject}_{epoch_eval}_"]
                # graph file prefix for this epoch
                graph_prefix_current = f"comparison_{subject}_epoch_{epoch_eval}_"
                
                # Initialize best sum for this subject if not exists
                if subject not in best_sum_per_subject:
                    best_sum_per_subject[subject] = float('-inf')
                
                if current_sum > best_sum_per_subject[subject]:
                    # New best for this subject: remove all previously saved files and graphs for this subject
                    best_sum_per_subject[subject] = current_sum
                    print(f'New best for subject {subject} (epoch {epoch_eval}) with sim+soi = {current_sum:.4f} -> keeping files and removing previous ones')
                    for root, dirs, files in os.walk(eval_save_folder):
                        for fname in files:
                            # remove previous .npy files for this subject
                            if fname.endswith('.npy') and (fname.startswith(f'input_{subject}_') or fname.startswith(f'groundtruth_{subject}_') or fname.startswith(f'prediction_{subject}_')):
                                if not any(fname.startswith(p) for p in prefixes_current):
                                    fp = os.path.join(root, fname)
                                    try:
                                        os.remove(fp)
                                        print(f'Deleted previous {fp}')
                                    except Exception as e:
                                        print(f'Failed to delete {fp}: {e}')
                            # remove previous comparison graphs (png) for this subject
                            if fname.endswith('.png') and fname.startswith(f'comparison_{subject}_'):
                                if not fname.startswith(graph_prefix_current):
                                    fp = os.path.join(root, fname)
                                    try:
                                        os.remove(fp)
                                        print(f'Deleted previous graph {fp}')
                                    except Exception as e:
                                        print(f'Failed to delete graph {fp}: {e}')
                    # Remove empty directories if any (except top folder)
                    for root, dirs, files in os.walk(eval_save_folder, topdown=False):
                        if root == eval_save_folder:
                            continue
                        try:
                            if not os.listdir(root):
                                os.rmdir(root)
                                print(f'Removed empty directory {root}')
                        except Exception:
                            pass
                else:
                    # Not a new best for this subject: delete files and graphs for this epoch to save space
                    print(f'Current subject {subject} (epoch {epoch_eval}) sim+soi = {current_sum:.4f} <= best {best_sum_per_subject[subject]:.4f} -> deleting files for this epoch to save space')
                    prefixes = prefixes_current
                    for root, dirs, files in os.walk(eval_save_folder):
                        for fname in files:
                            for p in prefixes:
                                if fname.startswith(p) and fname.endswith('.npy'):
                                    fp = os.path.join(root, fname)
                                    try:
                                        os.remove(fp)
                                        print(f'Deleted {fp}')
                                    except Exception as e:
                                        print(f'Failed to delete {fp}: {e}')
                            # delete graphs for this epoch
                            if fname.startswith(graph_prefix_current) and fname.endswith('.png'):
                                fp = os.path.join(root, fname)
                                try:
                                    os.remove(fp)
                                    print(f'Deleted graph {fp}')
                                except Exception as e:
                                    print(f'Failed to delete graph {fp}: {e}')
                    # Remove empty directories if any
                    for root, dirs, files in os.walk(eval_save_folder, topdown=False):
                        if root == eval_save_folder:
                            continue
                        try:
                            if not os.listdir(root):
                                os.rmdir(root)
                                print(f'Removed empty directory {root}')
                        except Exception:
                            pass
                
                # Update crosssubj dictionaries
                if str(subject) not in crosssubj_sim:
                    crosssubj_sim[str(subject)] = {}
                if str(epoch+1) not in crosssubj_sim[str(subject)]:
                    crosssubj_sim[str(subject)][str(epoch+1)] = {'avg': round(avg_sim, 4), 'med': round(med_sim, 4)}
                if str(subject) not in crosssubj_soi:
                    crosssubj_soi[str(subject)] = {}
                if str(epoch+1) not in crosssubj_soi[str(subject)]:
                    crosssubj_soi[str(subject)][str(epoch+1)] = {'avg': round(avg_soi, 4), 'med': round(med_soi, 4)}
                if str(subject) not in crosssubj_cos:
                    crosssubj_cos[str(subject)] = {}
                if str(epoch+1) not in crosssubj_cos[str(subject)]:
                    crosssubj_cos[str(subject)][str(epoch+1)] = {'avg': round(avg_cos, 4), 'med': round(med_cos, 4)}
                print('\n')
                

                
        
        summary_file = os.path.join(eval_save_folder, f"{identifier}_summary.csv")
        # Write header if file does not exist
        if not os.path.exists(summary_file):
            with open(summary_file, "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Subject", "Before/After", "Avg Sim", "Med Sim", "Avg SOI", "Med SOI", "Avg Cos", "Med Cos"])
        # Write before calibration row
        with open(summary_file, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                subject,
                "before",
                f"{avg_sim:.4f}",
                f"{med_sim:.4f}",
                f"{avg_soi:.4f}",
                f"{med_soi:.4f}",
                f"{avg_cos:.4f}",
                f"{med_cos:.4f}"
            ])
        
        # If calibration_cycles == 0, skip calibration and copy 'before' as 'after'
        if calibration_cycles == 0:
            with open(summary_file, "a", newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    subject,
                    "after",
                    f"{avg_sim:.4f}",
                    f"{med_sim:.4f}",
                    f"{avg_soi:.4f}",
                    f"{med_soi:.4f}",
                    f"{avg_cos:.4f}",
                    f"{med_cos:.4f}"
                ])
            continue  # Skip calibration part for this subject

        # Before calibration loop
        calibration_lr = learning_rate * 1.5  # or any factor you want
        calibration_optimizer = optim.Adam(model.parameters(), lr=calibration_lr, betas=(0.9, 0.999))

        # Calibration/finetuning step: use a few cycles from the left-out subject
        # Get a small subset of eval_data for calibration
        if hasattr(eval_data, '__getitem__'):
            calibration_indices = list(range(min(calibration_cycles, len(eval_data))))
            calibration_subset = torch.utils.data.Subset(eval_data, calibration_indices)
        else:
            # If eval_data is already a list or similar
            calibration_subset = eval_data[:calibration_cycles]

        calibration_loader = DataLoader(calibration_subset, batch_size=calibration_cycles, shuffle=True, collate_fn=collate_fn_info)
        model.train()
        calibration_epochs = 10  # Number of finetuning epochs
        for cal_epoch in range(calibration_epochs):
            for inearpcg_signal, target_signal, info in calibration_loader:
                inearpcg_signal, target_signal = inearpcg_signal.to(device), target_signal.to(device)
                calibration_optimizer.zero_grad()
                outputs = model(inearpcg_signal.unsqueeze(1))
                if outputs.size(2) > target_signal.size(1):
                    outputs = outputs[:, :, :target_signal.size(1)]
                elif outputs.size(2) < target_signal.size(1):
                    target_signal = target_signal[:, :outputs.size(2)]
                loss = criterion(outputs.squeeze(1), target_signal)
                loss.backward()
                calibration_optimizer.step()
            print(f"Calibration (finetune) for subject {subject}, epoch {cal_epoch+1}/{calibration_epochs}, loss: {loss.item():.4f}")

        # After calibration, evaluate on the rest of the subject's data (excluding calibration cycles)
        if hasattr(eval_data, '__getitem__'):
            test_indices = list(range(calibration_cycles, len(eval_data)))
            test_subset = torch.utils.data.Subset(eval_data, test_indices)
        else:
            test_subset = eval_data[calibration_cycles:]
        test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_info)
        os.makedirs(eval_save_folder, exist_ok=True)
        eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(model, test_loader, criterion, device, eval_save_folder, epoch='calibrated', subject=subject)

        # Save/print summary as before
        print(f"Subject {subject} (after calibration): Avg Sim = {avg_sim:.4f} , Med Sim = {med_sim:.4f}")
        print(f'Subject {subject} (after calibration): Avg SOI = {avg_soi:.4f}, Med SOI = {med_soi:.4f}')
        print(f"Subject {subject} (after calibration): Avg Cos = {avg_cos:.4f} , Med Cos = {med_cos:.4f}")
        with open(summary_file, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                subject,
                "after",
                f"{avg_sim:.4f}",
                f"{med_sim:.4f}",
                f"{avg_soi:.4f}",
                f"{med_soi:.4f}",
                f"{avg_cos:.4f}",
                f"{med_cos:.4f}"
            ])

    output_file = os.path.join(eval_save_folder, f'{identifier}_number.csv')
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write the header
        writer.writerow(['Fold', 'Epoch', 'Metric', 'Average', 'Median'])
        # Write the data
        for subject in crosssubj_sim:
            for epoch in crosssubj_sim[subject]:
                sim_avg = round(crosssubj_sim[subject][epoch]['avg'], 4)
                sim_med = round(crosssubj_sim[subject][epoch]['med'], 4)
                writer.writerow([subject, epoch, 'Similarity Score', sim_avg, sim_med])

                soi_avg = round(crosssubj_soi[subject][epoch]['avg'], 4)
                soi_med = round(crosssubj_soi[subject][epoch]['med'], 4)
                writer.writerow([subject, epoch, 'SOI', soi_avg, soi_med])

                cos_avg = round(crosssubj_cos[subject][epoch]['avg'], 4)
                cos_med = round(crosssubj_cos[subject][epoch]['med'], 4)
                writer.writerow([subject, epoch, 'Cosine Similarity', cos_avg, cos_med])
    print(f"\n . . . Results saved to {output_file} \n")  
    time_end = time.time()
    print('Total time cost', round((time_end - time_start)/60, 2), 'minutes')
