import os
import pdb
import csv
import statistics
import pandas as pd
import numpy as np
import scipy.signal
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from sklearn.metrics.pairwise import cosine_similarity
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from model_orig import PCGtoSCG_Orig
from model_temp import PCGtoSCG_Temp
from plot_npy import plot_eval_results
from dataset import MultiSignalSegmentDataset
from utils import compute_similarity_score, SimilarityLoss, compute_spectral_overlap_index, custom_collate_fn, collate_fn_processed
from detect_ECG import detect

def evaluate_model(model, dataloader, criterion, device, save_folder, epoch):
    model.eval()
    total_loss = 0.0
    groundtruths = []
    predictions = []
    os.makedirs(save_folder, exist_ok=True)
    
    with torch.no_grad():
        # for idx, (inearpcg_signal, pcg_signal, scg_signal, gcg_signal, target_signal, bcg_signal) in enumerate(tqdm(dataloader, desc="Evaluating")):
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

            if idx==0:
                input_file = os.path.join(save_folder, f"input_{fold+1}_{epoch}_{idx}.npy")
                groundtruth_file = os.path.join(save_folder, f"groundtruth_{fold+1}_{epoch}_{idx}.npy")
                prediction_file = os.path.join(save_folder, f"prediction_{fold+1}_{epoch}_{idx}.npy")
                # Save to files
                np.save(input_file, inearpcg_signal.cpu().numpy())
                np.save(groundtruth_file, target_signal.cpu().numpy())
                np.save(prediction_file, outputs.squeeze(1).cpu().numpy())
                info_ls.append(info)

            # 只用有效的一小块进行评估
            # Compute SOI for each signal in the batch
            for gt, pred in zip(groundtruths, predictions):
                valuable_gt =  gt
                valuable_pred = pred
                soi = compute_spectral_overlap_index(valuable_gt.flatten(), valuable_pred.flatten())
                soi_ls.append(soi)

            for gt, pred in zip(groundtruths, predictions):
                valuable_gt =  gt
                valuable_pred = pred
                sim, _ = pearsonr(valuable_gt, valuable_pred)
                sim_ls.append(sim)
            
            for gt, pred in zip(groundtruths, predictions):
                valuable_gt = gt.reshape(1, -1)  # Reshape for sklearn's cosine_similarity
                valuable_pred = pred.reshape(1, -1)
                cosine_sim = cosine_similarity(valuable_gt, valuable_pred)[0][0]  # Compute cosine similarity
                cos_ls.append(cosine_sim)

            # plot_eval_results(eval_save_folder, fold+1, epoch, idx, similarity_score, idx_soi, loss, original_signal=inearpcg_signal.cpu().numpy(), save_plot=True)
        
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
    
    for idx in range(1):
        plot_eval_results(eval_save_folder, fold+1, epoch, idx, avg_sim, avg_soi, avg_loss, save_plot=True, info=info_ls[idx])
        
        input_file = os.path.join(save_folder, f"input_{fold+1}_{epoch}_{idx}.npy")
        groundtruth_file = os.path.join(save_folder, f"groundtruth_{fold+1}_{epoch}_{idx}.npy")
        prediction_file = os.path.join(save_folder, f"prediction_{fold+1}_{epoch}_{idx}.npy")
        os.remove(input_file)
        os.remove(groundtruth_file)
        os.remove(prediction_file)

    return avg_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos

# Main function
if __name__ == "__main__":
    # Paths and parameters
    data_folder = "/ocean/projects/cis250008p/szhang22/lubdub/data"
    config_folder = "/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output"
    label_folder = "/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_cycle"
    target_fs = 500
    segment_length = 3 * target_fs
    batch_size = 16
    learning_rate = 1e-4
    num_epochs = 40
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)
    # identifiers = ['YPQ']
    signal_type = 'gcg'
    groups = ['mic_wireless']
    identifiers = [
        'bert', 'david', 'lauraine', 'nicholas', 'saksham', 'xiwen', 'yuxing',
        'caroline', 'duc', 'lydia', 'paul', 'yibo', 'zhaofeng',
        'art', 'daniel', 'jiangyifei', 'qiushi', 'shivam', 'yiwen'
    ]
    identifier = ['nicholas']
    mode = 'within'
    # identifier = '7p_kfold'
    eval_save_folder = f"/ocean/projects/cis250008p/szhang22/lubdub/eval/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier[0]}_{groups[0]}"
    save_path = f"/ocean/projects/cis250008p/szhang22/lubdub/pth/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier[0]}_{groups[0]}"
    processed_dataset_path = "/ocean/projects/cis250008p/szhang22/lubdub/data/saved_dataset/KUANG.pt"
    print("Save path:", eval_save_folder)
    
    # Parameters for cross-validation
    k_folds = 5  # Number of folds
    
    # Set a random seed for reproducibility
    random_seed = 42
    generator = torch.Generator().manual_seed(random_seed)

    # Load dataset and split into train and evaluation sets
    if os.path.exists(processed_dataset_path):
        print("Loading processed dataset from file...")
        dataset = torch.load(processed_dataset_path)
    else:
        print("\nProcessing DATASET...")
        dataset = MultiSignalSegmentDataset(identifiers=identifier, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder)
        # print("Saving processed dataset to file...")
        # torch.save(dataset, processed_dataset_path)
        # print("Dataset saved.")
    
    kf = KFold(n_splits=k_folds, shuffle=True)
    dataset_indices = list(range(len(dataset)))
    
    crossfold_sim = {}
    crossfold_soi = {}
    crossfold_cos = {}
    # Cross-validation loop
    for fold, (train_indices, eval_indices) in enumerate(kf.split(dataset_indices)):
        print(f"\nStarting Fold {fold + 1}/{k_folds}")
        
        # Initialize models
        model = PCGtoSCG_Orig()
        model.to(device)
        
        # Loss and optimizers
        # criterion = SimilarityLoss()
        criterion = nn.MSELoss()
        model_optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
        
        # Initialize the learning rate scheduler
        model_scheduler = ReduceLROnPlateau(model_optimizer, mode='min', factor=0.5, patience=5, verbose=True)

        # Create train and evaluation datasets for this fold
        train_subset = torch.utils.data.Subset(dataset, train_indices)
        eval_subset = torch.utils.data.Subset(dataset, eval_indices)
        
        train_dataloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_processed)
        eval_dataloader = DataLoader(eval_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_processed)
        
        # Training loop for this fold
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            # for inearpcg_signal, pcg_signal, scg_signal, gcg_signal, target_signal, bcg_signal in tqdm(train_dataloader, desc=f"Fold {fold + 1}, Epoch {epoch + 1}/{num_epochs}"):
            for inearpcg_signal, target_signal, info in tqdm(train_dataloader, desc=f"Fold {fold + 1}, Epoch {epoch + 1}/{num_epochs}"):

                inearpcg_signal, target_signal = inearpcg_signal.to(device), target_signal.to(device)
                                
                # Forward pass through main model
                model_optimizer.zero_grad()
                outputs = model(inearpcg_signal.unsqueeze(1))

                if outputs.size(2) > target_signal.size(1):
                    outputs = outputs[:, :, :target_signal.size(1)]
                elif outputs.size(2) < target_signal.size(1):
                    target_signal = target_signal[:, :outputs.size(2)]

                # Calculate loss based on final task performance
                reconstruction_loss = criterion(outputs.squeeze(1), target_signal)
                loss = reconstruction_loss 

                # Backward pass and optimization
                loss.backward()
                model_optimizer.step()

                running_loss += loss.item()

            print(f"Fold {fold + 1}, Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_dataloader):.4f}")

            # Evaluate the model periodically
            if (epoch + 1) % 5 == 0:
                os.makedirs(eval_save_folder, exist_ok=True)
                # os.makedirs (save_path, exist_ok=True)
                eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(model, eval_dataloader, criterion, device, eval_save_folder, epoch=epoch + 1)

                # Step the scheduler based on evaluation loss
                model_scheduler.step(eval_loss)

                # # Save the model periodically
                # if (epoch + 1) % 20 == 0:
                # model_save_path = os.path.join(save_path, f"model_fold_{fold + 1}_epoch_{epoch + 1}.pth")
                # torch.save(model.state_dict(), model_save_path)
                # print(f"Models saved for Fold {fold + 1} at epoch {epoch + 1} \n")

                # Update crossfold dictionaries to include 'avg' and 'med' levels
                if str(fold+1) not in crossfold_sim:
                    crossfold_sim[str(fold+1)] = {}
                if str(epoch+1) not in crossfold_sim[str(fold+1)]:
                    crossfold_sim[str(fold+1)][str(epoch+1)] = {'avg': round(avg_sim, 4), 'med': round(med_sim, 4)}

                if str(fold+1) not in crossfold_soi:
                    crossfold_soi[str(fold+1)] = {}
                if str(epoch+1) not in crossfold_soi[str(fold+1)]:
                    crossfold_soi[str(fold+1)][str(epoch+1)] = {'avg': round(avg_soi, 4), 'med': round(med_soi, 4)}

                if str(fold+1) not in crossfold_cos:
                    crossfold_cos[str(fold+1)] = {}
                if str(epoch+1) not in crossfold_cos[str(fold+1)]:
                    crossfold_cos[str(fold+1)][str(epoch+1)] = {'avg': round(avg_cos, 4), 'med': round(med_cos, 4)}

    output_file = os.path.join(eval_save_folder, f'{identifier}_number.csv')
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write the header
        writer.writerow(['Fold', 'Epoch', 'Metric', 'Average', 'Median'])
        # Write the data
        for fold in crossfold_sim:
            for epoch in crossfold_sim[fold]:
                sim_avg = round(crossfold_sim[fold][epoch]['avg'], 4)
                sim_med = round(crossfold_sim[fold][epoch]['med'], 4)
                writer.writerow([fold, epoch, 'Similarity Score', sim_avg, sim_med])

                soi_avg = round(crossfold_soi[fold][epoch]['avg'], 4)
                soi_med = round(crossfold_soi[fold][epoch]['med'], 4)
                writer.writerow([fold, epoch, 'SOI', soi_avg, soi_med])

                cos_avg = round(crossfold_cos[fold][epoch]['avg'], 4)
                cos_med = round(crossfold_cos[fold][epoch]['med'], 4)
                writer.writerow([fold, epoch, 'Cosine Similarity', cos_avg, cos_med])
    print(f"\n . . . Results saved to {output_file} \n")  
    
    total_avg_sim = 0
    total_med_sim = 0
    total_avg_soi = 0
    total_med_soi = 0
    total_avg_cos = 0
    total_med_cos = 0

    for fold in crossfold_sim:
        # Find the epoch with the highest median similarity score in the current fold
        max_epoch = max(crossfold_sim[fold], key=lambda epoch: crossfold_soi[fold][epoch]['med'])
        
        max_med_sim = crossfold_sim[fold][max_epoch]['med']
        corr_avg_sim = crossfold_sim[fold][max_epoch]['avg']
        corr_avg_soi = crossfold_soi[fold][max_epoch]['avg']
        corr_med_soi = crossfold_soi[fold][max_epoch]['med']
        corr_avg_cos = crossfold_cos[fold][max_epoch]['avg']
        corr_med_cos = crossfold_cos[fold][max_epoch]['med']

        # Add the metrics to the totals
        total_avg_sim += corr_avg_sim
        total_med_sim += max_med_sim
        total_avg_soi += corr_avg_soi
        total_med_soi += corr_med_soi
        total_avg_cos += corr_avg_cos
        total_med_cos += corr_med_cos

        # Print the fold-specific results
        print(f"Fold {fold}: Med Sim = {max_med_sim}, Avg Sim = {corr_avg_sim} ; Avg SOI = {corr_avg_soi}, Med SOI = {corr_med_soi} ; Avg COS = {corr_avg_cos}, Med COS = {corr_med_cos}")

    # Calculate the averages across all folds
    average_avg_sim = total_avg_sim / k_folds
    average_med_sim = total_med_sim / k_folds
    average_avg_soi = total_avg_soi / k_folds
    average_med_soi = total_med_soi / k_folds
    average_avg_cos = total_avg_cos / k_folds
    average_med_cos = total_med_cos / k_folds

    # Print the averages
    print(f"Average of Avg Similarity Score across all folds: {average_avg_sim:.4f}")
    print(f"Average of Med Similarity Score across all folds: {average_med_sim:.4f}")
    print(f"Average of Avg SOI across all folds: {average_avg_soi:.4f}")
    print(f"Average of Med SOI across all folds: {average_med_soi:.4f}")
    print(f"Average of Avg COS across all folds: {average_avg_cos:.4f}")
    print(f"Average of Med COS across all folds: {average_med_cos:.4f}")