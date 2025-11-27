import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import csv
import pandas as pd
import numpy as np
import scipy.signal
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
from dataset import PCGSCGDataset, InEarPCGSCGDataset
from utils import compute_similarity_score, compute_spectral_overlap_index, collate_fn_physionet
from detect_ECG import detect

def evaluate_model(model, dataloader, criterion, device, save_folder, epoch):
    model.eval()
    total_loss = 0.0
    groundtruths = []
    predictions = []
    total_similarity_score = 0.0
    total_soi = 0.0  # Initialize total SOI

    os.makedirs(save_folder, exist_ok=True)
    
    with torch.no_grad():
        for idx, (inearpcg_signal, scg_signal, ecg_signal, info) in enumerate(tqdm(dataloader, desc="Evaluating")):
            groundtruths = []
            predictions = []

            inearpcg_signal, target_signal = inearpcg_signal.to(device), ecg_signal.to(device)
            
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
                np.save(os.path.join(save_folder, f"input_{fold+1}_{epoch}_{idx}.npy"), inearpcg_signal.cpu().numpy())
                np.save(os.path.join(save_folder, f"groundtruth_{fold+1}_{epoch}_{idx}.npy"), target_signal.cpu().numpy())
                np.save(os.path.join(save_folder, f"prediction_{fold+1}_{epoch}_{idx}.npy"), outputs.squeeze(1).cpu().numpy())
                info_0 = info
                if idx==0: original_signal_6 = inearpcg_signal.cpu().numpy()

            # Compute SOI for each signal in the batch
            idx_soi = 0
            for gt, pred in zip(groundtruths, predictions):
                soi = compute_spectral_overlap_index(gt.flatten(), pred.flatten())
                idx_soi += soi
                total_soi += soi

            # # -----SIMILARITY SCORE-----
            # groundtruths = np.concatenate(groundtruths, axis=0)  # Combine all batches
            # predictions = np.concatenate(predictions, axis=0)  # Combine all batches

            similarity_score = compute_similarity_score(groundtruths, predictions)
            total_similarity_score += similarity_score
            # print(f"Similarity Score (Pearson Correlation): {similarity_score:.4f}")
            
            # plot_eval_results(eval_save_folder, fold+1, epoch, idx, similarity_score, idx_soi, loss, original_signal=inearpcg_signal.cpu().numpy(), save_plot=True)
        
    avg_similarity_score = total_similarity_score / len(dataloader)
    print("Average Similarity Score:", avg_similarity_score)

    avg_soi = total_soi / ((len(dataloader)-1) * dataloader.batch_size + target_signal.shape[0])
    print(f"Average Spectral Overlap Index (SOI): {avg_soi:.4f}")
    
    avg_loss = total_loss / len(dataloader)
    print(f"Evaluation Loss: {avg_loss:.4f}")
    
    plot_eval_results(eval_save_folder, fold+1, epoch, 0, avg_similarity_score, avg_soi, avg_loss, save_plot=True, info=None)

    return avg_loss, avg_similarity_score, avg_soi

# Main function
if __name__ == "__main__":
    # Paths and parameters
    data_folder = "physionet.org/files/senssmarttech/1.0.0/CSV"
    
    target_fs = 1000
    segment_length = 3 * target_fs
    batch_size = 16
    learning_rate = 1e-4
    num_epochs = 30
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
    print(device)
    # print(f"Using GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    
    eval_save_folder = "physionet_eval/ECG/temp_3s"
    save_path = "physionet_pth/ECG/temp_3s"
    os.makedirs(eval_save_folder, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)
    print("Save path:", save_path)
    
    # Parameters for cross-validation
    k_folds = 5  # Number of folds
    
    # Set a random seed for reproducibility
    random_seed = 42
    generator = torch.Generator().manual_seed(random_seed)

    dataset = PCGSCGDataset(data_folder, segment_length=segment_length)
    
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_seed)
    dataset_indices = list(range(len(dataset)))
    
    # Cross-validation loop
    for fold, (train_indices, eval_indices) in enumerate(kf.split(dataset_indices)):
        print(f"Starting Fold {fold + 1}/{k_folds}")
        
        # Initialize models
        model = PCGtoSCG_Temp()
        model.to(device)
        
        # Loss and optimizers
        criterion = nn.MSELoss()
        model_optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
        
        # Initialize the learning rate scheduler
        model_scheduler = ReduceLROnPlateau(model_optimizer, mode='min', factor=0.5, patience=5, verbose=True)

        # Create train and evaluation datasets for this fold
        train_subset = torch.utils.data.Subset(dataset, train_indices)
        eval_subset = torch.utils.data.Subset(dataset, eval_indices)
        
        train_dataloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_physionet)
        eval_dataloader = DataLoader(eval_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_physionet)
        
        # Training loop for this fold
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            for inearpcg_signal, scg_signal, ecg_signal, info in tqdm(train_dataloader, desc=f"Fold {fold + 1}, Epoch {epoch + 1}/{num_epochs}"):
                inearpcg_signal, target_signal = inearpcg_signal.to(device), ecg_signal.to(device)
                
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
                eval_loss, _, _ = evaluate_model(model, eval_dataloader, criterion, device, eval_save_folder, epoch=epoch + 1)

                # Step the scheduler based on evaluation loss
                model_scheduler.step(eval_loss)

                # Save the model periodically
                # if (epoch + 1) % 20 == 0:
                #     model_save_path = os.path.join(save_path, f"model_fold_{fold + 1}_epoch_{epoch + 1}.pth")
                #     torch.save(model.state_dict(), model_save_path)
                #     print(f"Models saved for Fold {fold + 1} at epoch {epoch + 1} \n")

        # Evaluate the model for this fold
        # print(f"Evaluating Fold {fold + 1}")
        # evaluate_model(model, eval_dataloader, criterion, device, eval_save_folder, epoch=num_epochs)