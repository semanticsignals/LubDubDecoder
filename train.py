import os
import csv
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
from plot_npy import plot_eval_results
from dataset import MultiSignalSegmentDataset, MultiSignalAugmentDataset
from utils import compute_similarity_score, compute_spectral_overlap_index, custom_collate_fn, collate_fn_processed, collate_fn_info

def evaluate_model(model, dataloader, criterion, device, save_folder, epoch):
    model.eval()
    total_loss = 0.0
    groundtruths = []
    predictions = []
    # os.makedirs(save_folder, exist_ok=True)
    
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

            if idx >= 0:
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
        # os.remove(input_file)
        # os.remove(groundtruth_file)
        # os.remove(prediction_file)

    return avg_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos

# Main function
if __name__ == "__main__":
    # Paths and parameters
    print('JOB STARTED\n')
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data", help='Path to the data folder')
    parser.add_argument('--config_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output", help='Path to the config folder')
    parser.add_argument('--label_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_cycle", help='Path to the label folder')
    parser.add_argument('--target_fs', type=int, default=500, help='Target sampling frequency')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate for the optimizer')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs for training')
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
    save_path = f"/ocean/projects/cis250008p/szhang22/lubdub/pth/{mode}/{signal_type}/{groups[0]}/{signal_type}_{identifier}_{groups[0]}"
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
        train_dataset = MultiSignalSegmentDataset(identifiers=identifiers, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder)
        eval_dataset = train_dataset
        # torch.save(dataset, processed_dataset_path)
        # print("Dataset saved.")
    # train_dataset = MultiSignalSegmentDataset(identifiers=identifier, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder)
    # eval_dataset = MultiSignalSegmentDataset(identifiers=identifier, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder)
    # dataset = MultiSignalSegmentDataset(identifiers=identifiers, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder)

    subjects = train_dataset.get_subjects()
    print(f"\nSubjects (type: {type(subjects)}): {len(subjects)} {subjects}")
    
    crosssubj_sim = {}
    crosssubj_soi = {}
    crosssubj_cos = {}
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
        
        # Training loop for this subject
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            for inearpcg_signal, target_signal, info in tqdm(train_dataloader, desc=f"Subject {subject}, Epoch {epoch + 1}/{num_epochs}"):
                # inearpcg_signal, target_signal = inearpcg_signal.to(device), scg_signal[:, :, 2].to(device)
                # inearpcg_signal, target_signal = inearpcg_signal.to(device), target_signal.to(device)
                inearpcg_signal, target_signal = inearpcg_signal.to(device), target_signal.to(device)
                # inearpcg_signal, target_signal = inearpcg_signal.to(device), bcg_signal[:, :, 0].to(device)
                # inearpcg_signal, target_signal = inearpcg_signal.to(device), scg_signal[:, :, 4].to(device)
                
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

            print(f"Subject {subject}, Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_dataloader):.4f}")
        
            # Evaluate the model periodically
            if (epoch + 1) % 2 == 0:
                os.makedirs(eval_save_folder, exist_ok=True)
                # os.makedirs(save_path, exist_ok=True)
                eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(model, eval_dataloader, criterion, device, eval_save_folder, epoch=epoch + 1)

                # Step the scheduler based on evaluation loss
                model_scheduler.step(eval_loss)

                # # Save the model periodically
                # if (epoch + 1) % 20 == 0:
                # model_save_path = os.path.join(save_path, f"model_subject_{subject}_epoch_{epoch + 1}.pth")
                # torch.save(model.state_dict(), model_save_path)
                # print(f"Models saved for subject {subject} at epoch {epoch + 1} \n")
                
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
        
        # 选取最大的key - med soi
        max_epoch = max(
            crosssubj_sim[subject],
            key=lambda epoch: crosssubj_soi[subject][epoch]['avg'] + crosssubj_sim[subject][epoch]['avg']
        )        
        corr_avg_sim = crosssubj_sim[subject][max_epoch]['avg']
        corr_med_sim= crosssubj_sim[subject][max_epoch]['med']
        corr_avg_soi = crosssubj_soi[subject][max_epoch]['avg']
        corr_med_soi = crosssubj_soi[subject][max_epoch]['med']
        corr_avg_cos = crosssubj_cos[subject][max_epoch]['avg']
        corr_med_cos = crosssubj_cos[subject][max_epoch]['med']
        # Print and save summary results for each subject
        print(f"Subject {subject}: Avg Sim = {corr_avg_sim:.4f} , Med Sim = {corr_med_sim:.4f} (Epoch {max_epoch}) ")
        print(f'Subject {subject}: Avg SOI = {corr_avg_soi:.4f}, Med SOI = {corr_med_soi:.4f} (Epoch {max_epoch})')
        print(f"Subject {subject}: Avg Cos = {corr_avg_cos:.4f} , Med Cos = {corr_med_cos:.4f} (Epoch {max_epoch})")

        # Write the same lines to a txt file in the directory
        summary_file = os.path.join(eval_save_folder, f"{identifier}_summary.txt")
        # os.makedirs(summary_file, exist_ok=True)
        with open(summary_file, "a") as f:
            f.write(f"Subject {subject}: Avg Sim = {corr_avg_sim:.4f} , Med Sim = {corr_med_sim:.4f} (Epoch {max_epoch}) \n")
            f.write(f'Subject {subject}: Avg SOI = {corr_avg_soi:.4f}, Med SOI = {corr_med_soi:.4f} (Epoch {max_epoch})\n')
            f.write(f"Subject {subject}: Avg Cos = {corr_avg_cos:.4f} , Med Cos = {corr_med_cos:.4f} (Epoch {max_epoch}) \n\n")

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
