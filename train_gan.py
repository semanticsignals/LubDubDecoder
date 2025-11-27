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

from model_gan import CycleGAN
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
            
            # Use the forward cycle for evaluation
            outputs = model.Gi(inearpcg_signal.unsqueeze(1))
            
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
            st_value = 0
            ed_value = 400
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
    print(f"Average Cosine Similarity: {avg_cos:.4f}, Median Cosine Similarity: {avg_cos:.4f}")
    
    avg_loss = total_loss / len(dataloader)
    print(f"Evaluation Loss: {avg_loss:.4f}")

    # plot_eval_results(eval_save_folder, subject, epoch, 0, med_sim, med_soi, avg_loss, save_plot=True, info=info_ls[0])
    for idx in range(1):
        plot_eval_results(save_folder, subject, epoch, idx, avg_sim, avg_soi, avg_loss, save_plot=True, info=info_ls[idx])
        input_file = os.path.join(save_folder, f"input_{subject}_{epoch}_{idx}.npy")
        groundtruth_file = os.path.join(save_folder, f"groundtruth_{subject}_{epoch}_{idx}.npy")
        prediction_file = os.path.join(save_folder, f"prediction_{subject}_{epoch}_{idx}.npy")
        os.remove(input_file)
        os.remove(groundtruth_file)
        os.remove(prediction_file)

    return avg_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos

def compute_cyclegan_losses(model, inearpcg, scg, adversarial_criterion, reconstruction_criterion, 
                           alpha=1.0, beta=1.0, lambda_cyclic=10.0):
    """
    Compute all CycleGAN losses including:
    - Adversarial losses for time domain (alpha)
    - Adversarial losses for frequency domain (beta) 
    - Cyclic consistency loss (lambda_cyclic)
    """
    
    # Forward pass through generators
    cycle_outputs = model(inearpcg, scg)
    fake_scg = cycle_outputs['fake_scg']
    reconstructed_inear = cycle_outputs['reconstructed_inear']
    fake_inear = cycle_outputs['fake_inear']
    reconstructed_scg = cycle_outputs['reconstructed_scg']
    
    # Get spectrograms for frequency domain discrimination
    spec_inear, spec_scg = model.get_spectrograms(inearpcg, scg)
    spec_fake_inear, spec_fake_scg = model.get_spectrograms(fake_inear, fake_scg)
    
    # Time domain adversarial losses
    # Dt_I: discriminate real vs fake in-ear PCG
    real_dt_i = model.Dt_I(inearpcg)
    fake_dt_i = model.Dt_I(fake_inear.detach())
    
    # Dt_S: discriminate real vs fake SCG
    real_dt_s = model.Dt_S(scg)
    fake_dt_s = model.Dt_S(fake_scg.detach())
    
    # Frequency domain adversarial losses
    # Df_I: discriminate real vs fake in-ear PCG spectrograms
    real_df_i = model.Df_I(spec_inear)
    fake_df_i = model.Df_I(spec_fake_inear.detach())
    
    # Df_S: discriminate real vs fake SCG spectrograms
    real_df_s = model.Df_S(spec_scg)
    fake_df_s = model.Df_S(spec_fake_scg.detach())
    
    # Labels for adversarial training
    real_labels = torch.ones_like(real_dt_i)
    fake_labels = torch.zeros_like(fake_dt_i)
    
    # Adversarial losses for discriminators
    loss_Dt_I = (adversarial_criterion(real_dt_i, real_labels) + 
                  adversarial_criterion(fake_dt_i, fake_labels)) / 2
    loss_Dt_S = (adversarial_criterion(real_dt_s, real_labels) + 
                  adversarial_criterion(fake_dt_s, fake_labels)) / 2
    
    loss_Df_I = (adversarial_criterion(real_df_i, real_labels) + 
                  adversarial_criterion(fake_df_i, fake_labels)) / 2
    loss_Df_S = (adversarial_criterion(real_df_s, real_labels) + 
                  adversarial_criterion(fake_df_s, fake_labels)) / 2
    
    # Total discriminator loss
    loss_D = alpha * (loss_Dt_I + loss_Dt_S) + beta * (loss_Df_I + loss_Df_S)
    
    # Generator adversarial losses
    # For Gi (I -> S)
    fake_scg_dt = model.Dt_S(fake_scg)
    fake_scg_df = model.Df_S(spec_fake_scg)
    loss_adv_Gi = alpha * adversarial_criterion(fake_scg_dt, real_labels) + \
                   beta * adversarial_criterion(fake_scg_df, real_labels)
    
    # For Gs (S -> I)
    fake_inear_dt = model.Dt_I(fake_inear)
    fake_inear_df = model.Df_I(spec_fake_inear)
    loss_adv_Gs = alpha * adversarial_criterion(fake_inear_dt, real_labels) + \
                   beta * adversarial_criterion(fake_inear_df, real_labels)
    
    # Cyclic consistency losses
    loss_cyclic_I = reconstruction_criterion(reconstructed_inear, inearpcg)
    loss_cyclic_S = reconstruction_criterion(reconstructed_scg, scg)
    loss_cyclic = lambda_cyclic * (loss_cyclic_I + loss_cyclic_S)
    
    # Total generator loss
    loss_G = loss_adv_Gi + loss_adv_Gs + loss_cyclic
    
    return {
        'loss_G': loss_G,
        'loss_D': loss_D,
        'loss_adv_Gi': loss_adv_Gi,
        'loss_adv_Gs': loss_adv_Gs,
        'loss_cyclic': loss_cyclic,
        'loss_Dt_I': loss_Dt_I,
        'loss_Dt_S': loss_Dt_S,
        'loss_Df_I': loss_Df_I,
        'loss_Df_S': loss_Df_S
    }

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
    parser.add_argument('--alpha', type=float, default=1.0, help='Weight for time domain adversarial loss')
    parser.add_argument('--beta', type=float, default=1.0, help='Weight for frequency domain adversarial loss')
    parser.add_argument('--lambda_cyclic', type=float, default=10.0, help='Weight for cyclic consistency loss')
    args = parser.parse_args()

    data_folder = args.data_folder
    config_folder = args.config_folder
    label_folder = args.label_folder
    target_fs = args.target_fs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    num_epochs = args.num_epochs
    alpha = args.alpha
    beta = args.beta
    lambda_cyclic = args.lambda_cyclic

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
        train_dataset = MultiSignalAugmentDataset(identifiers=identifiers, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder)
        eval_dataset = MultiSignalSegmentDataset(identifiers=identifiers, groups=groups, signal_type=signal_type, data_path=data_folder, config_path=config_folder, label_path=label_folder)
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
        
        # Initialize CycleGAN model
        model = CycleGAN().to(device)
        
        # Loss functions
        reconstruction_criterion = nn.L1Loss()  # L1 loss for cyclic consistency
        adversarial_criterion = nn.BCEWithLogitsLoss()
        
        # Optimizers for generators and discriminators
        optimizer_G = optim.Adam([
            {'params': model.Gi.parameters()},
            {'params': model.Gs.parameters()}
        ], lr=learning_rate, betas=(0.5, 0.999))
        
        optimizer_D = optim.Adam([
            {'params': model.Dt_I.parameters()},
            {'params': model.Dt_S.parameters()},
            {'params': model.Df_I.parameters()},
            {'params': model.Df_S.parameters()}
        ], lr=learning_rate, betas=(0.5, 0.999))
        
        # Scheduler for generator
        scheduler_G = ReduceLROnPlateau(optimizer_G, mode='min', factor=0.5, patience=5, verbose=True)
        
        # Split data
        train_data = train_dataset.get_data_except_subject(subject)
        eval_data = eval_dataset.get_data_for_subject(subject)
        
        train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_info)
        eval_dataloader = DataLoader(eval_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_info)
        
        # Training loop for this subject
        for epoch in range(num_epochs):
            model.train()
            running_loss_G = 0.0
            running_loss_D = 0.0
            running_adv_Gi = 0.0
            running_adv_Gs = 0.0
            running_cyclic = 0.0
            running_Dt_I = 0.0
            running_Dt_S = 0.0
            running_Df_I = 0.0
            running_Df_S = 0.0
            n_batches = 0
            
            for inearpcg_signal, target_signal, info in tqdm(train_dataloader, desc=f"Subject {subject}, Epoch {epoch + 1}/{num_epochs}"):
                inearpcg_signal, target_signal = inearpcg_signal.to(device), target_signal.to(device)
                
                # Prepare inputs for CycleGAN (both directions)
                inear_pcg = inearpcg_signal.unsqueeze(1)  # (B, 1, L)
                scg = target_signal.unsqueeze(1)  # (B, 1, L)
                
                # --- Train Discriminators ---
                optimizer_D.zero_grad()
                
                # Compute discriminator losses
                with torch.no_grad():
                    cycle_outputs = model(inear_pcg, scg)
                    fake_scg = cycle_outputs['fake_scg']
                    fake_inear = cycle_outputs['fake_inear']
                
                # Get spectrograms
                spec_inear, spec_scg = model.get_spectrograms(inear_pcg, scg)
                spec_fake_inear, spec_fake_scg = model.get_spectrograms(fake_inear, fake_scg)
                
                # Time domain discrimination
                real_dt_i = model.Dt_I(inear_pcg)
                fake_dt_i = model.Dt_I(fake_inear.detach())
                real_dt_s = model.Dt_S(scg)
                fake_dt_s = model.Dt_S(fake_scg.detach())
                
                # Frequency domain discrimination
                real_df_i = model.Df_I(spec_inear)
                fake_df_i = model.Df_I(spec_fake_inear.detach())
                real_df_s = model.Df_S(spec_scg)
                fake_df_s = model.Df_S(spec_fake_scg.detach())
                
                # Labels
                real_labels = torch.ones_like(real_dt_i)
                fake_labels = torch.zeros_like(fake_dt_i)
                
                # Discriminator losses
                loss_Dt_I = (adversarial_criterion(real_dt_i, real_labels) + 
                             adversarial_criterion(fake_dt_i, fake_labels)) / 2
                loss_Dt_S = (adversarial_criterion(real_dt_s, real_labels) + 
                             adversarial_criterion(fake_dt_s, fake_labels)) / 2
                loss_Df_I = (adversarial_criterion(real_df_i, real_labels) + 
                             adversarial_criterion(fake_df_i, fake_labels)) / 2
                loss_Df_S = (adversarial_criterion(real_df_s, real_labels) + 
                             adversarial_criterion(fake_df_s, fake_labels)) / 2
                
                # Total discriminator loss
                loss_D = alpha * (loss_Dt_I + loss_Dt_S) + beta * (loss_Df_I + loss_Df_S)
                loss_D.backward()
                optimizer_D.step()
                
                # --- Train Generators ---
                optimizer_G.zero_grad()
                
                # Compute all generator losses
                losses = compute_cyclegan_losses(
                    model, inear_pcg, scg, adversarial_criterion, reconstruction_criterion,
                    alpha, beta, lambda_cyclic
                )
                
                losses['loss_G'].backward()
                optimizer_G.step()
                
                # Update running losses
                running_loss_G += losses['loss_G'].item()
                running_loss_D += losses['loss_D'].item()
                running_adv_Gi += losses['loss_adv_Gi'].item()
                running_adv_Gs += losses['loss_adv_Gs'].item()
                running_cyclic += losses['loss_cyclic'].item()
                running_Dt_I += losses['loss_Dt_I'].item()
                running_Dt_S += losses['loss_Dt_S'].item()
                running_Df_I += losses['loss_Df_I'].item()
                running_Df_S += losses['loss_Df_S'].item()
                n_batches += 1

            # Calculate average losses
            avg_loss_G = running_loss_G / n_batches
            avg_loss_D = running_loss_D / n_batches
            avg_adv_Gi = running_adv_Gi / n_batches
            avg_adv_Gs = running_adv_Gs / n_batches
            avg_cyclic = running_cyclic / n_batches
            avg_Dt_I = running_Dt_I / n_batches
            avg_Dt_S = running_Dt_S / n_batches
            avg_Df_I = running_Df_I / n_batches
            avg_Df_S = running_Df_S / n_batches

            print(f"Subject {subject}, Epoch [{epoch + 1}/{num_epochs}]")
            print(f"  Gen Loss: {avg_loss_G:.4f} (Adv Gi: {avg_adv_Gi:.4f}, Adv Gs: {avg_adv_Gs:.4f}, Cyclic: {avg_cyclic:.4f})")
            print(f"  Disc Loss: {avg_loss_D:.4f} (Dt_I: {avg_Dt_I:.4f}, Dt_S: {avg_Dt_S:.4f}, Df_I: {avg_Df_I:.4f}, Df_S: {avg_Df_S:.4f})")

            # Optionally, save to a log file for later analysis
            log_file = os.path.join(eval_save_folder, f"{identifier}_cyclegan_loss_log.txt")
            with open(log_file, "a") as flog:
                flog.write(f"Subject {subject}, Epoch {epoch + 1}\n")
                flog.write(f"  Gen Loss: {avg_loss_G:.4f}, Adv Gi: {avg_adv_Gi:.4f}, Adv Gs: {avg_adv_Gs:.4f}, Cyclic: {avg_cyclic:.4f}\n")
                flog.write(f"  Disc Loss: {avg_loss_D:.4f}, Dt_I: {avg_Dt_I:.4f}, Dt_S: {avg_Dt_S:.4f}, Df_I: {avg_Df_I:.4f}, Df_S: {avg_Df_S:.4f}\n\n")
        
            # Evaluate the model periodically
            if (epoch + 1) % 5 == 0:
                os.makedirs(eval_save_folder, exist_ok=True)
                eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(model, eval_dataloader, reconstruction_criterion, device, eval_save_folder, epoch=epoch + 1)

                # Step the generator scheduler based on evaluation loss
                scheduler_G.step(eval_loss)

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
