import os
import json
import csv
import random
import argparse
import statistics
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile
from scipy.signal import resample, find_peaks
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity

from model_orig import PCGtoSCG_Orig
from plot_npy import plot_eval_results
from utils import compute_spectral_overlap_index

def bandpass_filter(data, low_freq, high_freq, fs, order=4):
    """Apply bandpass filter to the signal"""
    nyquist = 0.5 * fs
    low = low_freq / nyquist
    high = high_freq / nyquist
    b, a = signal.butter(order, [low, high], btype='band')
    filtered_data = signal.filtfilt(b, a, data)
    return filtered_data

def normalize(data):
    """Normalize the signal to zero mean and unit variance"""
    return (data - np.mean(data)) / np.std(data)

def automatic_labeling(scg, fs, min_distance=0.6, threshold=0.5):
    """Automatic peak detection for segmentation"""
    distance_samples = int(min_distance * fs)
    peaks, _ = find_peaks(scg, distance=distance_samples, height=threshold)
    return peaks

class RemountDataset(Dataset):
    def __init__(self, data_folder, numbers=None, excluded_numbers=None, signal_type='scg', target_fs=500, cutoff=20):
        """
        Dataset for remount data processing with automatic peak-based segmentation
        
        Args:
            data_folder: Path to the folder containing data files
            numbers: List of numbers to include (for specific subjects)
            excluded_numbers: List of numbers to exclude (for LOSO training)
            target_signal: Type of target signal ('scg' or 'gcg')
            target_fs: Target sampling frequency (default: 500 Hz)
        """
        self.data_folder = data_folder
        self.signal_type = signal_type
        self.target_fs = target_fs
        self.cutoff = cutoff

        # Determine which numbers to process
        all_numbers = ['1589', '1941', '2512', '3969', '5499', '7278', '9125']
        
        if numbers is not None:
            self.numbers = numbers
        elif excluded_numbers is not None:
            self.numbers = [num for num in all_numbers if num not in excluded_numbers]
        else:
            self.numbers = all_numbers
        
        # Load cutoff information
        cutoff_path = os.path.join(data_folder, 'cutoff.json')
        with open(cutoff_path, 'r') as f:
            self.cutoff_info = json.load(f)
        
        # Process all data and create segments
        self.segments = []
        self._process_data()
    
    def _process_data(self):
        """Process all data files and create peak-based segments"""
        duration = 80  # seconds
        
        for number in self.numbers:
            print(f"Processing data for number: {number}")
            
            # Initialize containers for this number
            target_signal = None
            iem_signal = None

            # Process target signal based on signal_type
            if self.signal_type == 'scg':
                # Process SCG signal (accelerometer Z-axis)
                acc_files = [f for f in os.listdir(self.data_folder) if f.endswith(f'{number}-acc.txt')]
                if acc_files:
                    acc_data = np.loadtxt(os.path.join(self.data_folder, acc_files[0]), delimiter=',')
                    scg_raw = acc_data[:, 3]  # Z axis for SCG
                    fs_original = len(scg_raw) / duration
                    
                    # Resample to target frequency
                    num_samples = int(len(scg_raw) * self.target_fs / fs_original)
                    scg_resampled = resample(scg_raw, num_samples)
                    
                    # Apply filters and normalization
                    scg_filtered = bandpass_filter(scg_resampled, 5, 45, self.target_fs)
                    target_signal = normalize(scg_filtered)
                    # breakpoint()
                else:
                    print(f"No accelerometer file found for number {number}, skipping...")
                    continue
            
            elif self.signal_type == 'gcg':
                # Process GCG signal (gyroscope Y-axis)
                # breakpoint()
                gyro_files = [f for f in os.listdir(self.data_folder) if f.endswith(f'{number}-gyro.txt')]
                if gyro_files:
                    gyro_data = np.loadtxt(os.path.join(self.data_folder, gyro_files[0]), delimiter=',')
                    gcg_raw = gyro_data[:, 2]  # Y axis for GCG
                    fs_original = len(gcg_raw) / duration
                    
                    # Resample to target frequency
                    num_samples = int(len(gcg_raw) * self.target_fs / fs_original)
                    gcg_resampled = resample(gcg_raw, num_samples)
                    
                    # Apply filters and normalization
                    gcg_filtered = bandpass_filter(gcg_resampled, 5, 45, self.target_fs)
                    target_signal = normalize(gcg_filtered)
                else:
                    print(f"No gyroscope file found for number {number}, skipping...")
                    continue
            
            # Process IEM signal (wav file)
            # breakpoint()
            wav_files = [f for f in os.listdir(self.data_folder) if f.startswith(f'sqear{number}') and f.endswith('.wav')]
            if wav_files:
                wav_path = os.path.join(self.data_folder, wav_files[0])
                if not os.path.exists(wav_path):
                    print(f"WAV file not found for number {number}, skipping...")
                    continue
                fs_orig, audio_data = wavfile.read(wav_path)
                
                # Use second channel if stereo
                if audio_data.ndim > 1:
                    iem_raw = audio_data[:, 1]
                else:
                    iem_raw = audio_data
                
                # Resample to target frequency
                num_samples = int(len(iem_raw) * self.target_fs / fs_orig)
                iem_resampled = resample(iem_raw, num_samples)
                
                # Apply filters and normalization
                iem_signal = bandpass_filter(iem_resampled, 5, 45, self.target_fs)
            else:
                print(f"No WAV file found for number {number}, skipping...")
                continue
            
            # Apply cutoffs and create segments if both signals are available
            # breakpoint()
            if target_signal is not None and iem_signal is not None:
                # First cutoff: remove first 20 seconds
                cutoff_samples = int(self.cutoff * self.target_fs)
                target_signal = target_signal[cutoff_samples:]
                iem_signal = iem_signal[cutoff_samples:]
                
                # Second cutoff: use cutoff.json information
                if number in self.cutoff_info:
                    cutoff_samples_json = int(self.cutoff_info[number])
                    # Apply second cutoff to target signal only
                    target_signal = target_signal[cutoff_samples_json:]
                    
                # Align lengths
                min_length = min(len(target_signal), len(iem_signal))
                target_signal = target_signal[:min_length]
                iem_signal = iem_signal[:min_length]
                target_signal = normalize(target_signal)
                iem_signal = normalize(iem_signal)
                # breakpoint()
                    
                # Create CSV-based segments using fiducial points
                self._create_csv_segments(target_signal, iem_signal, number)

    def _create_csv_segments(self, target_signal, iem_signal, number):
        """Create segments based on CSV fiducial points (AO peaks)"""
        # Find the corresponding CSV file
        # breakpoint()
        csv_files = [f for f in os.listdir(self.data_folder) if f.endswith(f'{number}_{self.signal_type}_fiducial.csv')]
        
        if not csv_files:
            print(f"No fiducial CSV file found for number {number}, skipping...")
            return
        
        csv_path = os.path.join(self.data_folder, csv_files[0])
        
        try:
            # Read the CSV file
            import pandas as pd
            df = pd.read_csv(csv_path)
            
            if 'AO' not in df.columns:
                print(f"No 'AO' column found in {csv_files[0]}, skipping...")
                return
            
            # Get AO peak indices
            ao_peaks = df['AO'].dropna().astype(int).tolist()
            print(f"Found {len(ao_peaks)} AO peaks in CSV for subject {number}")
            
            # Create segments around each AO peak
            before_samples = 100
            after_samples = 300
            min_length = min(len(target_signal), len(iem_signal))
            
            for ao_peak_idx in ao_peaks:
                # Define target signal segment range
                target_start_idx = ao_peak_idx - before_samples
                target_end_idx = ao_peak_idx + after_samples
                
                # Check if target segment is within bounds
                if target_start_idx >= 0 and target_end_idx < min_length:
                    target_segment = target_signal[target_start_idx:target_end_idx]
                    
                    # Find max value in IEM signal within the same range as potential IEM peak
                    iem_search_range = iem_signal[target_start_idx:target_end_idx]
                    relative_iem_peak_idx = np.argmax(iem_search_range)
                    iem_peak_idx = target_start_idx + relative_iem_peak_idx
                    
                    # Create IEM segment around the found peak (100 before, 300 after)
                    iem_start_idx = iem_peak_idx - before_samples
                    iem_end_idx = iem_peak_idx + after_samples
                    
                    # Check if IEM segment is within bounds
                    if iem_start_idx >= 0 and iem_end_idx < min_length:
                        iem_segment = iem_signal[iem_start_idx:iem_end_idx]
                        
                        # Add the paired segment
                        self.segments.append({
                            'input': iem_segment,
                            'target': target_segment,
                            'number': number,
                            'target_peak_idx': ao_peak_idx,
                            'iem_peak_idx': iem_peak_idx,
                            'target_start_idx': target_start_idx,
                            'iem_start_idx': iem_start_idx,
                            'overlap_ratio': 1.0  # Perfect alignment by design
                        })
            
            print(f"Successfully created {len([s for s in self.segments if s['number'] == number])} segments for subject {number}")
            
        except Exception as e:
            print(f"Error reading CSV file {csv_files[0]}: {e}")
            return

    def get_subject_data(self, subject_number):
        """Get all segments for a specific subject"""
        return [seg for seg in self.segments if seg['number'] == subject_number]
    
    def get_excluding_subject(self, excluded_subject):
        """Get all segments excluding a specific subject"""
        return [seg for seg in self.segments if seg['number'] != excluded_subject]
    
    def __len__(self):
        return len(self.segments)
    
    def __getitem__(self, idx):
        segment = self.segments[idx]
        
        input_signal = torch.FloatTensor(segment['input'])
        target_signal = torch.FloatTensor(segment['target'])
        
        # Return input, target, and metadata
        metadata = {
            'number': segment['number'],
            'target_peak_idx': segment['target_peak_idx'],
            'iem_peak_idx': segment['iem_peak_idx'],
            'target_start_idx': segment['target_start_idx'],
            'iem_start_idx': segment['iem_start_idx'],
            'overlap_ratio': segment['overlap_ratio']
        }
        
        return input_signal, target_signal, metadata

def collate_fn_remount(batch):
    """Custom collate function for remount dataset"""
    inputs, targets, metadata = zip(*batch)
    
    inputs = torch.stack(inputs)
    targets = torch.stack(targets)
    
    return inputs, targets, metadata

def evaluate_model(model, dataloader, criterion, device, save_folder, epoch, subject):
    """Evaluation function for the model"""
    model.eval()
    total_loss = 0.0
    os.makedirs(save_folder, exist_ok=True)
    
    with torch.no_grad():
        info_ls = []
        soi_ls = []
        sim_ls = []
        cos_ls = []
        
        for idx, (input_signal, target_signal, metadata) in enumerate(tqdm(dataloader, desc="Evaluating")):
            input_signal, target_signal = input_signal.to(device), target_signal.to(device)
            
            outputs = model(input_signal.unsqueeze(1))
            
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
                
                np.save(input_file, input_signal.cpu().numpy())
                np.save(groundtruth_file, target_signal.cpu().numpy())
                np.save(prediction_file, outputs.squeeze(1).cpu().numpy())
                info_ls.append(metadata)

            # Compute metrics for each signal in the batch
            st_value = 20
            ed_value = 200
            for gt, pred in zip(groundtruths, predictions):
                valuable_gt = gt[st_value:ed_value]
                valuable_pred = pred[st_value:ed_value]
                
                # SOI
                soi = compute_spectral_overlap_index(valuable_gt.flatten(), valuable_pred.flatten())
                soi_ls.append(soi)
                
                # Pearson correlation
                sim, _ = pearsonr(valuable_gt, valuable_pred)
                sim_ls.append(sim)
                
                # Cosine similarity
                valuable_gt_reshaped = valuable_gt.reshape(1, -1)
                valuable_pred_reshaped = valuable_pred.reshape(1, -1)
                cosine_sim = cosine_similarity(valuable_gt_reshaped, valuable_pred_reshaped)[0][0]
                cos_ls.append(cosine_sim)
    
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

    # Plot evaluation results for the first sample
    for idx in range(1):
        # Create a simplified info dict without tensor data for plotting
        plot_info = {
            'number': info_ls[idx][0]['number'] if info_ls else 'unknown',
            'target_peak_idx': info_ls[idx][0]['target_peak_idx'] if info_ls else 0,
            'iem_peak_idx': info_ls[idx][0]['iem_peak_idx'] if info_ls else 0,
            'overlap_ratio': info_ls[idx][0]['overlap_ratio'] if info_ls else 1.0
        }
        # Pass info as a list since plot_eval_results expects info[i] format
        plot_eval_results(save_folder, subject, epoch, idx, avg_sim, avg_soi, avg_loss, save_plot=True, info=None)

    return avg_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos

if __name__ == "__main__":
    print('REMOUNT TRAINING JOB STARTED\n')
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data/data_remount", help='Path to the data folder')
    parser.add_argument('--signal_type', type=str, default='scg', choices=['scg', 'gcg'], help='Target signal type')
    parser.add_argument('--target_fs', type=int, default=500, help='Target sampling frequency')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate for the optimizer')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs for training')
    parser.add_argument('--identifier', type=str, default='remount', help='Identifier for the current run')
    args = parser.parse_args()

    data_folder = args.data_folder
    signal_type = args.signal_type
    target_fs = args.target_fs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    num_epochs = args.num_epochs
    identifier = args.identifier

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)
    
    # Define the numbers to process
    numbers = ['1589', '1941', '2512', '3969', '5499', '7278', '9125']
    # numbers = ['1589', '1941', '2512', '5499', '7278', '9125']

    eval_save_folder = f"/ocean/projects/cis250008p/szhang22/lubdub/eval/remount/{identifier}_{signal_type}"
    print("Save path:", eval_save_folder)
    
    # Create complete dataset for LOSO
    print(f"Creating dataset with target signal: {signal_type}...")
    complete_dataset = RemountDataset(data_folder, numbers=numbers, signal_type=signal_type, target_fs=target_fs)
    # breakpoint()
    print(f"Complete dataset created with {len(complete_dataset)} segments")
    
    # Training pipeline - Leave One Subject Out (LOSO)
    crosssubj_sim = {}
    crosssubj_soi = {}
    crosssubj_cos = {}
    # Track best sum (sim + soi) seen so far for each subject to keep only best outputs
    best_sum_per_subject = {}
    
    all_sim = []
    all_soi = []

    for subject_number in numbers:
        print(f"\nWithin-session split for subject: {subject_number}")

        # Get all segments for this subject
        subject_segments = complete_dataset.get_subject_data(subject_number)
        # breakpoint()
        n_total = len(subject_segments)
        indices = list(range(n_total))
        random.shuffle(indices)
        split = int(0.8 * n_total)
        train_indices = indices[:split]
        eval_indices = indices[split:]

        subject_global_indices = [i for i, seg in enumerate(complete_dataset.segments) if seg['number'] == subject_number]
        n_total = len(subject_global_indices)
        if n_total < 2:
            print(f"Skipping subject {subject_number} due to too few segments ({n_total})")
            continue
        indices = list(range(n_total))
        random.shuffle(indices)
        split = int(0.8 * n_total)
        train_indices = [subject_global_indices[i] for i in indices[:split]]
        eval_indices = [subject_global_indices[i] for i in indices[split:]]

        train_subset = torch.utils.data.Subset(complete_dataset, train_indices)
        eval_subset = torch.utils.data.Subset(complete_dataset, eval_indices)
        if len(train_subset) == 0 or len(eval_subset) == 0:
            print(f"Skipping subject {subject_number} due to insufficient data for split (train: {len(train_subset)}, eval: {len(eval_subset)})")
            continue
        train_dataloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_remount)
        eval_dataloader = DataLoader(eval_subset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_remount)

        print(f"Training samples: {len(train_subset)}, Evaluation samples: {len(eval_subset)}")

        # Initialize model
        model = PCGtoSCG_Orig()
        model.to(device)

        # Loss and optimizer
        criterion = nn.MSELoss()
        model_optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
        model_scheduler = ReduceLROnPlateau(model_optimizer, mode='min', factor=0.5, patience=5, verbose=True)

        # Training loop
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            for input_signal, target_signal, metadata in tqdm(train_dataloader, desc=f"Subject {subject_number}, Epoch {epoch + 1}/{num_epochs}"):
                input_signal, target_signal = input_signal.to(device), target_signal.to(device)
                model_optimizer.zero_grad()
                outputs = model(input_signal.unsqueeze(1))
                if outputs.size(2) > target_signal.size(1):
                    outputs = outputs[:, :, :target_signal.size(1)]
                elif outputs.size(2) < target_signal.size(1):
                    target_signal = target_signal[:, :outputs.size(2)]
                loss = criterion(outputs.squeeze(1), target_signal)
                loss.backward()
                model_optimizer.step()
                running_loss += loss.item()
            print(f"Subject {subject_number}, Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_dataloader):.4f}")
            model_scheduler.step(running_loss / len(train_dataloader))

        # Evaluate
        eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(
            model, eval_dataloader, criterion, device, eval_save_folder, epoch='final', subject=subject_number
        )
        all_sim.append(avg_sim)
        all_soi.append(avg_soi)
        print(f"Subject {subject_number}: Final Avg Sim = {avg_sim:.4f}, Avg SOI = {avg_soi:.4f}")

    print(f"\nMean correlation (SIM) across all within remounting sessions: {np.mean(all_sim):.4f} ± {np.std(all_sim):.4f}")
    print(f"Mean SOI across all within remounting sessions: {np.mean(all_soi):.4f} ± {np.std(all_soi):.4f}")
