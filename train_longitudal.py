import os
import csv
import json
import argparse
import time
import statistics
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import signal
from scipy.io import wavfile
from scipy.signal import resample, find_peaks
from torch.utils.data import Dataset, DataLoader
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


class LongitudinalDataset(Dataset):
    def __init__(self, identifiers=None, groups=None, numbers=None, excluded_numbers=None, 
                 signal_type='scg', target_fs=500, cutoff=20, cycle_num=200,
                 data_path='data', config_path='data_label/label_output', label_path='data_label/label_cycle',
                 remount_data_folder='data/jyf2', remount_config_folder='data/jyf2_config'):
        """
        Longitudinal dataset that combines MultiSignalSegmentDataset and RemountDataset approaches
        
        Args:
            identifiers (list): User ID list for MultiSignalSegmentDataset-style data
            groups (list): Group names for MultiSignalSegmentDataset-style data
            numbers (list): Numbers to include for RemountDataset-style data
            excluded_numbers (list): Numbers to exclude for RemountDataset-style data
            signal_type (str): 'scg' or 'gcg'
            target_fs (int): Target sampling frequency
            cutoff (int): Cutoff in seconds for RemountDataset-style data
            cycle_num (int): Number of cycles to consider from each subject
            data_path (str): Root data directory for MultiSignalSegmentDataset-style data
            config_path (str): Label and config directory for MultiSignalSegmentDataset-style data
            label_path (str): Label directory for MultiSignalSegmentDataset-style data
            remount_data_folder (str): Data folder for RemountDataset-style data
            remount_config_folder (str): Config folder for RemountDataset-style data (contains peaks files)
        """
        self.segments = []
        self.subject_data = {}
        self.signal_type = signal_type
        self.target_fs = target_fs
        self.cutoff = cutoff
        
        # Process MultiSignalSegmentDataset-style data
        if identifiers is not None and groups is not None:
            self._process_multisignal_data(identifiers, groups, signal_type, cycle_num, 
                                         data_path, config_path, label_path)
        
        # Process RemountDataset-style data
        if remount_data_folder is not None:
            self._process_remount_data(remount_data_folder, remount_config_folder, 
                                     numbers, excluded_numbers, signal_type, target_fs, cutoff)
    
    def _process_multisignal_data(self, identifiers, groups, signal_type, cycle_num, 
                                data_path, config_path, label_path):
        """Process MultiSignalSegmentDataset-style data"""
        for identifier in identifiers:
            for group in groups:
                print(f"\nProcessing MultiSignal data for {identifier} {group}...")
                
                # Read config
                config_file = os.path.join(config_path, identifier, f"{identifier}_{group}_config.json")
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
                distance_R_S1 = config['distance_R_S1']
                distance_R_AO = config['distance_R_AO']
                
                # Read signals
                if signal_type == 'scg':
                    target_path = os.path.join(data_path, identifier, f"{identifier}_{group}_acc.txt")
                elif signal_type == 'gcg':
                    target_path = os.path.join(data_path, identifier, f"{identifier}_{group}_gyro.txt")
                else:
                    raise ValueError("signal_type must be 'scg' or 'gcg'")
                
                wav_path = os.path.join(data_path, identifier, f"{identifier}_{group}.wav")
                ecg_path = os.path.join(data_path, identifier, f"{identifier}_{group}_ecg.csv")
                
                if not (os.path.exists(target_path) and os.path.exists(wav_path) and os.path.exists(ecg_path)):
                    print(f"Missing data for {identifier} {group}")
                    continue
                
                # Load signals
                if signal_type == 'scg':
                    target_signal = np.loadtxt(target_path, delimiter=',')[:, 3]
                elif signal_type == 'gcg':
                    target_signal = np.loadtxt(target_path, delimiter=',')[:, 2]
                
                fs, inearpcg = wavfile.read(wav_path)
                if inearpcg.ndim > 1:
                    ch = 0 if inear_channel == 'l' else 1
                    inearpcg_channels = inearpcg[:, ch]
                else:
                    inearpcg_channels = inearpcg
                
                # Resample
                target_signal = resample(target_signal, int(len(target_signal) * fs_target / fs_scg))
                inearpcg_channels = resample(inearpcg_channels, int(len(inearpcg_channels) * fs_target / fs_inearpcg))
                
                # Apply cutoffs
                min_len = min(len(target_signal), len(inearpcg_channels))
                if signal_type == 'scg':
                    target_signal = target_signal[cutoff_points['scg']:min_len]
                elif signal_type == 'gcg':
                    target_signal = target_signal[cutoff_points['gcg']:min_len]
                inearpcg_channels = inearpcg_channels[cutoff_points['left']:min_len]
                
                min_len = min(len(target_signal), len(inearpcg_channels))
                target_signal = target_signal[:min_len]
                inearpcg_channels = inearpcg_channels[:min_len]
                
                # Apply valid ranges
                valid_mask = np.zeros(min_len, dtype=bool)
                for start, end in valid_ranges:
                    valid_mask[start:end + 1] = True
                
                # Filter and normalize
                target_signal = bandpass_filter(target_signal, 5, 45, fs_target)
                inearpcg_channels = bandpass_filter(inearpcg_channels, 5, 45, fs_target)
                target_signal = target_signal[valid_mask]
                inearpcg_channels = inearpcg_channels[valid_mask]
                target_signal = normalize(target_signal)
                inearpcg_channels = normalize(inearpcg_channels)
                
                # Read labels
                label_file = os.path.join(label_path, identifier, f"{identifier}_{group}_cycle_segments.csv")
                if not os.path.exists(label_file):
                    print(f"Label file not found: {label_file}")
                    continue
                
                label_df = pd.read_csv(label_file)
                subject_segments = []
                
                for i, row in label_df.iterrows():
                    if i >= cycle_num:
                        break
                    
                    # Extract segments
                    if signal_type == 'scg':
                        start = int(row['scg_start']) + distance_R_AO
                        end = int(row['scg_end']) + distance_R_AO
                        signal_seg = target_signal[start:end]
                    elif signal_type == 'gcg':
                        start = int(row['gcg_start']) + distance_R_AO
                        end = int(row['gcg_end']) + distance_R_AO
                        signal_seg = target_signal[start:end]
                    
                    # In-ear PCG segment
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
                    
                    subject_segments.append({
                        'input': inearpcg_seg,
                        'target': signal_seg,
                        'subject': f"{identifier}_{group}",
                        'type': 'multisignal',
                        'metadata': [left_start, left_end, start, end]
                    })
                
                print(f"Processed MultiSignal segments for {identifier}_{group}: {len(subject_segments)} samples")
                self.subject_data[f"{identifier}_{group}"] = subject_segments
                self.segments.extend(subject_segments)
    
    def _process_remount_data(self, data_folder, config_folder, numbers, excluded_numbers, 
                            signal_type, target_fs, cutoff):
        """Process RemountDataset-style data"""
        # Determine which numbers to process
        if numbers is not None:
            process_numbers = numbers
        elif excluded_numbers is not None:
            all_numbers = [f.split('-')[0] for f in os.listdir(data_folder) if 'acc.txt' in f or 'gyro.txt' in f]
            all_numbers = list(set(all_numbers))  # Remove duplicates
            process_numbers = [num for num in all_numbers if num not in excluded_numbers]
        else:
            # Auto-detect available numbers from files
            all_numbers = [f.split('-')[0] for f in os.listdir(data_folder) if 'acc.txt' in f or 'gyro.txt' in f]
            process_numbers = list(set(all_numbers))  # Remove duplicates
        
        for number in process_numbers:
            print(f"\nProcessing Remount data for number: {number}")
            
            # Get config file for this number
            if config_folder is None:
                print(f"No config folder provided for number {number}, skipping...")
                continue
                
            config_files = [f for f in os.listdir(config_folder) if f.endswith(f'{number}_config.json')]
            if not config_files:
                print(f"No config file found for number {number}, skipping...")
                continue
            
            try:
                # Read config file
                config_path = os.path.join(config_folder, config_files[0])
                with open(config_path, 'r') as f:
                    config = json.load(f)
                
                # Get config parameters
                fs_target = config['target_fs']
                cutoff_points = config['cutoff_points']
                valid_ranges = config['valid_range_after_first_cutoff']
                which_ear = config['which_ear']
                
                # Read target signal based on signal_type
                if signal_type == 'scg':
                    acc_files = [f for f in os.listdir(data_folder) if f.endswith(f'{number}-acc.txt')]
                    if not acc_files:
                        print(f"No accelerometer file found for number {number}, skipping...")
                        continue
                    acc_data = np.loadtxt(os.path.join(data_folder, acc_files[0]), delimiter=',')
                    target_signal = acc_data[:, 3]  # Z axis for SCG
                    target_fs_orig = config['scg_fs']
                    
                elif signal_type == 'gcg':
                    gyro_files = [f for f in os.listdir(data_folder) if f.endswith(f'{number}-gyro.txt')]
                    if not gyro_files:
                        print(f"No gyroscope file found for number {number}, skipping...")
                        continue
                    gyro_data = np.loadtxt(os.path.join(data_folder, gyro_files[0]), delimiter=',')
                    target_signal = gyro_data[:, 2]  # Y axis for GCG
                    target_fs_orig = config['gcg_fs']
                else:
                    raise ValueError(f"Unsupported signal type: {signal_type}")
                
                # Read IEM signal (wav file)
                wav_files = [f for f in os.listdir(data_folder) if f==(f'jyfear{number}.wav')]
                if not wav_files:
                    print(f"No WAV file found for number {number}, skipping...")
                    continue
                
                wav_path = os.path.join(data_folder, wav_files[0])
                fs_wav, audio_data = wavfile.read(wav_path)
                
                # Select ear channel based on config
                if audio_data.ndim > 1:
                    iem_raw = audio_data[:, 0] if which_ear == 'left' else audio_data[:, 1]
                else:
                    iem_raw = audio_data
                
                # Resample to target frequency
                target_signal = resample(target_signal, int(len(target_signal) * fs_target / target_fs_orig))
                iem_signal = resample(iem_raw, int(len(iem_raw) * fs_target / fs_wav))
                
                # Apply cutoffs
                min_len = min(len(target_signal), len(iem_signal))
                if signal_type == 'scg' and 'scg' in cutoff_points:
                    target_signal = target_signal[cutoff_points['scg']:min_len]
                elif signal_type == 'gcg' and 'gcg' in cutoff_points:
                    target_signal = target_signal[cutoff_points['gcg']:min_len]
                
                iem_cutoff_key = 'left' if which_ear == 'left' else 'right'
                if iem_cutoff_key in cutoff_points:
                    iem_signal = iem_signal[cutoff_points[iem_cutoff_key]:min_len]
                
                # Align lengths
                min_length = min(len(target_signal), len(iem_signal))
                target_signal = target_signal[:min_length]
                iem_signal = iem_signal[:min_length]
                
                # Apply valid ranges
                if valid_ranges:
                    valid_mask = np.zeros(min_length, dtype=bool)
                    for start, end in valid_ranges:
                        if start < min_length and end <= min_length:
                            valid_mask[start:end + 1] = True
                    target_signal = target_signal[valid_mask]
                    iem_signal = iem_signal[valid_mask]
                
                # Apply filters and normalize
                target_signal = bandpass_filter(target_signal, 5, 45, fs_target)
                iem_signal = bandpass_filter(iem_signal, 5, 45, fs_target)
                target_signal = normalize(target_signal)
                iem_signal = normalize(iem_signal)
                
                # Create segments using peaks from config folder
                self._create_remount_segments(target_signal, iem_signal, number, config_folder, config)
                
            except Exception as e:
                print(f"Error processing number {number}: {e}")
    
    def _create_remount_segments(self, target_signal, iem_signal, number, config_folder, config):
        """Create segments for remount data using config and peaks files from config folder"""
        if config_folder is None:
            print(f"No config folder provided for number {number}, using automatic detection...")
            return
        
        peaks_files = [f for f in os.listdir(config_folder) if f.endswith(f'{number}_peaks.csv')]
        
        if not peaks_files:
            print(f"Config or peaks file not found for number {number}, using automatic detection...")
            return
        
        try:            
            # Get which ear to use and window parameters
            which_ear = config['which_ear']  # default to left if not specified
            window_before = config.get('window_before', 100)
            window_after = config.get('window_after', 300)
            
            # Read peaks file
            peaks_path = os.path.join(config_folder, peaks_files[0])
            df = pd.read_csv(peaks_path)
            
            # Determine column names based on signal type and ear
            if self.signal_type == 'scg':
                target_peak_col = 'scg_peak'
            elif self.signal_type == 'gcg':
                target_peak_col = 'gcg_peak'
            else:
                raise ValueError(f"Unsupported signal type: {self.signal_type}")
            
            if which_ear == 'left':
                iem_peak_col = 'left_inearpcg_peak'
            elif which_ear == 'right':
                iem_peak_col = 'right_inearpcg_peak'
            else:
                raise ValueError(f"Unsupported ear specification: {which_ear}")
            
            # Check if required columns exist
            if target_peak_col not in df.columns or iem_peak_col not in df.columns:
                print(f"Required columns ({target_peak_col}, {iem_peak_col}) not found in peaks file for {number}")
                self._create_automatic_segments(target_signal, iem_signal, number)
                return
            
            print(f"Using signal type: {self.signal_type}, ear: {which_ear}")
            print(f"Found peaks file with columns: {list(df.columns)}")
            
            # Create segments based on peaks
            before_samples = window_before
            after_samples = window_after
            min_length = min(len(target_signal), len(iem_signal))
            subject_segments = []
            
            for idx, row in df.iterrows():
                # Skip rows with missing data
                if pd.isna(row[target_peak_col]) or pd.isna(row[iem_peak_col]):
                    continue
                
                target_peak_idx = int(row[target_peak_col])
                iem_peak_idx = int(row[iem_peak_col])
                
                # Define target signal segment range
                target_start_idx = target_peak_idx - before_samples
                target_end_idx = target_peak_idx + after_samples
                
                # Define IEM signal segment range
                iem_start_idx = iem_peak_idx - before_samples
                iem_end_idx = iem_peak_idx + after_samples
                
                # Check if both segments are within bounds
                if (target_start_idx >= 0 and target_end_idx < min_length and
                    iem_start_idx >= 0 and iem_end_idx < min_length):
                    
                    target_segment = target_signal[target_start_idx:target_end_idx]
                    iem_segment = iem_signal[iem_start_idx:iem_end_idx]
                    
                    # Add the paired segment
                    segment = {
                        'input': iem_segment,
                        'target': target_segment,
                        'subject': number,
                        'type': 'remount',
                        'metadata': {
                            target_peak_idx,
                            iem_peak_idx,
                            target_start_idx,
                            iem_start_idx,
                        }
                    }
                    subject_segments.append(segment)
            
            print(f"Successfully created {len(subject_segments)} remount segments for subject {number}")
            self.subject_data[number] = subject_segments
            self.segments.extend(subject_segments)
            
        except Exception as e:
            print(f"Error processing config/peaks files for {number}: {e}")
            return
    
    def get_subject_data(self, subject_identifier):
        """Get all segments for a specific subject"""
        return self.subject_data.get(subject_identifier, [])
    
    def get_excluding_subject(self, excluded_subject):
        """Get all segments excluding a specific subject"""
        excluded_segments = []
        for subject, segments in self.subject_data.items():
            if subject != excluded_subject:
                excluded_segments.extend(segments)
        return excluded_segments
    
    def get_all_subjects(self):
        """Get list of all subject identifiers"""
        return list(self.subject_data.keys())
    
    def __len__(self):
        return len(self.segments)
    
    def __getitem__(self, idx):
        segment = self.segments[idx]
        
        input_signal = torch.FloatTensor(segment['input'])
        target_signal = torch.FloatTensor(segment['target'])
        
        # Return input, target, and metadata
        return input_signal, target_signal, segment['metadata']


class SegmentDataset(Dataset):
    """Simple dataset wrapper for segment lists"""
    def __init__(self, segments):
        self.segments = segments
    
    def __len__(self):
        return len(self.segments)
    
    def __getitem__(self, idx):
        segment = self.segments[idx]
        input_signal = torch.FloatTensor(segment['input'])
        target_signal = torch.FloatTensor(segment['target'])
        return input_signal, target_signal, segment['metadata']


def collate_fn_longitudinal(batch):
    """Custom collate function for longitudinal dataset"""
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
            
            # Forward pass
            outputs = model(input_signal.unsqueeze(1))
            if outputs.size(2) > target_signal.size(1): 
                outputs = outputs[:, :, :target_signal.size(1)] 
            elif outputs.size(2) < target_signal.size(1): 
                target_signal = target_signal[:, :outputs.size(2)]
            loss = criterion(outputs.squeeze(1), target_signal)
            total_loss += loss.item()
            
            # Convert to numpy for evaluation metrics
            input_np = input_signal.cpu().numpy()
            target_np = target_signal.cpu().numpy()
            predicted_np = outputs.squeeze(1).cpu().numpy()
            
            # Save outputs for the first batch only
            if idx == 0:
                # Save to files
                input_file = os.path.join(save_folder, f"input_{subject}_{epoch}_{idx}.npy")
                groundtruth_file = os.path.join(save_folder, f"groundtruth_{subject}_{epoch}_{idx}.npy")
                prediction_file = os.path.join(save_folder, f"prediction_{subject}_{epoch}_{idx}.npy")
                np.save(input_file, input_np)
                np.save(groundtruth_file, target_np)
                np.save(prediction_file, predicted_np)
                info_ls.append(metadata)
            
            # Compute metrics for each sample in the batch (using only valuable part)
            st_value = 20
            ed_value = 200
            for i in range(input_np.shape[0]):
                # Only use valuable part for evaluation
                valuable_gt = target_np[i][st_value:ed_value] if target_np[i].shape[0] > ed_value else target_np[i]
                valuable_pred = predicted_np[i][st_value:ed_value] if predicted_np[i].shape[0] > ed_value else predicted_np[i]
                
                # Similarity score (Pearson correlation)
                if len(valuable_gt) > 1 and len(valuable_pred) > 1:
                    sim_score, _ = pearsonr(valuable_gt, valuable_pred)
                    sim_ls.append(sim_score)
                    
                    # Spectral Overlap Index
                    soi_score = compute_spectral_overlap_index(valuable_gt.flatten(), valuable_pred.flatten())
                    soi_ls.append(soi_score)
                    
                    # Cosine similarity
                    cos_score = cosine_similarity([valuable_gt], [valuable_pred])[0][0]
                    cos_ls.append(cos_score)
    
    avg_sim = statistics.mean(sim_ls) if sim_ls else 0.0
    med_sim = statistics.median(sim_ls) if sim_ls else 0.0
    print(f"Average Similarity Score: {avg_sim:.4f}, Median Similarity Score: {med_sim:.4f}")

    avg_soi = statistics.mean(soi_ls) if soi_ls else 0.0
    med_soi = statistics.median(soi_ls) if soi_ls else 0.0
    print(f"Average Spectral Overlap Index (SOI): {avg_soi:.4f}, Median SOI: {med_soi:.4f}")
    
    avg_cos = statistics.mean(cos_ls) if cos_ls else 0.0
    med_cos = statistics.median(cos_ls) if cos_ls else 0.0
    print(f"Average Cosine Similarity: {avg_cos:.4f}, Median Cosine Similarity: {med_cos:.4f}")
    
    avg_loss = total_loss / len(dataloader)
    print(f"Evaluation Loss: {avg_loss:.4f}")

    # Plot evaluation results for the first sample
    if info_ls:
        plot_eval_results(save_folder, subject, epoch, 0, avg_sim, avg_soi, avg_loss, save_plot=True, info=info_ls[0])
        # Clean up temporary files after plotting
        input_file = os.path.join(save_folder, f"input_{subject}_{epoch}_0.npy")
        if os.path.exists(input_file):
            os.remove(input_file)

    return avg_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos


if __name__ == "__main__":
    print('LONGITUDINAL TRAINING JOB STARTED\n')
    
    parser = argparse.ArgumentParser()
    # MultiSignalSegmentDataset-style parameters
    parser.add_argument('--data_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data", help='Path to the data folder for MultiSignal data')
    parser.add_argument('--config_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output", help='Path to the config folder for MultiSignal data')
    parser.add_argument('--label_folder', type=str, default="/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_cycle", help='Path to the label folder for MultiSignal data')
    parser.add_argument('--identifiers', nargs='+', default=['jiangyifei'], help='List of identifiers for MultiSignal data')
    parser.add_argument('--groups', nargs='+', default=['spk_earphones'], help='List of groups for MultiSignal data')
    parser.add_argument('--cycle_num', type=int, default=200, help='Number of cycles to consider from each subject')
    
    # RemountDataset-style parameters
    parser.add_argument('--remount_data_folder', type=str, default='/ocean/projects/cis250008p/szhang22/lubdub/data/jyf2', help='Path to the remount data folder')
    parser.add_argument('--remount_config_folder', type=str, default='/ocean/projects/cis250008p/szhang22/lubdub/data/jyf2_config', help='Path to the remount config folder (contains peaks files)')
    parser.add_argument('--numbers', nargs='+', default=['6816'], help='List of numbers to include for remount data')
    parser.add_argument('--excluded_numbers', nargs='+', default=None, help='List of numbers to exclude for remount data')
    
    # General parameters
    parser.add_argument('--signal_type', type=str, default='scg', choices=['scg', 'gcg'], help='Target signal type')
    parser.add_argument('--target_fs', type=int, default=500, help='Target sampling frequency')
    parser.add_argument('--cutoff', type=int, default=20, help='Cutoff in seconds for remount data')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate for the optimizer')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs for training')
    parser.add_argument('--identifier', type=str, default='longitudinal', help='Identifier for the current run')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE:', device)
    
    eval_save_folder = f"/ocean/projects/cis250008p/szhang22/lubdub/eval/longitudinal/{args.signal_type}"
    os.makedirs(eval_save_folder, exist_ok=True)
    print("Save path:", eval_save_folder)
    
    # Create longitudinal dataset
    print(f"Creating longitudinal dataset with target signal: {args.signal_type}...")
    dataset = LongitudinalDataset(
        identifiers=args.identifiers,
        groups=args.groups,
        numbers=args.numbers,
        excluded_numbers=args.excluded_numbers,
        signal_type=args.signal_type,
        target_fs=args.target_fs,
        cutoff=args.cutoff,
        cycle_num=args.cycle_num,
        data_path=args.data_folder,
        config_path=args.config_folder,
        label_path=args.label_folder,
        remount_data_folder=args.remount_data_folder,
        remount_config_folder=args.remount_config_folder
    )
    print(f"Longitudinal dataset created with {len(dataset)} segments")
    
    # Get all subjects for LOSO
    all_subjects = dataset.get_all_subjects()
    print(f"All subjects: {all_subjects}")
    
    # LOSO Training pipeline
    crosssubj_sim = {}
    crosssubj_soi = {}
    crosssubj_cos = {}
    # Track best sum (sim + soi) seen so far for each subject to keep only best outputs
    best_sum_per_subject = {}
    
    for subject in all_subjects:
        print(f"\nLeaving out subject: {subject}")
        
        # Initialize model
        model = PCGtoSCG_Orig()
        model.to(device)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
        
        # Create training and evaluation datasets for this fold
        train_segments = dataset.get_excluding_subject(subject)
        eval_segments = dataset.get_subject_data(subject)
        
        print(f"Training segments: {len(train_segments)}, Evaluation segments: {len(eval_segments)}")
        
        if len(train_segments) == 0 or len(eval_segments) == 0:
            print(f"Skipping subject {subject} due to insufficient data")
            continue
        
        # Create data loaders
        train_dataset = SegmentDataset(train_segments)
        eval_dataset = SegmentDataset(eval_segments)
        train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn_longitudinal)
        eval_dataloader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_longitudinal)
        
        # Training loop
        crosssubj_sim[str(subject)] = {}
        crosssubj_soi[str(subject)] = {}
        crosssubj_cos[str(subject)] = {}
        
        for epoch in range(args.num_epochs):
            model.train()
            total_train_loss = 0.0
            
            for batch_idx, (input_signal, target_signal, metadata) in enumerate(tqdm(train_dataloader, desc=f"Training Subject {subject}, Epoch {epoch+1}/{args.num_epochs}")):
                input_signal, target_signal = input_signal.to(device), target_signal.to(device)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = model(input_signal.unsqueeze(1))
                if outputs.size(2) > target_signal.size(1): 
                    outputs = outputs[:, :, :target_signal.size(1)] 
                elif outputs.size(2) < target_signal.size(1): 
                    target_signal = target_signal[:, :outputs.size(2)]
                loss = criterion(outputs.squeeze(1), target_signal)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_train_loss += loss.item()
            
            avg_train_loss = total_train_loss / len(train_dataloader)
            print(f"Subject {subject}, Epoch [{epoch+1}/{args.num_epochs}], Loss: {avg_train_loss:.4f}")
            
            # Evaluate the model periodically (every 4 epochs)
            if (epoch + 1) % 4 == 0:
                eval_loss, avg_sim, avg_soi, avg_cos, med_sim, med_soi, med_cos = evaluate_model(
                    model, eval_dataloader, criterion, device, eval_save_folder, epoch+1, subject
                )
                
                scheduler.step(eval_loss)
                
                # Decide whether to keep the saved files for this (subject, epoch)
                current_sum = float(avg_sim)
                epoch_eval = epoch + 1
                prefixes_current = [f"input_{subject}_{epoch_eval}_", f"groundtruth_{subject}_{epoch_eval}_", f"prediction_{subject}_{epoch_eval}_"]
                graph_prefix_current = f"comparison_{subject}_epoch_{epoch_eval}_"
                
                # Initialize best sum for this subject if not exists
                if subject not in best_sum_per_subject:
                    best_sum_per_subject[subject] = float('-inf')
                
                if current_sum > best_sum_per_subject[subject]:
                    # New best for this subject: remove all previously saved files and graphs for this subject
                    best_sum_per_subject[subject] = current_sum
                    print(f'New best for subject {subject} (epoch {epoch_eval}) with sim+soi = {current_sum:.4f} -> keeping files and removing previous ones')
                    
                    # Clean up previous files
                    for root, dirs, files in os.walk(eval_save_folder):
                        for fname in files:
                            # Remove previous .npy files for this subject
                            if fname.endswith('.npy') and (fname.startswith(f'input_{subject}_') or 
                                                         fname.startswith(f'groundtruth_{subject}_') or 
                                                         fname.startswith(f'prediction_{subject}_')):
                                if not any(fname.startswith(p) for p in prefixes_current):
                                    fp = os.path.join(root, fname)
                                    try:
                                        os.remove(fp)
                                        print(f'Deleted previous {fp}')
                                    except Exception as e:
                                        print(f'Failed to delete {fp}: {e}')
                            # Remove previous comparison graphs for this subject
                            if fname.endswith('.png') and fname.startswith(f'comparison_{subject}_'):
                                if not fname.startswith(graph_prefix_current):
                                    fp = os.path.join(root, fname)
                                    try:
                                        os.remove(fp)
                                        print(f'Deleted previous graph {fp}')
                                    except Exception as e:
                                        print(f'Failed to delete graph {fp}: {e}')
                            # Remove previous model files for this subject
                            if fname.startswith(f'model_{subject}_epoch_') and fname.endswith('.pth'):
                                fp = os.path.join(root, fname)
                                try:
                                    os.remove(fp)
                                    print(f'Deleted previous model {fp}')
                                except Exception as e:
                                    print(f'Failed to delete model {fp}: {e}')
                else:
                    # Not a new best: delete files for this epoch to save space
                    print(f'Current subject {subject} (epoch {epoch_eval}) sim+soi = {current_sum:.4f} <= best {best_sum_per_subject[subject]:.4f} -> deleting files for this epoch')
                    for root, dirs, files in os.walk(eval_save_folder):
                        for fname in files:
                            for p in prefixes_current:
                                if fname.startswith(p) and fname.endswith('.npy'):
                                    fp = os.path.join(root, fname)
                                    try:
                                        os.remove(fp)
                                        print(f'Deleted {fp}')
                                    except Exception as e:
                                        print(f'Failed to delete {fp}: {e}')
                            # Delete graphs for this epoch
                            if fname.startswith(graph_prefix_current) and fname.endswith('.png'):
                                fp = os.path.join(root, fname)
                                try:
                                    os.remove(fp)
                                    print(f'Deleted graph {fp}')
                                except Exception as e:
                                    print(f'Failed to delete graph {fp}: {e}')
                
                # Store results
                crosssubj_sim[str(subject)][str(epoch+1)] = {'avg': round(avg_sim, 4), 'med': round(med_sim, 4)}
                crosssubj_soi[str(subject)][str(epoch+1)] = {'avg': round(avg_soi, 4), 'med': round(med_soi, 4)}
                crosssubj_cos[str(subject)][str(epoch+1)] = {'avg': round(avg_cos, 4), 'med': round(med_cos, 4)}
                print('\n')
        
        print(f"Completed training for subject {subject}")
    
    # Calculate and print final results
    if crosssubj_sim:
        # Create summary CSV file
        summary_file = os.path.join(eval_save_folder, f"{args.identifier}_summary.csv")
        with open(summary_file, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Subject", "Best Epoch", "Avg Sim", "Med Sim", "Avg SOI", "Med SOI", "Avg Cos", "Med Cos", "Sum (Sim+SOI)"])
            
            # Get best epoch for each subject based on sum of sim and soi
            all_sim = []
            all_soi = []
            
            for subj in all_subjects:
                if str(subj) in crosssubj_sim and crosssubj_sim[str(subj)]:
                    best_epoch = max(
                        crosssubj_sim[str(subj)],
                        key=lambda epoch: crosssubj_soi[str(subj)][epoch]['avg'] + crosssubj_sim[str(subj)][epoch]['avg']
                    )
                    
                    best_sim = crosssubj_sim[str(subj)][best_epoch]['avg']
                    best_med_sim = crosssubj_sim[str(subj)][best_epoch]['med']
                    best_soi = crosssubj_soi[str(subj)][best_epoch]['avg']
                    best_med_soi = crosssubj_soi[str(subj)][best_epoch]['med']
                    best_cos = crosssubj_cos[str(subj)][best_epoch]['avg']
                    best_med_cos = crosssubj_cos[str(subj)][best_epoch]['med']
                    best_sum = best_sim + best_soi
                    
                    all_sim.append(best_sim)
                    all_soi.append(best_soi)
                    
                    writer.writerow([
                        subj,
                        best_epoch,
                        f"{best_sim:.4f}",
                        f"{best_med_sim:.4f}",
                        f"{best_soi:.4f}",
                        f"{best_med_soi:.4f}",
                        f"{best_cos:.4f}",
                        f"{best_med_cos:.4f}",
                        f"{best_sum:.4f}"
                    ])
            
            # Add overall statistics
            if all_sim and all_soi:
                writer.writerow([])  # Empty row
                writer.writerow(["OVERALL", "", f"{np.mean(all_sim):.4f}±{np.std(all_sim):.4f}", 
                               "", f"{np.mean(all_soi):.4f}±{np.std(all_soi):.4f}", "", "", "", 
                               f"{np.mean(all_sim) + np.mean(all_soi):.4f}"])
        
        print(f"\nSummary saved to: {summary_file}")
        
        if all_sim and all_soi:
            print(f"\nMean correlation (SIM) across all subjects: {np.mean(all_sim):.4f} ± {np.std(all_sim):.4f}")
            print(f"Mean SOI across all subjects: {np.mean(all_soi):.4f} ± {np.std(all_soi):.4f}")
            print(f"Mean combined score (SIM+SOI): {np.mean(all_sim) + np.mean(all_soi):.4f}")
    
    print('\nLONGITUDINAL TRAINING JOB COMPLETED')