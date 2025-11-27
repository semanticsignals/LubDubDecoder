import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy.signal import butter, filtfilt, resample
from scipy.interpolate import interp1d
import wave
from scipy.io import wavfile

import matplotlib.pyplot as plt

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

def normalize(x):
    return (x - np.mean(x)) / np.std(x)

# Custom Dataset for PCG to SCG
class PCGSCGDataset(Dataset):
    def __init__(self, folder_path, segment_length=2000):  # 2000 samples = 2 seconds at 1000Hz
        self.segments = []
        self.segment_length = segment_length
        
        # Get all file pairs
        inearpcg_files = []
        scg_files = []
        ecg_files = []
        for file in os.listdir(folder_path):
            if file.endswith("_pcg.csv"):
                inearpcg_files.append(os.path.join(folder_path, file))
            if file.endswith("_acc.csv"):
                scg_files.append(os.path.join(folder_path, file))
            if file.endswith("_ecg.csv"):
                ecg_files.append(os.path.join(folder_path, file))
        inearpcg_files.sort()
        scg_files.sort()
        ecg_files.sort()

        # Process each file pair
        for inearpcg_file, scg_file, ecg_file in zip(inearpcg_files, scg_files, ecg_files):
            inearpcg_data = pd.read_csv(inearpcg_file)
            scg_data = pd.read_csv(scg_file)
            ecg_data = pd.read_csv(ecg_file)

            # Extract time and data columns
            inearpcg_time = inearpcg_data['t'].values
            inearpcg_signal = inearpcg_data['pcg'].values
            scg_time = scg_data['t'].values
            scg_signal = scg_data['az'].values
            ecg_time = ecg_data['t'].values
            ecg_signal = ecg_data['lead_II'].values

            # Resample SCG signal to match PCG signal length
            scg_signal_resampled = np.interp(inearpcg_time, scg_time, scg_signal)
            ecg_signal_resampled = np.interp(inearpcg_time, ecg_time, ecg_signal)
            
            inearpcg_signal = bandpass_filter(inearpcg_signal, 0.5, 50, fs=1000, order=4)
            scg_signal_resampled = bandpass_filter(scg_signal_resampled, 0.5, 40, fs=1000, order=4)
            ecg_signal_resampled = bandpass_filter(ecg_signal_resampled, 0.5, 100, fs=1000, order=4)

            # Convert to tensors
            inearpcg_signal = torch.tensor(inearpcg_signal.copy(), dtype=torch.float32)
            scg_signal = torch.tensor(scg_signal_resampled.copy(), dtype=torch.float32)
            ecg_signal = torch.tensor(ecg_signal_resampled.copy(), dtype=torch.float32)

            # Normalize signals
            inearpcg_signal = (inearpcg_signal - inearpcg_signal.mean()) / inearpcg_signal.std()
            scg_signal = (scg_signal - scg_signal.mean()) / scg_signal.std()
            ecg_signal = (ecg_signal - ecg_signal.mean()) / ecg_signal.std()

            # Split into segments
            num_segments = len(inearpcg_signal) // (segment_length)
            for i in range(num_segments):
                start_idx = i * segment_length
                end_idx = start_idx + segment_length
                
                inearpcg_segment = inearpcg_signal[start_idx:end_idx]
                scg_segment = scg_signal[start_idx:end_idx]
                ecg_segment = ecg_signal[start_idx:end_idx]
                
                inearpcg_segment = (inearpcg_segment - inearpcg_segment.mean()) / inearpcg_segment.std()
                scg_segment = (scg_segment - scg_segment.mean()) / scg_segment.std()
                ecg_segment = (ecg_segment - ecg_segment.mean()) / ecg_segment.std()
                
                self.segments.append((
                    inearpcg_segment,
                    scg_segment,
                    ecg_segment,
                    {"file": os.path.basename(inearpcg_file), "segment_index": i}
                ))
                
                # plt.figure(figsize=(12, 6))
    
                # plt.plot(scg_segment.numpy(), label="SCG", alpha=0.8)
                # plt.plot(ecg_segment.numpy(), label="ECG", alpha=0.8)                
                # plt.plot(inearpcg_segment.numpy(), label="In-Ear PCG", alpha=0.8)
                # plt.title(f"File {os.path.basename(ecg_file)} Segment {i}")
                # plt.xlabel("Samples")
                # plt.ylabel("Amplitude")
                # plt.legend()
                # plt.grid()
                
                # # Save the plot
                # plot_path = os.path.join(save_dir, f"file_{os.path.basename(ecg_file).split('.')[0]}_segment_{i}.png")
                # plt.tight_layout()
                # plt.savefig(plot_path)
                # plt.close()
                # print(f"Saved plot for Segment {i} to {plot_path}")


    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        return self.segments[idx]

class InEarPCGSCGDataset(Dataset):
    def __init__(self, folder_path, scg_fs=614, ecg_fs=998, bcg_fs=611, target_fs=1000, segment_length=2000):  # 2000 samples = 2 seconds at 1000Hz
        self.segments = []
        self.segment_length = segment_length
        
        # Get all PCG and SCG file pairs
        inearpcg_files = [f for f in os.listdir(folder_path) if f.endswith(".wav")]
        pcg_files = [f for f in os.listdir(folder_path) if 'PCG' in f and f.endswith(".wav")]
        scg_files = [f for f in os.listdir(folder_path) if 'SCG' in f and f.endswith(".csv")]
        ecg_files = [f for f in os.listdir(folder_path) if 'ECG' in f and f.endswith(".csv")]
        bcg_files = [f for f in os.listdir(folder_path) if 'BCG' in f and f.endswith(".csv")]
        inearpcg_files.sort()
        scg_files.sort()
        ecg_files.sort()
        bcg_files.sort()

        # identifiers = set(f.split('_')[0] for f in inearpcg_files)
        # identifiers = ['ZJYF', 'ZXYX', 'LHB']
        identifiers = ['ZYW']
        print('Number of Identifiers: ', len(identifiers))
        for identifier in identifiers:
            # read in inearpcg files, 不读取信号不好的数据
            left_inearpcg_file = os.path.join(folder_path, f"{identifier}_LEFT_2_processed.wav")
            right_inearpcg_file = os.path.join(folder_path, f"{identifier}_RIGHT_2_processed.wav")
            if os.path.exists(right_inearpcg_file):
                left_inearpcg_file = right_inearpcg_file
                print(f"Using right inearpcg file for identifier: {identifier}")
            if not os.path.exists(right_inearpcg_file):
                right_inearpcg_file = left_inearpcg_file
                print(f"Using left inearpcg file for identifier: {identifier}")
            if not os.path.exists(left_inearpcg_file) and not os.path.exists(right_inearpcg_file):
                continue
            # if not os.path.exists(left_inearpcg_file):
            #     left_inearpcg_file = right_inearpcg_file

            ecg_file = os.path.join(folder_path, f"{identifier}_ECG_2_processed.csv")
            if os.path.join(f"{identifier}_BCG_2_processed_resampled.csv") in bcg_files:
                bcg_file = os.path.join(folder_path, f"{identifier}_BCG_2_processed_resampled.csv")
            else:
                bcg_file = os.path.join(folder_path, f"{identifier}_BCG_2_processed.csv")
            if os.path.join(f"{identifier}_SCG_2_processed_resampled.csv") in scg_files:
                scg_file = os.path.join(folder_path, f"{identifier}_SCG_2_processed_resampled.csv")
            else:
                scg_file = os.path.join(folder_path, f"{identifier}_SCG_2_processed.csv")
            pcg_file = os.path.join(folder_path, f"{identifier}_PCG_2_processed.wav")

            # Read PCG data from .wav files
            left_inearpcg_signal, left_fs = self._read_wav(left_inearpcg_file)
            right_inearpcg_signal, right_fs = self._read_wav(right_inearpcg_file)
            pcg_signal, pcg_fs = self._read_wav(pcg_file)

            # Ensure both PCG signals are resampled to Target_FS
            left_inearpcg_signal = self._resample_wav(left_inearpcg_signal, left_fs, target_fs)
            right_inearpcg_signal = self._resample_wav(right_inearpcg_signal, right_fs, target_fs)
            pcg_signal = self._resample_wav(pcg_signal, pcg_fs, target_fs)

            # Trim to the same length
            min_length = min(len(left_inearpcg_signal), len(right_inearpcg_signal))
            left_inearpcg_signal = left_inearpcg_signal[:min_length]
            right_inearpcg_signal = right_inearpcg_signal[:min_length]
            pcg_signal = pcg_signal[:min_length]

            # Combine left and right In-ear PCG signals
            inearpcg_signal = (left_inearpcg_signal + right_inearpcg_signal) / 2
            
            # # Apply bandpass filter (0.5-50 Hz)
            inearpcg_signal = bandpass_filter(inearpcg_signal, 0.5, 50, target_fs, order=4)
            # pcg_signal = bandpass_filter(pcg_signal, 30, 150, target_fs)
        
            # Read SCG data from .csv file
            scg_data = pd.read_csv(scg_file)
            if 'resampled' in scg_file:
                scg_signal = scg_data['acc_z_outlier_removed'].values
                gcg_signal = scg_data['gyro_y_outlier_removed'].values
            else:
                scg_signal = scg_data['acc_z'].values
                gcg_signal = scg_data['gyro_y'].values
                scg_signal = bandpass_filter(scg_signal, 0.5, 40, scg_fs)
                gcg_signal = bandpass_filter(gcg_signal, 0.5, 40, scg_fs)
            ecg_data = pd.read_csv(ecg_file)
            if 'ecg_outlier_removed' in ecg_data.columns:
                ecg_signal = ecg_data['ecg_outlier_removed'].values
            else:
                ecg_signal = ecg_data['ecg'].values
            ecg_signal = bandpass_filter(ecg_signal, 0.5, 100, target_fs)
            bcg_data = pd.read_csv(bcg_file)
            if 'resampled' in bcg_file:
                bcg_signal = bcg_data['acc_z_outlier_removed'].values
            else:
                bcg_signal = bcg_data['acc_x'].values
                bcg_signal = bandpass_filter(bcg_signal, 0.5, 40, bcg_fs)

            # Resample SCG, ECG, and BCG signals to target_fs
            scg_signal = self._resample_signal(scg_signal, scg_fs, target_fs)
            gcg_signal = self._resample_signal(gcg_signal, scg_fs, target_fs)
            ecg_signal = self._resample_signal(ecg_signal, ecg_fs, target_fs)
            bcg_signal = self._resample_signal(bcg_signal, bcg_fs, target_fs)
            
            # # ！！同步信号
            # scg_signal = scg_signal[190:]
            # gcg_signal = gcg_signal[190:]
            # inearpcg_signal = inearpcg_signal[308:]
            
            # Apply bandpass filter (0.5–40 Hz) to ECG signal

            # Trim signal to match PCG signal length
            min_length = min(len(inearpcg_signal), len(scg_signal), len(ecg_signal), len(bcg_signal))
            inearpcg_signal = inearpcg_signal[:min_length]
            scg_signal = scg_signal[:min_length]
            pcg_signal = pcg_signal[:min_length]
            gcg_signal = gcg_signal[:min_length]
            ecg_signal = ecg_signal[:min_length]
            bcg_signal = bcg_signal[:min_length]
            cutoff_samples = int(30 * target_fs)  # Number of samples corresponding to 30 seconds
            half_length = min_length
            inearpcg_signal = inearpcg_signal[cutoff_samples:half_length]
            scg_signal = scg_signal[cutoff_samples:half_length]
            pcg_signal = pcg_signal[cutoff_samples:half_length]
            gcg_signal = gcg_signal[cutoff_samples:half_length]
            ecg_signal = ecg_signal[cutoff_samples:half_length]
            bcg_signal = bcg_signal[cutoff_samples:half_length]
            # print("BCG original length:", bcg_signal.shape[0])
            
            # inearpcg_signal, bcg_signal = filter_and_trim(inearpcg_signal, bcg_signal, threshold_factor=3)
            # print("BCG trimmed length:", bcg_signal.shape[0])

            # Split into segments and normalize each segment
            num_segments = len(inearpcg_signal) // (segment_length) - 1
            for j in range(num_segments):
                start_idx = j * (segment_length)
                end_idx = start_idx + segment_length

                # Extract segments
                inearpcg_segment = inearpcg_signal[start_idx:end_idx]
                pcg_segment = pcg_signal[start_idx:end_idx]
                scg_segment = scg_signal[start_idx:end_idx]
                gcg_segment = gcg_signal[start_idx:end_idx]
                ecg_segment = ecg_signal[start_idx:end_idx]
                bcg_segment = bcg_signal[start_idx:end_idx]

                # Normalize each segment
                inearpcg_segment = (inearpcg_segment - np.mean(inearpcg_segment)) / np.std(inearpcg_segment)
                pcg_segment = (pcg_segment - np.mean(pcg_segment)) / np.std(pcg_segment)
                scg_segment = (scg_segment - np.mean(scg_segment, axis=0)) / np.std(scg_segment, axis=0)
                gcg_segment = (gcg_segment - np.mean(gcg_segment)) / np.std(gcg_segment)
                ecg_segment = (ecg_segment - np.mean(ecg_segment)) / np.std(ecg_segment)
                bcg_segment = (bcg_segment - np.mean(bcg_segment, axis=0)) / np.std(bcg_segment, axis=0)

                # Append the normalized segments to the dataset
                self.segments.append((
                    torch.tensor(inearpcg_segment, dtype=torch.float32),
                    torch.tensor(pcg_segment, dtype=torch.float32),
                    torch.tensor(scg_segment, dtype=torch.float32),
                    torch.tensor(gcg_segment, dtype=torch.float32),
                    torch.tensor(ecg_segment, dtype=torch.float32),
                    torch.tensor(bcg_segment, dtype=torch.float32)
                ))

            print(f"Processed identifier: {identifier}, Number of segments: {num_segments}")

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        return self.segments[idx]

    def get_subjects(self):
        """Return a list of all subject identifiers."""
        return list(self.subject_data.keys())
    
    def get_data_for_subject(self, subject):
        """Return data for a specific subject."""
        return self.subject_data.get(subject, [])
    
    def get_data_except_subject(self, subject):
        """Return data for all subjects except the specified one."""
        data = []
        for subj, segments in self.subject_data.items():
            if subj != subject:
                data.extend(segments)
        return data

    def _read_wav(self, file_path):
        """Read a .wav file and return the signal and sampling rate."""
        with wave.open(file_path, "rb") as wav_file:
            fs = wav_file.getframerate()
            n_frames = wav_file.getnframes()
            pcm_data = wav_file.readframes(n_frames)
            signal = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32)
        return signal, fs

    def _resample_wav(self, signal, original_fs, target_fs):
        """Resample a signal to the target sampling rate."""
        if original_fs != target_fs:
            num_samples = int(len(signal) * target_fs / original_fs)
            signal = resample(signal, num_samples)
        return signal

    def _resample_signal(self, scg_signal, original_fs, target_fs):
        """Resample SCG signal to the target sampling rate assuming evenly distributed data."""
        num_samples = int(len(scg_signal) * target_fs / original_fs)
        if len(scg_signal.shape) == 1:
            # Single-channel signal
            resampled_signal = resample(scg_signal, num_samples)
        else:
            # Multi-channel signal
            resampled_signal = np.zeros((num_samples, scg_signal.shape[1]))
            for i in range(scg_signal.shape[1]):  # Resample each channel
                resampled_signal[:, i] = resample(scg_signal[:, i], num_samples)
        return resampled_signal
    
class DatasetProcessed(Dataset):
    def __init__(self, folder_path, target_fs=1000, segment_length=2000):
        self.folder_path = folder_path
        self.target_fs = target_fs
        self.segment_length = segment_length
        self.segments = []
        self.subject_data = {}
        
        data_files = [f for f in os.listdir(folder_path) if f.endswith("_data_processed.csv")]
        
        # identifiers = set(f.split('_')[0] for f in data_files)
        # identifiers = ['LHB', 'ZXYX', 'WYF']
        identifiers = ['ZXYX']
        
        for identifier in identifiers:
            data_file = os.path.join(folder_path, f"{identifier}_SCG_data_processed.csv")
            data = pd.read_csv(data_file)
            inearpcg_signal = data['inearpcg'].values
            ecg_signal = data['scg'].values
            # ecg_signal = data['original_gcg'].values
            
            inearpcg_signal = bandpass_filter(inearpcg_signal, 0.5, 50, target_fs)
            ecg_signal = bandpass_filter(ecg_signal, 0.5, 40, target_fs)
                        
            num_segments = len(inearpcg_signal) // segment_length - 1
            subject_segments = []
            for j in range(num_segments):
                start_idx = j * segment_length
                end_idx = start_idx + segment_length
                
                inearpcg_segment = inearpcg_signal[start_idx:end_idx]
                ecg_segment = ecg_signal[start_idx:end_idx]
                
                subject_segments.append((
                    torch.tensor(inearpcg_segment.copy(), dtype=torch.float32),
                    torch.tensor(ecg_segment.copy(), dtype=torch.float32),
                    ))
                                
                # self.segments.append((
                #     torch.tensor(inearpcg_segment.copy(), dtype=torch.float32),
                #     torch.tensor(ecg_segment.copy(), dtype=torch.float32)
                # ))
                
            self.subject_data[identifier] = subject_segments
            self.segments.extend(subject_segments)
            print(f"Processed identifier: {identifier}, Number of segments: {num_segments}")
        print('Number of Subjects: ', len(self.get_subjects()))
        
    def __len__(self):
        return len(self.segments)
    
    def __getitem__(self, idx):
        return self.segments[idx]
    
    def get_subjects(self):
        """Return a list of all subject identifiers."""
        return list(self.subject_data.keys())
    
    def get_data_for_subject(self, subject):
        """Return data for a specific subject."""
        return self.subject_data.get(subject, [])
    
    def get_data_except_subject(self, subject):
        """Return data for all subjects except the specified one."""
        data = []
        for subj, segments in self.subject_data.items():
            if subj != subject:
                data.extend(segments)
        return data

class DatasetWindowECG(Dataset):
    def __init__(self, folder_path, identifiers):
        """
        Initialize the dataset by reading SCG data and window indices.
        
        Args:
            folder_path (str): Path to the folder containing the data files.
            identifiers (list): List of identifiers to process (e.g., ['LHB', 'ZXYX']).
        """
        self.segments = []
        self.subject_data = {}
        
        for identifier in identifiers:
            subject_segments = []
            # Read SCG data
            data_file = os.path.join(folder_path, f"{identifier}_ECG_selected.csv")
            if not os.path.exists(data_file):
                print(f"ECG file not found for identifier: {identifier}")
                continue
            data = pd.read_csv(data_file)
            inearpcg_signal = data['inearpcg'].values
            ecg_signal = data['ecg'].values

            # Read window indices
            window_file = os.path.join(folder_path, f"{identifier}_window_indices_ECG.csv")
            if not os.path.exists(window_file):
                print(f"Window indices ECG file not found for identifier: {identifier}")
                continue
            window_indices = pd.read_csv(window_file)

            # Segment the ECG and in-ear PCG data using window indices
            for _, row in window_indices.iterrows():
                # 只用peak region进行训练
                start_inearpcg_idx = int(row['inearpcg_start'])
                end_inearpcg_idx = int(row['inearpcg_end'])
                start_ecg_idx = int(row['ecg_start'])
                end_ecg_idx = int(row['ecg_end'])

                # Extract ECG segment
                ecg_segment = ecg_signal[start_ecg_idx:end_ecg_idx]

                # Extract in-ear PCG segment
                inearpcg_segment = inearpcg_signal[start_inearpcg_idx:end_inearpcg_idx]
                
                if len(ecg_segment) != len(inearpcg_segment):
                    continue

                ecg_segment = bandpass_filter(ecg_segment, 0.5, 50, fs=500)
                inearpcg_segment = bandpass_filter(inearpcg_segment, 0.5, 50, fs=500)
                # Normalize the segments
                ecg_segment = (ecg_segment - np.mean(ecg_segment)) / np.std(ecg_segment)
                inearpcg_segment = (inearpcg_segment - np.mean(inearpcg_segment)) / np.std(inearpcg_segment)

                # Append the pair to the dataset
                subject_segments.append((
                    torch.tensor(inearpcg_segment, dtype=torch.float32),
                    torch.tensor(ecg_segment, dtype=torch.float32),
                    [start_inearpcg_idx, end_inearpcg_idx, start_ecg_idx, end_ecg_idx]
                ))
                
            self.subject_data[identifier] = subject_segments
            self.segments.extend(subject_segments)
            print(f"Processed identifier: {identifier}, Number of segments: {len(subject_segments)}")
        print('Number of Subjects: ', len(self.get_subjects()))

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        return self.segments[idx]
    
    def get_subjects(self):
        """Return a list of all subject identifiers."""
        return list(self.subject_data.keys())
    
    def get_data_for_subject(self, subject):
        """Return data for a specific subject."""
        return self.subject_data.get(subject, [])
    
    def get_data_except_subject(self, subject):
        """Return data for all subjects except the specified one."""
        data = []
        for subj, segments in self.subject_data.items():
            if subj != subject:
                data.extend(segments)
        return data
    
class DatasetWindow(Dataset):
    def __init__(self, folder_path, identifiers, groups):
        """
        Initialize the dataset by reading SCG data and window indices.
        
        Args:
            folder_path (str): Path to the folder containing the data files.
            identifiers (list): List of identifiers to process (e.g., ['LHB', 'ZXYX']).
        """
        self.segments = []
        self.subject_data = {}

        for group in groups:
            for identifier in identifiers:
                subject_segments = []
                # Read SCG labeling data
                data_file = os.path.join(folder_path, f"{identifier}/{identifier}_{group}_cycle_segments.")
                if not os.path.exists(labeling_file):
                    print(f"labeling file not found for identifier: {identifier}, {group}")
                    continue
                labels = pd.read_csv(labeling_file)
                inearpcg_signal = data['inearpcg'].values
                scg_signal = data['scg'].values

                # Read window indices
                window_file = os.path.join(folder_path, f"{identifier}_window_indices.csv")
                if not os.path.exists(window_file):
                    print(f"Window indices file not found for identifier: {identifier}")
                    continue
                window_indices = pd.read_csv(window_file)

                # Segment the SCG and in-ear PCG data using window indices
                for _, row in window_indices.iterrows():
                    # 只用peak region进行训练
                    start_inearpcg_idx = int(row['inearpcg_start'])
                    end_inearpcg_idx = int(row['inearpcg_end'])
                    start_scg_idx = int(row['scg_start'])
                    end_scg_idx = int(row['scg_end'])
                    
                    # Extract SCG segment
                    scg_segment = scg_signal[start_scg_idx:end_scg_idx]

                    # Extract in-ear PCG segment
                    inearpcg_segment = inearpcg_signal[start_inearpcg_idx:end_inearpcg_idx]
                    
                    if len(scg_segment) != len(inearpcg_segment):
                        continue

                    scg_segment = bandpass_filter(scg_segment, 0.5, 40, fs=500)
                    inearpcg_segment = bandpass_filter(inearpcg_segment, 0.5, 50, fs=500)
                    # Normalize the segments
                    scg_segment = (scg_segment - np.mean(scg_segment)) / np.std(scg_segment)
                    inearpcg_segment = (inearpcg_segment - np.mean(inearpcg_segment)) / np.std(inearpcg_segment)

                    # Append the pair to the dataset
                    subject_segments.append((
                        torch.tensor(inearpcg_segment, dtype=torch.float32),
                        torch.tensor(scg_segment, dtype=torch.float32),
                        [start_inearpcg_idx, end_inearpcg_idx, start_scg_idx, end_scg_idx]
                    ))
                    
                self.subject_data[identifier] = subject_segments
                self.segments.extend(subject_segments)
                print(f"Processed identifier: {identifier}, Number of segments: {len(subject_segments)}")
        print('Number of Subjects: ', len(self.get_subjects()))

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        return self.segments[idx]
    
    def get_subjects(self):
        """Return a list of all subject identifiers."""
        return list(self.subject_data.keys())
    
    def get_data_for_subject(self, subject):
        """Return data for a specific subject."""
        return self.subject_data.get(subject, [])
    
    def get_data_except_subject(self, subject):
        """Return data for all subjects except the specified one."""
        data = []
        for subj, segments in self.subject_data.items():
            if subj != subject:
                data.extend(segments)
        return data

class AugmentDataset(Dataset):
    def __init__(
        self,
        folder_path,
        identifiers,
        shift_number = 7,
        shift_range=(-200, 200),
        num_noisy= 5,
        snr_range=(0, 20)
    ):
        """
        base_dataset: an instance of DatasetWindow
        orig_bpm: original bpm of the signals (or estimate)
        window_size: window size for sliding window
        stride: stride for sliding window
        bpm_range: (min, max) bpm for stretching
        bpm_step: step size for bpm stretching
        num_noisy: number of noisy versions per stretch
        snr_range: SNR range for noise
        """
        self.augmented_pairs = []
        self.subject_data = {}
        
        print('Number of Subjects: ', len(identifiers))
        for identifier in identifiers:
            subject_segments = []
            # 读取信号
            data_file = os.path.join(folder_path, f"{identifier}_SCG_selected.csv")
            window_file = os.path.join(folder_path, f"{identifier}_window_indices.csv")
            if not os.path.exists(data_file) or not os.path.exists(window_file):
                print(f"缺少数据或窗口文件: {identifier}")
                continue
            data = pd.read_csv(data_file)
            inearpcg_signal = data['inearpcg'].values
            scg_signal = data['scg'].values
            window_indices = pd.read_csv(window_file)

            # 按window_indices分割
            for _, row in window_indices.iterrows():
                orig_start_inear = int(row['inearpcg_start'])
                orig_end_inear = int(row['inearpcg_end'])
                orig_start_scg = int(row['scg_start'])
                orig_end_scg = int(row['scg_end'])
                seg_len = orig_end_inear - orig_start_inear
                if orig_end_inear - orig_start_inear != 400 or orig_end_scg - orig_start_scg != 400:
                    continue

                for i in range(shift_number):
                    shift = np.random.randint(*shift_range)
                    # 新的起止点，确保不越界
                    start_inear = orig_start_inear + shift
                    end_inear = start_inear + seg_len
                    start_scg = orig_start_scg + shift
                    end_scg = start_scg + seg_len
                    if start_inear < 0 or start_scg < 0 or end_inear > len(inearpcg_signal) or end_scg > len(scg_signal):
                        continue

                    inearpcg_segment = inearpcg_signal[start_inear:end_inear]
                    scg_segment = scg_signal[start_scg:end_scg]
                    if len(inearpcg_segment) != seg_len or len(scg_segment) != seg_len:
                        continue

                    # 归一化
                    inearpcg_segment = (inearpcg_segment - np.mean(inearpcg_segment)) / np.std(inearpcg_segment)
                    scg_segment = (scg_segment - np.mean(scg_segment)) / np.std(scg_segment)

                    # 多次加噪声。随机从0～20中取样10个SNR
                    for _ in range(num_noisy):
                        inear_noisy = self.add_noise(inearpcg_segment, snr_range)
                        scg_noisy = self.add_noise(scg_segment, snr_range)
                        subject_segments.append((
                            torch.tensor(inear_noisy, dtype=torch.float32),
                            torch.tensor(scg_noisy, dtype=torch.float32),
                            [start_inear, start_scg]
                        ))
                    # subject_segments.append((
                    #     torch.tensor(inearpcg_segment, dtype=torch.float32),
                    #     torch.tensor(scg_segment, dtype=torch.float32),
                    #     [start_inear, start_scg]
                    # ))
                    
            self.subject_data[identifier] = subject_segments
            self.augmented_pairs.extend(subject_segments)
            print(f"Processed Identifier: {identifier}, Number of segments: {len(subject_segments)}")
        print(f'Total number of Segments: {len(self.augmented_pairs)}')

    def __len__(self):
        return len(self.augmented_pairs)

    def __getitem__(self, idx):
        return self.augmented_pairs[idx]

    def get_subjects(self):
        """Return a list of all subject identifiers."""
        return list(self.subject_data.keys())
    
    def get_data_for_subject(self, subject):
        """Return data for a specific subject."""
        return self.subject_data.get(subject, [])
    
    def get_data_except_subject(self, subject):
        """Return data for all subjects except the specified one."""
        data = []
        for subj, segments in self.subject_data.items():
            if subj != subject:
                data.extend(segments)
        return data
    
    @staticmethod
    def add_noise(frame, snr_range=(0, 10), fs=500, noise_band=(0.5, 50)):
        snr_db = np.random.uniform(*snr_range)
        signal_power = np.mean(frame ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        # Generate white noise
        noise = np.random.normal(0, 1, frame.shape)
        # Band-limit the noise to under 50Hz
        b, a = butter_bandpass(noise_band[0], noise_band[1], fs, order=4)
        noise = filtfilt(b, a, noise)
        # Scale noise to desired power
        current_noise_power = np.mean(noise ** 2)
        if current_noise_power > 0:
            noise = noise * np.sqrt(noise_power / current_noise_power)
        return frame + noise

if __name__ == "__main__":

    # dataset = InEarPCGSCGDataset(folder_path="data", target_fs = 1000, segment_length=2000)
    # dataset = PCGSCGDataset(folder_path="physionet.org/files/senssmarttech/1.0.0/CSV", segment_length=2000)
    # dataset = DatasetProcessed(folder_path="data", target_fs=1000, segment_length=2000)
    # dataset = AugmentDataset(folder_path="data", identifiers = ['WYF'])

    print(f"Number of segments: {len(dataset)}")
    # inearpcg_segment, pcg_segment, scg_segment, gcg_segment, ecg_segment, bcg_segment = dataset[0]
    inearpcg_segment, ecg_segment = dataset[0]
    # print(f"PCG Segment Shape: {inearpcg_segment.shape}, PCG Segment Shape: {pcg_segment.shape}, SCG Segment Shape: {scg_segment.shape}, ECG Segment Shape: {ecg_segment.shape}, BCG Segment Shape: {bcg_segment.shape}")