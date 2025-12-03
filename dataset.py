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

import pdb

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

class MultiSignalChunkDataset(Dataset):
    """
    Dataset for learning inter-beat features using multi-beat chunks (3-5 seconds).
    Does NOT use label cycle CSV - instead extracts fixed-length chunks.
    Includes augmentation: time-stretching and sliding window.
    """
    def __init__(self, identifiers, groups, signal_type='scg', 
                 chunk_duration=3.0, window_stride=1.5,
                 data_path='data', config_path='data_label/label_output',
                 label_path='data_label/label_cycle',
                 bpm_range=(55, 120), bpm_step=5, exercise=False):
        """
        Args:
            identifiers (list): User ID list
            groups (list): Device group list
            signal_type (str): 'scg' or 'gcg'
            chunk_duration (float): Duration of each chunk in seconds (e.g., 3.0 or 5.0)
            window_stride (float): Stride for sliding window in seconds
            data_path (str): Root data directory
            config_path (str): Config directory
            label_path (str): Label directory for cycle alignment
            bpm_range (tuple): (min_bpm, max_bpm) for time-stretching augmentation
            bpm_step (int): Step size for BPM augmentation
            exercise (bool): Whether to load exercise data
        """
        self.segments = []
        self.subject_data = {}
        self.chunk_duration = chunk_duration
        self.window_stride = window_stride
        self.bpm_range = bpm_range
        self.bpm_step = bpm_step
        self.signal_type = signal_type

        for identifier in identifiers:
            for group in groups:
                if exercise:
                    group_name = group + '_exercise'
                else:
                    group_name = group
                    
                print(f"\nProcessing {identifier} {group_name} (chunk-based, inter-beat learning)...")
                
                # 1. Load config
                config_file = os.path.join(config_path, identifier, f"{identifier}_{group_name}_config.json")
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
                
                print(f"Target fs: {fs_target}, Chunk duration: {chunk_duration}s")
                
                # 2. Load signals
                if signal_type == 'scg':
                    target_path = os.path.join(data_path, identifier, f"{identifier}_{group_name}_acc.txt")
                elif signal_type == 'gcg':
                    target_path = os.path.join(data_path, identifier, f"{identifier}_{group_name}_gyro.txt")
                else:
                    raise ValueError("signal_type must be 'scg' or 'gcg'")
                    
                wav_path = os.path.join(data_path, identifier, f"{identifier}_{group_name}.wav")
                
                if not (os.path.exists(target_path) and os.path.exists(wav_path)):
                    print(f"Missing data for {identifier} {group_name}")
                    continue
                
                # Load target signal (SCG/GCG)
                if signal_type == 'scg':
                    target_signal = np.loadtxt(target_path, delimiter=',')[:, 3]
                elif signal_type == 'gcg':
                    target_signal = np.loadtxt(target_path, delimiter=',')[:, 2]
                
                # Load in-ear PCG
                fs, inearpcg = wavfile.read(wav_path)
                if inearpcg.ndim > 1:
                    ch = 0 if inear_channel == 'l' else 1
                    inearpcg_channels = inearpcg[:, ch]
                    print(f"In-ear has {inearpcg.shape[1]} channels, taking {'RIGHT' if inear_channel == 'r' else 'LEFT'} channel.")
                else:
                    inearpcg_channels = inearpcg
                    print("In-ear has 1 channel")
                
                # 3. Resample to target fs
                if signal_type == 'scg':
                    target_signal = resample(target_signal, int(len(target_signal) * fs_target / fs_scg))
                elif signal_type == 'gcg':
                    target_signal = resample(target_signal, int(len(target_signal) * fs_target / fs_gcg))
                    
                inearpcg_channels = resample(inearpcg_channels, int(len(inearpcg_channels) * fs_target / fs_inearpcg))
                
                # 4. Apply cutoff and align
                min_len = min(len(target_signal), len(inearpcg_channels))
                if signal_type == 'scg':
                    target_signal = target_signal[cutoff_points['scg']:min_len]
                elif signal_type == 'gcg':
                    target_signal = target_signal[cutoff_points['gcg']:min_len]
                    
                inearpcg_channels = inearpcg_channels[cutoff_points['left']:min_len]
                
                min_len = min(len(target_signal), len(inearpcg_channels))
                target_signal = target_signal[:min_len]
                inearpcg_channels = inearpcg_channels[:min_len]
                
                # 5. Apply valid range mask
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
                
                print(f"Valid signal length: {len(target_signal)} samples, {len(target_signal) / fs_target:.2f} seconds")
                                
                # 7. Extract chunks with sliding window
                chunk_samples = int(chunk_duration * fs_target)
                stride_samples = int(window_stride * fs_target)
                
                chunks = []
                valid_length = len(target_signal)
                
                # Sliding window extraction
                for start_idx in range(0, valid_length - chunk_samples + 1, stride_samples):
                    end_idx = start_idx + chunk_samples
                    
                    inear_chunk = inearpcg_channels[start_idx:end_idx]
                    target_chunk = target_signal[start_idx:end_idx]
                    
                    if len(inear_chunk) == chunk_samples and len(target_chunk) == chunk_samples:
                        chunks.append((inear_chunk, target_chunk))
                
                print(f"Extracted {len(chunks)} chunks with sliding window (stride={window_stride}s)")
                
                # 8. Apply time-stretching augmentation (BPM variation)
                bpm_list = list(range(bpm_range[0], bpm_range[1] + 1, bpm_step))
                bpm_ref = 75  # reference BPM (no stretching)
                
                subject_segments = []
                for inear_chunk, target_chunk in chunks:
                    for bpm in bpm_list:
                        # Calculate stretch factor
                        stretch_factor = bpm_ref / bpm
                        
                        # Apply time stretching
                        new_len = int(len(inear_chunk) * stretch_factor)
                        
                        # Use interpolation for stretching
                        old_indices = np.linspace(0, len(inear_chunk) - 1, len(inear_chunk))
                        new_indices = np.linspace(0, len(inear_chunk) - 1, new_len)
                        
                        inear_stretched = np.interp(new_indices, old_indices, inear_chunk)
                        target_stretched = np.interp(new_indices, old_indices, target_chunk)
                        
                        # Pad or trim to original chunk length
                        if len(inear_stretched) > chunk_samples:
                            # Trim from center
                            trim_start = (len(inear_stretched) - chunk_samples) // 2
                            inear_stretched = inear_stretched[trim_start:trim_start + chunk_samples]
                            target_stretched = target_stretched[trim_start:trim_start + chunk_samples]
                        elif len(inear_stretched) < chunk_samples:
                            # Pad with zeros
                            pad_total = chunk_samples - len(inear_stretched)
                            pad_left = pad_total // 2
                            pad_right = pad_total - pad_left
                            inear_stretched = np.pad(inear_stretched, (pad_left, pad_right), mode='constant')
                            target_stretched = np.pad(target_stretched, (pad_left, pad_right), mode='constant')
                        
                        # Add to segments
                        subject_segments.append((
                            torch.tensor(inear_stretched, dtype=torch.float32),
                            torch.tensor(target_stretched, dtype=torch.float32),
                            {'identifier': identifier, 'group': group_name, 'bpm': bpm, 'chunk_duration': chunk_duration}
                        ))
                
                subj_key = f"{identifier}_{group_name}"
                self.subject_data[subj_key] = subject_segments
                self.segments.extend(subject_segments)
                print(f"Processed {identifier}_{group_name}: {len(subject_segments)} augmented chunks (with BPM stretching)")
        
        print(f"\nTotal dataset size: {len(self.segments)} samples")
    
    def __len__(self):
        return len(self.segments)
    
    def __getitem__(self, idx):
        return self.segments[idx]
    
    def get_subjects(self):
        return list(self.subject_data.keys())
    
    def get_data_for_subject(self, subject):
        return self.subject_data.get(subject, [])
    
    def get_data_except_subject(self, subject):
        data = []
        for subj, segments in self.subject_data.items():
            if subj != subject:
                data.extend(segments)
        return data

class MultiSignalAugmentDataset(Dataset):
    def __init__(self, identifiers, groups, signal_type='scg', data_path='data', config_path='data_label/label_output', label_path='data_label/label_cycle',
                 cycle_num=200, window_size=400, window_stride=400, bpm_range=(55, 120), bpm_step=5, num_noisy=0, noise_snr_range=(0, 20)):
        """
        Data augmentation dataset: overlapping, stretching, noising.
        Args are the same as MultiSignalSegmentDataset, plus augmentation params.
        """
        self.segments = []
        self.subject_data = {}
        self.window_size = window_size
        self.window_stride = window_stride
        self.bpm_range = bpm_range
        self.bpm_step = bpm_step
        self.num_noisy = num_noisy
        self.noise_snr_range = noise_snr_range

        for identifier in identifiers:
            for group in groups:
                print(f"\nProcessing {identifier} {group} (augmentation)...")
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

                # 2. 读取信号
                if signal_type == 'scg':
                    target_path = os.path.join(data_path, identifier, f"{identifier}_{group}_acc.txt")
                elif signal_type == 'gcg':
                    target_path = os.path.join(data_path, identifier, f"{identifier}_{group}_gyro.txt")
                else:
                    raise ValueError("signal_type must be 'scg' or 'gcg'")
                wav_path = os.path.join(data_path, identifier, f"{identifier}_{group}.wav")
                # ecg_path = os.path.join(data_path, identifier, f"{identifier}_{group}_ecg.csv")
                if not (os.path.exists(target_path) and os.path.exists(wav_path)):
                    print(f"Missing data for {identifier} {group}")
                    continue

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

                # 重采样
                target_signal = resample(target_signal, int(len(target_signal) * fs_target / fs_scg))
                inearpcg_channels = resample(inearpcg_channels, int(len(inearpcg_channels) * fs_target / fs_inearpcg))

                # 截取最短长度
                min_len = min(len(target_signal), len(inearpcg_channels))
                if signal_type == 'scg':
                    target_signal = target_signal[cutoff_points['scg']:min_len]
                elif signal_type == 'gcg':
                    target_signal = target_signal[cutoff_points['gcg']:min_len]
                inearpcg_channels = inearpcg_channels[cutoff_points['left']:min_len]
                min_len = min(len(target_signal), len(inearpcg_channels))
                target_signal = target_signal[:min_len]
                inearpcg_channels = inearpcg_channels[:min_len]

                # 有效区间掩码
                valid_mask = np.zeros(min_len, dtype=bool)
                for start, end in valid_ranges:
                    valid_mask[start:end + 1] = True
                target_signal = bandpass_filter(target_signal, 5, 45, fs_target)
                inearpcg_channels = bandpass_filter(inearpcg_channels, 5, 45, fs_target)
                target_signal = target_signal[valid_mask]
                inearpcg_channels = inearpcg_channels[valid_mask]
                target_signal = normalize(target_signal)
                inearpcg_channels = normalize(inearpcg_channels)

                # 3. 滑窗分帧（overlapping）基于label分段
                label_file = os.path.join(label_path, identifier, f"{identifier}_{group}_cycle_segments.csv")
                frames = []
                if not os.path.exists(label_file):
                    print(f"Label file not found: {label_file}")
                    continue
                label_df = pd.read_csv(label_file)
                for i, row in label_df.iterrows():
                    if i >= cycle_num:
                        break  # 仅处理前60个标签
                    # 选择信号类型
                    if signal_type == 'scg':
                        start = int(row['scg_start']) + distance_R_AO
                        end = int(row['scg_end']) + distance_R_AO
                        signal_seg = target_signal[start:end]
                    elif signal_type == 'gcg':
                        start = int(row['gcg_start']) + distance_R_AO
                        end = int(row['gcg_end']) + distance_R_AO
                        signal_seg = target_signal[start:end]
                    # in-ear PCG segment
                    if 'left_inearpcg_start' in row:
                        left_start = int(row['left_inearpcg_start']) + distance_R_S1
                        left_end = int(row['left_inearpcg_end']) + distance_R_S1
                        right_start = int(row['right_inearpcg_start']) + distance_R_S1
                        right_end = int(row['right_inearpcg_end']) + distance_R_S1
                    else:
                        left_start = int(row['left_start']) + distance_R_S1
                        left_end = int(row['left_end']) + distance_R_S1
                        right_start = int(row['right_start']) + distance_R_S1
                        right_end = int(row['right_end']) + distance_R_S1
                    if inear_channel == 'r':
                        inearpcg_seg = inearpcg_channels[right_start:right_end]
                        inear_abs_start = right_start
                    else:
                        inearpcg_seg = inearpcg_channels[left_start:left_end]
                        inear_abs_start = left_start
                    if len(inearpcg_seg) != window_size or len(signal_seg) != window_size:
                        continue
                    # 在每个segment上滑窗
                    seg_len = len(signal_seg)
                    for win_start in range(0, seg_len - window_size + 1, window_stride):
                        win_end = win_start + window_size
                        frame_target = signal_seg[win_start:win_end]
                        frame_inear = inearpcg_seg[win_start:win_end]
                        # Absolute indices in the original signals
                        abs_target_start = start + win_start
                        abs_inear_start = inear_abs_start + win_start
                        if len(frame_target) == window_size and len(frame_inear) == window_size:
                            frames.append((frame_inear, frame_target, abs_inear_start, abs_target_start))

                # 4. Stretching (bpm)
                bpm_list = list(range(bpm_range[0], bpm_range[1]+1, bpm_step))
                bpm_ref = 75  # reference bpm for original frame
                subject_segments = []
                for frame_inear, frame_target, abs_inear_start, abs_target_start in frames:
                    for bpm in bpm_list:
                        stretch_ratio = bpm_ref / bpm
                        if stretch_ratio < 1.0:
                            orig_len = int(window_size / stretch_ratio)
                            # Get longer window from original signals using absolute indices
                            inear_abs_end = abs_inear_start + window_size
                            target_abs_end = abs_target_start + window_size
                            # Anchor at 1/4 of the original window
                            anchor = window_size // 4
                            # Center the longer window at anchor point
                            inear_anchor = abs_inear_start + anchor
                            target_anchor = abs_target_start + anchor
                            inear_long_start = max(0, inear_anchor - orig_len // 2)
                            inear_long_end = inear_long_start + orig_len
                            target_long_start = max(0, target_anchor - orig_len // 2)
                            target_long_end = target_long_start + orig_len
                            # Check bounds
                            if inear_long_end > len(inearpcg_channels) or target_long_end > len(target_signal):
                                continue
                            frame_inear_long = inearpcg_channels[inear_long_start:inear_long_end]
                            frame_target_long = target_signal[target_long_start:target_long_end]
                            x = np.arange(orig_len)
                            x_new = np.linspace(0, orig_len - 1, window_size)
                            frame_inear_stretch = interp1d(x, frame_inear_long, kind='cubic')(x_new)
                            frame_target_stretch = interp1d(x, frame_target_long, kind='cubic')(x_new)
                        else:
                            # Normal or slower bpm, just stretch as before
                            x = np.arange(window_size)
                            new_len = int(window_size * stretch_ratio)
                            if new_len < 32:
                                continue
                            x_new = np.linspace(0, window_size - 1, new_len)
                            frame_inear_stretch = interp1d(x, frame_inear, kind='cubic')(x_new)
                            frame_target_stretch = interp1d(x, frame_target, kind='cubic')(x_new)
                            # If longer than window_size, crop using anchor at 1/4
                            if len(frame_inear_stretch) > window_size:
                                anchor = len(frame_inear_stretch) // 4
                                start = max(0, anchor - window_size // 2)
                                end = start + window_size
                                if end > len(frame_inear_stretch):
                                    end = len(frame_inear_stretch)
                                    start = end - window_size
                                frame_inear_stretch = frame_inear_stretch[start:end]
                                frame_target_stretch = frame_target_stretch[start:end]
                            elif len(frame_inear_stretch) < window_size:
                                continue

                        # 5. Noising
                        if num_noisy == 0:
                            sample = (
                                torch.tensor(frame_inear_stretch, dtype=torch.float32),
                                torch.tensor(frame_target_stretch, dtype=torch.float32),
                                bpm
                            )
                            self.segments.append(sample)
                            subject_segments.append(sample)
                        for _ in range(num_noisy):
                            inear_noisy = self.add_noise(frame_inear_stretch, noise_snr_range)
                            target_noisy = self.add_noise(frame_target_stretch, noise_snr_range)
                            sample = (
                                torch.tensor(inear_noisy, dtype=torch.float32),
                                torch.tensor(target_noisy, dtype=torch.float32),
                                bpm
                            )
                            self.segments.append(sample)
                            subject_segments.append(sample)
                subj_key = f"{identifier}_{group}"
                self.subject_data[subj_key] = subject_segments
                print(f"Processed {identifier}_{group}: {len(self.segments)} augmented samples so far.")
    def get_subjects(self):
        return list(self.subject_data.keys())

    def get_data_for_subject(self, subject):
        return self.subject_data.get(subject, [])

    def get_data_except_subject(self, subject):
        data = []
        for subj, segments in self.subject_data.items():
            if subj != subject:
                data.extend(segments)
        return data

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        return self.segments[idx]

    @staticmethod
    def add_noise(frame, snr_range=(0, 20)):
        snr_db = np.random.uniform(*snr_range)
        signal_power = np.mean(frame ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.random.normal(0, np.sqrt(noise_power), frame.shape)
        return frame + noise
    
class MultiSignalSegmentDataset(Dataset):
    def __init__(self, identifiers, groups, signal_type='scg', segment_length=400, data_path='data', config_path='data_label/label_output', label_path='data_label/label_cycle', cycle_num=200, exercise=False):
        """
        Args:
            data_path (str): 根数据目录，如 'data'
            config_path (str): 标签和配置目录，如 'data_label/label_output'
            label_path (str): 标签目录，如 'data_label/label_cycle'
            identifiers (list): 用户ID列表
            groups (list): 分组名列表
            signal_type (str): 'scg' 或 'gcg'
        """
        self.segments = []
        self.subject_data = {}

        for identifier in identifiers:
            for group in groups:
                if exercise:
                    group = group + '_exercise'
                # pdb.set_trace()
                print(f"\nProcessing {identifier} {group}...")
                # 1. 读取 config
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
                print("Configuration parameters loaded.")
                # print(config)

                # 2. 读取信号
                if signal_type == 'scg':
                    target_path = os.path.join(data_path, identifier, f"{identifier}_{group}_acc.txt")
                elif signal_type == 'gcg':
                    target_path = os.path.join(data_path, identifier, f"{identifier}_{group}_gyro.txt")
                else:
                    raise ValueError("signal_type must be 'scg' or 'gcg'")
                wav_path = os.path.join(data_path, identifier, f"{identifier}_{group}.wav")
                if not (os.path.exists(target_path) and os.path.exists(wav_path)):
                    print(f"Missing data for {identifier} {group}")
                    continue

                # ECG
                # ecg_df = pd.read_csv(ecg_path)
                # ecg = ecg_df['ecg'].values
                # print(f"Duration of ECG signal: {len(ecg) / fs_ecg} seconds")
                # SCG/GCG
                if signal_type == 'scg':
                    target_signal = np.loadtxt(target_path, delimiter=',')[:, 3]
                elif signal_type == 'gcg':
                    target_signal = np.loadtxt(target_path, delimiter=',')[:, 2]
                # in-ear PCG
                fs, inearpcg = wavfile.read(wav_path)
                if inearpcg.ndim > 1:
                    # inearpcg_channels = np.mean(inearpcg, axis=1)  # Convert to mono by averaging channels
                    # print('Averaging out channels to mono.')
                    ch = 0 if inear_channel == 'l' else 1
                    inearpcg_channels = inearpcg[:, ch]
                    print(f"In-ear has {inearpcg.shape[1]} channels, taking {'RIGHT' if inear_channel == 'r' else 'LEFT'} channel.")
                else:
                    inearpcg_channels = inearpcg
                    print("In-ear has 1 channel")

                # 重采样
                target_signal = resample(target_signal, int(len(target_signal) * fs_target / fs_scg))
                inearpcg_channels = resample(inearpcg_channels, int(len(inearpcg_channels) * fs_target / fs_inearpcg))
                # ecg = resample(ecg, int(len(ecg) * fs_target / fs_ecg))

                # 截取最短长度
                min_len = min(len(target_signal), len(inearpcg_channels))
                if signal_type == 'scg':
                    target_signal = target_signal[cutoff_points['scg']:min_len]
                # ecg = ecg[cutoff_points['ecg']:min_len]
                elif signal_type == 'gcg':
                    target_signal = target_signal[cutoff_points['gcg']:min_len]
                inearpcg_channels = inearpcg_channels[cutoff_points['left']:min_len]

                min_len = min(len(target_signal), len(inearpcg_channels))
                target_signal = target_signal[:min_len]
                # ecg = ecg[:min_len]
                inearpcg_channels = inearpcg_channels[:min_len]

                # 有效区间掩码
                valid_mask = np.zeros(min_len, dtype=bool)
                for start, end in valid_ranges:
                    valid_mask[start:end + 1] = True
                target_signal = bandpass_filter(target_signal, 5, 45, fs_target)
                inearpcg_channels = bandpass_filter(inearpcg_channels, 5, 45, fs_target)
                target_signal = target_signal[valid_mask]
                # ecg = ecg[valid_mask]
                inearpcg_channels = inearpcg_channels[valid_mask]
                # print(f"Length after filtering: {len(target_signal)} samples, {len(target_signal) / fs_target / 60:.2f} minutes")

                # 归一化
                target_signal = normalize(target_signal)
                # ecg = normalize(ecg)
                inearpcg_channels = normalize(inearpcg_channels)

                # 3. 读取label
                label_file = os.path.join(label_path, identifier, f"{identifier}_{group}_cycle_segments.csv")
                if not os.path.exists(label_file):
                    print(f"Label file not found: {label_file}")
                    continue
                label_df = pd.read_csv(label_file)

                subject_segments = []
                for i, row in label_df.iterrows():
                    if i >= cycle_num:
                        break # 仅处理前60个标签
                    # 选择信号类型f
                    if signal_type == 'scg':
                        start = int(row['scg_start']) + distance_R_AO
                        end = int(row['scg_end']) + distance_R_AO
                        signal_seg = target_signal[start:end]
                    elif signal_type == 'gcg':
                        start = int(row['gcg_start']) + distance_R_AO
                        end = int(row['gcg_end']) + distance_R_AO
                        signal_seg = target_signal[start:end]
                    
                    # in-ear PCG segment
                    # Try columns with 'inearpcg' first, fallback to columns without 'inearpcg'
                    if 'left_inearpcg_start' in row:
                        left_start = int(row['left_inearpcg_start']) + distance_R_S1
                        left_end = int(row['left_inearpcg_end']) + distance_R_S1
                        right_start = int(row['right_inearpcg_start']) + distance_R_S1
                        right_end = int(row['right_inearpcg_end']) + distance_R_S1
                    else:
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
                    # assert len(inearpcg_seg) == len(signal_seg)

                    # if len(signal_seg) == segment_length:
                    #     # 转为tensor
                    #     subject_segments.append((
                    #         torch.tensor(inearpcg_seg, dtype=torch.float32),
                    #         torch.tensor(signal_seg, dtype=torch.float32),
                    #         [left_start, left_end, start, end]
                    #     ))
                    # if segment_length > len(signal_seg):
                    #     pad = (segment_length - len(signal_seg)) // 2
                    #     if signal_type == 'scg':
                    #         start = int(row['scg_start']) + distance_R_AO - pad
                    #         end = int(row['scg_end']) + distance_R_AO + pad
                    #         signal_seg = target_signal[start:end]
                    #     elif signal_type == 'gcg':
                    #         start = int(row['gcg_start']) + distance_R_AO - pad
                    #         end = int(row['gcg_end']) + distance_R_AO
                    #         signal_seg = target_signal[start:end]
                        
                        # # in-ear PCG segment
                        # left_start = int(row['left_start']) + distance_R_S1
                        # left_end = int(row['left_end']) + distance_R_S1
                        # right_start = int(row['right_start']) + distance_R_S1
                        # right_end = int(row['right_end']) + distance_R_S1
                        # if inear_channel == 'r':
                        #     inearpcg_seg = inearpcg_channels[right_start:right_end]
                        # else:
                        #     inearpcg_seg = inearpcg_channels[left_start:left_end]
                        # if len(inearpcg_seg) != len(signal_seg):
                        #     continue
                    # 转为tensor
                    subject_segments.append((
                        torch.tensor(inearpcg_seg, dtype=torch.float32),
                        torch.tensor(signal_seg, dtype=torch.float32),
                        [left_start, left_end, start, end]
                    ))
                print(f"Processed segment for {identifier}_{group}: {len(subject_segments)} samples")
                # breakpoint()
                self.subject_data[f"{identifier}_{group}"] = subject_segments
                self.segments.extend(subject_segments)
    
    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        return self.segments[idx]

    def get_subjects(self):
        return list(self.subject_data.keys())

    def get_data_for_subject(self, subject):
        return self.subject_data.get(subject, [])

    def get_data_except_subject(self, subject):
        data = []
        for subj, segments in self.subject_data.items():
            if subj != subject:
                data.extend(segments)
        return data

class UnpairedCycleGANDataset(Dataset):
    """Dataset producing unpaired (I, S) training samples for CycleGAN.

    Usage patterns:
    - If you have a prebuilt list of segments (from MultiSignalSegmentDataset.get_data_except_subject(subject)),
      pass that list as `segments_list`. Each element may be a tuple/list where the first two elements
      are (inear_segment, target_segment) and can be numpy arrays or torch tensors.

    - Alternatively pass explicit `inear_pool` and `scg_pool` as lists/arrays/tensors.

    The dataset returns items shaped (1, 512) for each signal so that a DataLoader
    with default stacking yields batches shaped (batch_size, 1, 512), which is what the model expects.
    """
    def __init__(self, segments_list=None, inear_pool=None, scg_pool=None, random_pairs=True, seed=None):
        super().__init__()
        import random
        import torch

        self.random = random_pairs
        if seed is not None:
            random.seed(seed)

        # Build pools from segments_list if provided
        if segments_list is not None:
            self.inear_pool = []
            self.scg_pool = []
            for item in segments_list:
                # Handle multiple formats: (inear, scg, ...), dicts, or simple tuples
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    a, b = item[0], item[1]
                elif isinstance(item, dict) and 'inear' in item and 'target' in item:
                    a, b = item['inear'], item['target']
                else:
                    # skip unknown format
                    continue

                # convert to torch tensors and ensure shape (1, L)
                a_t = torch.as_tensor(a, dtype=torch.float32)
                b_t = torch.as_tensor(b, dtype=torch.float32)
                if a_t.dim() == 1:
                    a_t = a_t.unsqueeze(0)
                if b_t.dim() == 1:
                    b_t = b_t.unsqueeze(0)
                self.inear_pool.append(a_t)
                self.scg_pool.append(b_t)

        else:
            # use provided separate pools
            import torch as _torch
            def _prepare_pool(pool):
                out = []
                if pool is None:
                    return out
                for x in pool:
                    t = _torch.as_tensor(x, dtype=_torch.float32)
                    if t.dim() == 1:
                        t = t.unsqueeze(0)
                    out.append(t)
                return out
            self.inear_pool = _prepare_pool(inear_pool or [])
            self.scg_pool = _prepare_pool(scg_pool or [])

        if len(self.inear_pool) == 0 or len(self.scg_pool) == 0:
            raise ValueError("UnpairedCycleGANDataset requires non-empty inear and scg pools")

    def __len__(self):
        # Length is max of both pools so sampling covers both pools
        return max(len(self.inear_pool), len(self.scg_pool))

    def __getitem__(self, idx):
        import random
        # pick from inear pool deterministically, pick scg randomly if random_pairs
        i = idx % len(self.inear_pool)
        if self.random:
            j = random.randrange(len(self.scg_pool))
        else:
            j = idx % len(self.scg_pool)
        return self.inear_pool[i], self.scg_pool[j]

    @staticmethod
    def collate_fn(batch):
        """Collate function that stacks (inear, scg) pairs into tensors of shape (B,1,L)."""
        import torch
        inear = torch.stack([item[0] for item in batch], dim=0)
        scg = torch.stack([item[1] for item in batch], dim=0)
        return inear, scg

# Example of usage (in train_gan.py):
# train_segments = train_dataset.get_data_except_subject(subject)  # returns list of (inear, scg, info) or (inear, scg)
# dataset = UnpairedCycleGANDataset(segments_list=train_segments, random_pairs=True, seed=42)
# loader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=UnpairedCycleGANDataset.collate_fn)
