import os
import pandas as pd
import numpy as np
import wave
import sys
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import scipy.signal as signal
from scipy.signal import butter, filtfilt
from scipy.io.wavfile import write
import librosa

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

def compute_log_mel_spectrogram(signal, sr=1000, n_fft=1024, hop_length=32, n_mels=64, target_frames=64, fmin=0.5, fmax=100):
    # Compute STFT
    stft = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length, window='hann')
    
    # Convert to power spectrogram
    power_spec = np.abs(stft) ** 2
    
    # Convert to mel spectrogram
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    mel_spec = np.dot(mel_basis, power_spec)
    
    # Convert to log scale
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Normalize to [0, 1]
    log_mel_spec = (log_mel_spec - log_mel_spec.min()) / (log_mel_spec.max() - log_mel_spec.min())
    
    # Ensure the spectrogram has the desired number of time frames
    if log_mel_spec.shape[1] < target_frames:
        # Pad with zeros if too few frames
        padding = target_frames - log_mel_spec.shape[1]
        log_mel_spec = np.pad(log_mel_spec, ((0, 0), (0, padding)), mode='constant')
    elif log_mel_spec.shape[1] > target_frames:
        # Trim if too many frames
        log_mel_spec = log_mel_spec[:, :target_frames]
    
    return log_mel_spec

def create_overlapping_segments(signal, segment_length=2000, overlap=0.75):
    hop_length = int(segment_length * (1 - overlap))
    num_segments = (len(signal) - segment_length) // hop_length + 1
    
    segments = []
    for i in range(num_segments):
        start_idx = i * hop_length
        end_idx = start_idx + segment_length
        segments.append(signal[start_idx:end_idx])
    
    return segments



class DenoisingUNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=1):
        super(DenoisingUNet, self).__init__()
        
        # Encoder
        self.enc1 = self.conv_block(in_channels, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)
        
        # Decoder
        self.dec4 = self.upconv_block(512, 256)
        self.dec3 = self.upconv_block(256, 128)
        self.dec2 = self.upconv_block(128, 64)
        self.dec1 = nn.Conv2d(64, out_channels, kernel_size=1)
        
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.1)
        
    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def upconv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x) # x.shape: torch.Size([1, 2, 64, 64]) # enc1.shape: torch.Size([1, 64, 64, 64])
        enc2 = self.enc2(self.pool(enc1)) 
        enc2 = self.dropout(enc2)
        enc3 = self.enc3(self.pool(enc2))
        enc3 = self.dropout(enc3)
        enc4 = self.enc4(self.pool(enc3))
        enc4 = self.dropout(enc4)
        
        # Decoder
        dec4 = self.dec4(enc4)
        dec3 = self.dec3(dec4 + enc3)
        dec2 = self.dec2(dec3 + enc2)
        dec1 = self.dec1(dec2 + enc1)
        
        return dec1

def custom_collate_fn(batch):
    pcg_signals, scg_signals = zip(*batch)
    pcg_signals = pad_sequence(pcg_signals, batch_first=True, padding_value=0)
    scg_signals = pad_sequence(scg_signals, batch_first=True, padding_value=0)
    return pcg_signals, scg_signals

if __name__ == "__main__":
    # Input and output file paths
    directory = "data"
    left_filename = "processed_left_Erbs"
    right_filename = "processed_right_Erbs"
    left_input_path = os.path.join(directory, f"{left_filename}.wav")
    right_input_path = os.path.join(directory, f"{right_filename}.wav")
    output_path = os.path.join(directory, "preprocessed", "denoised_output.wav")
    spectrogram_output_dir = os.path.join(directory, "preprocessed", "spectrograms")
    os.makedirs(spectrogram_output_dir, exist_ok=True)

    # Function to load and preprocess a single channel (left or right ear)
    def load_and_preprocess(input_path, target_fs=1000):
        try:
            with wave.open(input_path, "rb") as wav_file:
                n_channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()
                frame_rate = wav_file.getframerate()
                n_frames = wav_file.getnframes()
                pcm_data = wav_file.readframes(n_frames)
        except FileNotFoundError:
            print(f"Error: Input file not found: {input_path}")
            sys.exit(1)

        # Convert PCM data to numpy array
        signal_data = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32)

        # Downsample to 1 kHz if necessary
        if frame_rate != target_fs:
            signal_data = signal.resample(signal_data, int(len(signal_data) * target_fs / frame_rate))

        # Apply bandpass filter (0.5-50 Hz) + normalize
        filtered_signal = bandpass_filter(signal_data, 0.5, 50, target_fs)
        preprocessed_signal = (filtered_signal - np.mean(filtered_signal)) / np.std(filtered_signal)
        
        # Plot the original and preprocessed signals in two subplots
        plt.figure(figsize=(72, 24))

        # Original signal
        plt.subplot(2, 1, 1)
        plt.plot(signal_data, label="Original Signal", color="blue", alpha=0.7)
        plt.title("Original Signal")
        plt.xlabel("Sample Index")
        plt.ylabel("Amplitude")
        plt.grid()

        # Preprocessed signal
        plt.subplot(2, 1, 2)
        plt.plot(preprocessed_signal, label="Preprocessed Signal", color="green", alpha=0.7)
        plt.title("Preprocessed Signal")
        plt.xlabel("Sample Index")
        plt.ylabel("Amplitude")
        plt.grid()

        # Save and show the plot
        plt.tight_layout()
        plt.savefig(os.path.join(spectrogram_output_dir, f"signal_plot_{os.path.basename(input_path)}.png"))
        plt.show()

        return preprocessed_signal

    # Load and preprocess signals for both ears
    left_signal = load_and_preprocess(left_input_path)
    right_signal = load_and_preprocess(right_input_path)
    min_length = min(len(left_signal), len(right_signal))
    left_signal = left_signal[:min_length]
    right_signal = right_signal[:min_length]

    # Segment the signals into 2s windows with 1.5s overlap
    segment_length = 1000 * 5  # 2 seconds
    overlap = 0.75
    hop_length = int(segment_length * (1 - overlap))
    left_segments = create_overlapping_segments(left_signal, segment_length=segment_length, overlap=overlap)
    right_segments = create_overlapping_segments(right_signal, segment_length=segment_length, overlap=overlap)

    # Initialize the UNet model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DenoisingUNet(in_channels=2, out_channels=1).to(device)
    model.eval()  # Set the model to evaluation mode
    
    # Process each segment
    denoised_spectrograms = []
    reconstructed_signal = np.zeros(len(left_signal))  # Initialize the reconstructed signal
    overlap_count = np.zeros(len(left_signal))  # To handle overlapping parts

    for idx, (left_segment, right_segment) in enumerate(
        tqdm(zip(left_segments, right_segments), desc="Processing segments", total=len(left_segments))
    ):
        # Compute log-mel spectrograms for both ears
        left_log_mel_spec = compute_log_mel_spectrogram(left_segment, sr=1000, n_fft=1024, hop_length=32, n_mels=64)
        right_log_mel_spec = compute_log_mel_spectrogram(right_segment, sr=1000, n_fft=1024, hop_length=32, n_mels=64)
        # plt.imsave(os.path.join(spectrogram_output_dir, f"left_spectrogram_{idx}.png"), left_log_mel_spec, cmap="viridis")
        # plt.imsave(os.path.join(spectrogram_output_dir, f"right_spectrogram_{idx}.png"), right_log_mel_spec, cmap="viridis")

        # Stack spectrograms for both ears
        input_spectrogram = np.stack([left_log_mel_spec, right_log_mel_spec], axis=0)  # Shape: (2, 64, 64)
        input_spectrogram = input_spectrogram / np.max(input_spectrogram)
        plt.imsave(os.path.join(spectrogram_output_dir, f"input_spectrogram_{idx}.png"), input_spectrogram[0], cmap="viridis")

        # Convert to tensor and add batch dimension
        input_tensor = torch.tensor(input_spectrogram, dtype=torch.float32).unsqueeze(0).to(device)

        # Denoise using UNet
        with torch.no_grad():
            output_tensor = model(input_tensor)

        # Convert output tensor to numpy array
        denoised_spectrogram = output_tensor.squeeze(0).cpu().numpy()  # Shape: (1, 64, 64)
        denoised_spectrograms.append(denoised_spectrogram)

        # Save input and denoised spectrograms as images
        plt.imsave(os.path.join(spectrogram_output_dir, f"denoised_spectrogram_{idx}.png"), denoised_spectrogram[0], cmap="viridis")

        # # Reconstruct the denoised signal
        # start_idx = idx * hop_length
        # end_idx = start_idx + segment_length
        # denoised_segment = np.mean(denoised_spectrogram, axis=0)  # Average across frequency axis
        # reconstructed_signal[start_idx:end_idx] += denoised_segment
        # overlap_count[start_idx:end_idx] += 1

    # # Handle overlapping parts by averaging
    # reconstructed_signal = reconstructed_signal / np.maximum(overlap_count, 1)
    # reconstructed_signal = (reconstructed_signal / np.max(np.abs(reconstructed_signal)) * 32767).astype(np.int16)  # Normalize

    # # Save the denoised signal as a .wav file
    # write(output_path, 1000, reconstructed_signal)
    # print(f"Denoised audio saved to {output_path}")
    # print(f"Spectrogram images saved to {spectrogram_output_dir}")