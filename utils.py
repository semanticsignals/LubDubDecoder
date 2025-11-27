import numpy as np
import scipy.signal
from scipy.stats import pearsonr
from scipy.signal import butter, filtfilt, resample
import torch
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn

from scipy.stats import pearsonr

def custom_collate_fn(batch):
    inearpcg_signals, pcg_signals, scg_signals, gcg_signals, ecg_signals, bcg_signals = zip(*batch)
    inearpcg_signals = pad_sequence(inearpcg_signals, batch_first=True, padding_value=0)
    pcg_signals = pad_sequence(pcg_signals, batch_first=True, padding_value=0)
    scg_signals = pad_sequence(scg_signals, batch_first=True, padding_value=0)
    gcg_signals = pad_sequence(gcg_signals, batch_first=True, padding_value=0)
    ecg_signals = pad_sequence(ecg_signals, batch_first=True, padding_value=0)
    bcg_signals = pad_sequence(bcg_signals, batch_first=True, padding_value=0)
    return inearpcg_signals, pcg_signals, scg_signals, gcg_signals, ecg_signals, bcg_signals

def collate_fn_processed(batch):
    inearpcg_signals, target_signals, info = zip(*batch)
    inearpcg_signals = pad_sequence(inearpcg_signals, batch_first=True, padding_value=0)
    target_signals = pad_sequence(target_signals, batch_first=True, padding_value=0)
    return inearpcg_signals, target_signals, info

def collate_fn_physionet(batch):
    inearpcg_signals, scg_signals, ecg_signals, _ = zip(*batch)
    inearpcg_signals = pad_sequence(inearpcg_signals, batch_first=True, padding_value=0)
    scg_signals = pad_sequence(scg_signals, batch_first=True, padding_value=0)
    ecg_signals = pad_sequence(ecg_signals, batch_first=True, padding_value=0)
    return inearpcg_signals, scg_signals, ecg_signals, _

def collate_fn_info(batch):
    inearpcg, scg, info = zip(*batch)
    inearpcg = torch.stack(inearpcg)
    scg = torch.stack(scg)
    info = list(info)  # Now info is a list of [start_inearpcg_idx, ...] per sample
    return inearpcg, scg, info
    
def compute_similarity_score(groundtruth, prediction):
    scores = []
    for gt, pred in zip(groundtruth, prediction):
        score, _ = pearsonr(gt.flatten(), pred.flatten())
        scores.append(score)
    return sum(scores) / len(scores)  # Average similarity score

def compute_spectral_overlap_index(groundtruth, prediction, sampling_rate=1000, freq_range=(1, 50)):
    """
    Computes the Spectral Overlap Index (SOI) between ground truth and prediction signals.

    Args:
        groundtruth (numpy.ndarray): Ground truth signal (1D array).
        prediction (numpy.ndarray): Predicted signal (1D array).
        sampling_rate (int): Sampling rate of the signals in Hz. Default is 1000Hz.
        freq_range (tuple): Frequency range for SOI calculation (low_freq, high_freq).

    Returns:
        float: Spectral Overlap Index (SOI) value.
    """
    # Compute the Fourier Transform of both signals
    freqs, gt_psd = scipy.signal.welch(groundtruth, fs=sampling_rate, nperseg=32)
    _, pred_psd = scipy.signal.welch(prediction, fs=sampling_rate, nperseg=32)

    # Limit to the specified frequency range
    freq_mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    gt_psd = gt_psd[freq_mask]
    pred_psd = pred_psd[freq_mask]

    # Compute the Spectral Overlap Index
    soi = np.sum(np.minimum(gt_psd, pred_psd)) / np.sum(gt_psd)
    return soi

class TemplateLoss(nn.Module):
    def __init__(self, lambda_param=0.1):
        """
        Custom loss function for signal reconstruction.
        Args:
            lambda_param (float): Weight for the Maxpool term.
        """
        super(TemplateLoss, self).__init__()
        self.lambda_param = lambda_param

    def forward(self, template, maxpool_output):
        """
        Compute the loss.
        Args:
            template (torch.Tensor): The learned convolution filter (template T).
            maxpool_output (torch.Tensor): The output of the Maxpool layer.
        Returns:
            torch.Tensor: The computed loss.
        """
        # L2-Norm Regularization Term
        l2_norm = torch.norm(template, p=2)  # L2 norm of the template

        # Maxpool Output Term
        maxpool_term = torch.mean(1.0 / (maxpool_output + 1e-8))  # Avoid division by zero

        # Combined Loss
        loss = l2_norm + self.lambda_param * maxpool_term
        return loss
    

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
