import os
import csv
import pandas as pd
import numpy as np
from scipy.signal import correlate

from utils import bandpass_filter

folder = "eval/processed/SCG_8p_50200_duc"
data_folder = 'data'
participants = ['WYF', 'LHB', 'KUANG', 'ZXYX', 'SYW', 'ZYW', 'YPQ']

outlier_file = 'outlier_segments.csv'
out_df = pd.read_csv(outlier_file)

segment_length = 400  # 请根据实际segment长度修改

start_samples_gt = []
match_scores_gt = []
start_samples_input = []
match_scores_input = []

for idx, row in out_df.iterrows():
    participant = row['participant']
    gt_file = row['gt_file']
    input_file = gt_file.replace('groundtruth', 'input')
    
    sample_index = int(row['sample_index'])
    print(f'Processing {gt_file}, Sample Index {sample_index} . . .')
    
    gt_path = os.path.join(folder, gt_file)
    input_path = os.path.join(folder, input_file)
    scg_csv = os.path.join(data_folder, f"{participant}_SCG_selected.csv")
    
    if not os.path.exists(gt_path):
        print(f"Missing {gt_path}")
        continue
    if not os.path.exists(scg_csv):
        print(f"Missing {scg_csv}")
        continue
    if not os.path.exists(input_path):
        print(f"Missing {input_path}")
        continue

    # 读取groundtruth segment
    gt_npy = np.load(gt_path)
    input_npy = np.load(input_path)
    if sample_index >= gt_npy.shape[0]:
        print(f"Missing segment for {gt_file}, Sample Index {sample_index}")
        continue
    segment = gt_npy[sample_index]
    input_segment = input_npy[sample_index]

    input_segment = (input_segment - np.mean(input_segment)) / np.std(input_segment)
    
    # 读取原始scg信号
    scg_df = pd.read_csv(scg_csv)
    scg_signal = scg_df['scg'].values
    input_signal = scg_df['inearpcg'].values
    scg_signal = bandpass_filter(scg_signal, 0.5, 40, fs=500)
    input_signal = bandpass_filter(input_signal, 0.5, 50, fs=500)

    # groundtruth与scg_signal滑窗
    min_dist_gt = np.inf
    best_start_gt = None
    for i in range(0, len(scg_signal) - segment_length + 1):
        window = scg_signal[i:i+segment_length]
        window = (window - np.mean(window)) / np.std(window)
        dist = np.sum(np.abs(window - segment))
        if dist < min_dist_gt:
            min_dist_gt = dist
            best_start_gt = i

    # input与input_signal滑窗
    min_dist_input = np.inf
    best_start_input = None
    for i in range(0, len(input_signal) - segment_length + 1):
        window = input_signal[i:i+segment_length]
        window = (window - np.mean(window)) / np.std(window)
        dist = np.sum(np.abs(window - input_segment))
        if dist < min_dist_input:
            min_dist_input = dist
            best_start_input = i

    start_samples_gt.append(best_start_gt)
    match_scores_gt.append(min_dist_gt)
    start_samples_input.append(best_start_input)
    match_scores_input.append(min_dist_input)
    print(f"Best GT sample: {best_start_gt}, L1 distance: {min_dist_gt}")
    print(f"Best Input sample: {best_start_input}, L1 distance: {min_dist_input}")

out_df['matched_start_sample_gt'] = start_samples_gt
out_df['match_dist_gt'] = match_scores_gt
out_df['matched_start_sample_input'] = start_samples_input
out_df['match_dist_input'] = match_scores_input
out_df.to_csv('outlier_segments_with_matched_start.csv', index=False)
print('Done! Saved to outlier_segments_with_matched_start.csv')