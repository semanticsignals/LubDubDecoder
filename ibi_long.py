import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import pearsonr
import argparse

# Example usage:
# python ibi_long.py --signal_type scg --identifier siqi --group spk_earphones --mode longitudinal_1202 --target_fs 500

def align_and_match_peaks(gt_peaks, pred_peaks, gt_signal, pred_signal, target_fs, 
                          max_time_shift_ms=200, max_ibi_variation=0.25, relative_location='gt'):
    """
    Align and match GT peaks with prediction peaks based on timing consistency.
    Ensures one-to-one correspondence between matched peaks.
    
    The key insight: if pred is consistently ahead/behind GT by ~constant amount,
    we should match them. Also, their IBIs should be similar (regular heartbeat).
    
    Args:
        gt_peaks: Array of GT peak indices
        pred_peaks: Array of prediction peak indices
        gt_signal: GT signal array
        pred_signal: Prediction signal array
        target_fs: Sampling frequency
        max_time_shift_ms: Maximum allowed time shift between corresponding peaks (ms)
        max_ibi_variation: Maximum allowed variation in IBI (as ratio)
        relative_location: 'gt' if GT peaks come earlier, 'pred' if pred peaks come earlier
    
    Returns:
        Tuple of (matched_gt_peaks, matched_pred_peaks)
    """
    if len(gt_peaks) == 0 or len(pred_peaks) == 0:
        return np.array([]), np.array([])
    
    max_shift_samples = int(max_time_shift_ms * target_fs / 1000)
    
    # Try to match each GT peak to a prediction peak
    matched_gt = []
    matched_pred = []
    used_pred_indices = set()
    
    # Calculate median shift to understand systematic offset
    shifts = []
    for gt_idx in gt_peaks:
        # Find closest pred peak
        distances = np.abs(pred_peaks - gt_idx)
        closest_pred_idx = np.argmin(distances)
        if distances[closest_pred_idx] <= max_shift_samples:
            shifts.append(pred_peaks[closest_pred_idx] - gt_idx)
    
    if len(shifts) == 0:
        return np.array([]), np.array([])
    
    median_shift = np.median(shifts)
    
    # Enforce relative location constraint
    if relative_location == 'gt':
        # GT peaks should be earlier, so median_shift should be positive (pred after gt)
        if median_shift < 0:
            median_shift = 0  # Don't allow pred to be before GT
    elif relative_location == 'pred':
        # Pred peaks should be earlier, so median_shift should be negative (pred before gt)
        if median_shift > 0:
            median_shift = 0  # Don't allow pred to be after GT
    
    # Now match peaks considering the systematic shift
    for i, gt_idx in enumerate(gt_peaks):
        expected_pred_idx = gt_idx + median_shift
        
        # Find prediction peak closest to expected position
        distances = np.abs(pred_peaks - expected_pred_idx)
        closest_pred_pos = np.argmin(distances)
        closest_pred_idx = pred_peaks[closest_pred_pos]
        
        # Check if this is a valid match
        if distances[closest_pred_pos] <= max_shift_samples and closest_pred_pos not in used_pred_indices:
            matched_gt.append(gt_idx)
            matched_pred.append(closest_pred_idx)
            used_pred_indices.add(closest_pred_pos)
    
    matched_gt = np.array(matched_gt)
    matched_pred = np.array(matched_pred)
    
    # Filter by IBI consistency
    if len(matched_gt) >= 3:
        gt_ibis = np.diff(matched_gt) / target_fs
        pred_ibis = np.diff(matched_pred) / target_fs
        
        # Check IBI variation
        gt_ibi_cv = np.std(gt_ibis) / np.mean(gt_ibis) if np.mean(gt_ibis) > 0 else 1.0
        pred_ibi_cv = np.std(pred_ibis) / np.mean(pred_ibis) if np.mean(pred_ibis) > 0 else 1.0
        
        # If either has high variation, filter out outliers
        if gt_ibi_cv > max_ibi_variation or pred_ibi_cv > max_ibi_variation:
            # Keep pairs where both IBIs are reasonable
            valid_mask = np.ones(len(matched_gt), dtype=bool)
            
            mean_gt_ibi = np.median(gt_ibis)
            mean_pred_ibi = np.median(pred_ibis)
            
            for i in range(len(gt_ibis)):
                gt_deviation = abs(gt_ibis[i] - mean_gt_ibi) / mean_gt_ibi
                pred_deviation = abs(pred_ibis[i] - mean_pred_ibi) / mean_pred_ibi
                
                # If either IBI deviates too much, remove this pair
                if gt_deviation > max_ibi_variation or pred_deviation > max_ibi_variation:
                    valid_mask[i] = False
                    valid_mask[i + 1] = False  # Also affects next interval
            
            matched_gt = matched_gt[valid_mask]
            matched_pred = matched_pred[valid_mask]
    
    # Ensure integer type for indexing
    return matched_gt.astype(int), matched_pred.astype(int)

def evaluate_ibi(signal_type, identifier, group, mode, target_fs=500, min_peak_dist_sec=0.4, relative_location='gt'):
    eval_folder = f"eval/{mode}/{signal_type}/{group}/{signal_type}_{identifier}_{group}"
    
    # Create folders for detailed and summary plots
    detail_save_folder = f"graphs/IBI/{mode}/{signal_type}/{group}/{identifier}/detail"
    summary_save_folder = f"graphs/IBI/{mode}/{signal_type}/{group}"
    os.makedirs(detail_save_folder, exist_ok=True)
    os.makedirs(summary_save_folder, exist_ok=True)

    # Find all groundtruth and prediction files
    gt_files = sorted([f for f in os.listdir(eval_folder) if f.startswith("groundtruth_") and f.endswith(".npy")])
    pred_files = sorted([f for f in os.listdir(eval_folder) if f.startswith("prediction_") and f.endswith(".npy")])

    min_peak_dist = int(min_peak_dist_sec * target_fs)
    all_mae = []
    all_corr = []
    all_ibi_errors = []
    all_ibi_percent_errors = []  # Store percentage errors
    
    # Track peak filtering statistics
    total_gt_peaks_raw = 0
    total_gt_peaks_filtered = 0
    total_pred_peaks_raw = 0
    total_pred_peaks_filtered = 0

    print(f"\nProcessing {identifier} {group} - {signal_type}")
    print(f"Found {len(gt_files)} batches to process")
    print(f"Relative location: {relative_location} (GT peaks come {'earlier' if relative_location == 'gt' else 'later'} than Pred peaks)")
    
    for idx, (gt_file, pred_file) in enumerate(zip(gt_files, pred_files)):
        gt_path = os.path.join(eval_folder, gt_file)
        pred_path = os.path.join(eval_folder, pred_file)
        gt_batch = np.load(gt_path)
        pred_batch = np.load(pred_path)
        
        # Ensure shape is (batch, length)
        if gt_batch.ndim == 1:
            gt_batch = gt_batch[np.newaxis, :]
        if pred_batch.ndim == 1:
            pred_batch = pred_batch[np.newaxis, :]
        
        batch_size = gt_batch.shape[0]
        
        # Create a figure with subplots for this batch (similar to CDFplotter)
        fig = plt.figure(figsize=(16, 8))
        
        for b in range(batch_size):
            ax = plt.subplot(4, 4, b + 1)
            gt_signal = gt_batch[b].squeeze()
            pred_signal = pred_batch[b].squeeze()
            
            # Find peaks
            gt_peaks_raw, _ = find_peaks(gt_signal, distance=min_peak_dist)
            pred_peaks_raw, _ = find_peaks(pred_signal, distance=min_peak_dist)
            
            # Align and match peaks (one-to-one correspondence)
            gt_peaks, pred_peaks = align_and_match_peaks(
                gt_peaks_raw, pred_peaks_raw, gt_signal, pred_signal, target_fs, 
                relative_location=relative_location
            )
            
            # Track filtering statistics
            total_gt_peaks_raw += len(gt_peaks_raw)
            total_gt_peaks_filtered += len(gt_peaks)
            total_pred_peaks_raw += len(pred_peaks_raw)
            total_pred_peaks_filtered += len(pred_peaks)
            
            # Calculate IBIs (in seconds)
            gt_ibi = np.diff(gt_peaks) / target_fs
            pred_ibi = np.diff(pred_peaks) / target_fs
            
            # Align lengths for metrics
            min_len = min(len(gt_ibi), len(pred_ibi))
            if min_len == 0:
                mae = 0.0
                corr = 0.0
            else:
                gt_ibi_aligned = gt_ibi[:min_len]
                pred_ibi_aligned = pred_ibi[:min_len]
                ibi_error = np.abs(gt_ibi_aligned - pred_ibi_aligned)
                ibi_percent_error = (ibi_error / gt_ibi_aligned) * 100  # Percentage error
                mae = np.mean(ibi_error)
                corr = pearsonr(gt_ibi_aligned, pred_ibi_aligned)[0] if len(gt_ibi_aligned) > 1 else 0.0
                all_mae.append(mae)
                all_corr.append(corr)
                all_ibi_errors.extend(ibi_error)
                all_ibi_percent_errors.extend(ibi_percent_error)
            
            # Plot signals and peaks
            ax.plot(gt_signal, color='blue', alpha=0.7, label='GT')
            ax.plot(pred_signal, color='orange', alpha=0.7, label='Pred')
            
            # Show unmatched peaks in gray
            gt_unmatched = np.setdiff1d(gt_peaks_raw, gt_peaks)
            pred_unmatched = np.setdiff1d(pred_peaks_raw, pred_peaks)
            if len(gt_unmatched) > 0:
                ax.scatter(gt_unmatched, gt_signal[gt_unmatched], color='gray', marker='o', s=20, alpha=0.3, label='GT Unmatched')
            if len(pred_unmatched) > 0:
                ax.scatter(pred_unmatched, pred_signal[pred_unmatched], color='lightgray', marker='x', s=20, alpha=0.3, label='Pred Unmatched')
            
            # Show matched peaks
            ax.scatter(gt_peaks, gt_signal[gt_peaks], color='g', marker='o', s=30, label='GT Matched')
            ax.scatter(pred_peaks, pred_signal[pred_peaks], color='r', marker='x', s=30, label='Pred Matched')
            
            # Draw lines connecting matched peaks
            for gt_pk, pred_pk in zip(gt_peaks, pred_peaks):
                ax.plot([gt_pk, pred_pk], [gt_signal[gt_pk], pred_signal[pred_pk]], 
                       color='purple', alpha=0.2, linewidth=0.5)
            
            ax.set_title(f'Sample {b}\nMAE={mae:.3f}s Corr={corr:.3f}', fontsize=8)
            ax.grid(True, alpha=0.3)
            if b == 0:
                ax.legend(fontsize=6, loc='best')
        
        # Save the batch figure
        batch_name = os.path.basename(gt_file).split(".")[0]
        plt.suptitle(f'{identifier} {group} - {batch_name}', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(detail_save_folder, f'{batch_name}.png'), dpi=100)
        plt.close()
        
        print(f"  Processed batch {idx + 1}/{len(gt_files)}: {batch_name}")


    # Summary metrics
    mean_mae = np.mean(all_mae) if all_mae else 0.0
    mean_corr = np.mean(all_corr) if all_corr else 0.0
    median_mae = np.median(all_mae) if all_mae else 0.0
    median_corr = np.median(all_corr) if all_corr else 0.0
    
    print(f"\n{'='*80}")
    print(f"SUMMARY STATISTICS FOR {identifier} - {signal_type.upper()} - {group}")
    print(f"{'='*80}")
    
    # Peak matching statistics
    gt_match_ratio = total_gt_peaks_filtered / total_gt_peaks_raw * 100 if total_gt_peaks_raw > 0 else 0
    pred_match_ratio = total_pred_peaks_filtered / total_pred_peaks_raw * 100 if total_pred_peaks_raw > 0 else 0
    
    print(f"\nPeak Matching (One-to-One Correspondence):")
    print(f"  GT peaks: {total_gt_peaks_raw} detected -> {total_gt_peaks_filtered} matched ({gt_match_ratio:.1f}%)")
    print(f"  Pred peaks: {total_pred_peaks_raw} detected -> {total_pred_peaks_filtered} matched ({pred_match_ratio:.1f}%)")
    print(f"  Unmatched: GT={total_gt_peaks_raw - total_gt_peaks_filtered}, Pred={total_pred_peaks_raw - total_pred_peaks_filtered}")
    
    print(f"\nIBI Metrics:")
    print(f"Mean IBI MAE: {mean_mae:.4f} s ({mean_mae * 1000:.2f} ms)")
    print(f"Median IBI MAE: {median_mae:.4f} s ({median_mae * 1000:.2f} ms)")
    print(f"Mean IBI Correlation: {mean_corr:.4f}")
    print(f"Median IBI Correlation: {median_corr:.4f}")
    
    if all_ibi_errors:
        ibi_errors_ms = np.array(all_ibi_errors) * 1000  # Convert to ms
        percentile_50 = np.percentile(ibi_errors_ms, 50)
        percentile_95 = np.percentile(ibi_errors_ms, 95)
        
        ibi_percent_errors = np.array(all_ibi_percent_errors)
        percentile_50_pct = np.percentile(ibi_percent_errors, 50)
        percentile_95_pct = np.percentile(ibi_percent_errors, 95)
        
        print(f"50th percentile IBI error: {percentile_50:.2f} ms ({percentile_50_pct:.2f}%)")
        print(f"95th percentile IBI error: {percentile_95:.2f} ms ({percentile_95_pct:.2f}%)")
        print(f"{'='*80}\n")
        
        # Save detailed plots folder info
        print(f"Detailed batch plots saved to: {detail_save_folder}")
        
        # ===== SUMMARY PLOTS =====
        
        # 1. Plot CDF of IBI errors (similar to CDFplotter_within.py)
        fig, ax = plt.subplots(figsize=(7, 5))
        sorted_errors_ms = np.sort(ibi_errors_ms)
        cdf = np.arange(1, len(sorted_errors_ms) + 1) / len(sorted_errors_ms)
        ax.plot(sorted_errors_ms, cdf, linestyle='-', color='#16058b', linewidth=2, 
                label=f'IBI Error (median={percentile_50:.1f}ms, 95th={percentile_95:.1f}ms)')
        ax.set_xlabel('IBI Error (ms)', fontsize=20)
        ax.set_ylabel('CDF', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.grid(True)
        ax.set_xlim([-5, max(200, percentile_95 + 20)])
        ax.legend(fontsize=14)
        plt.tight_layout()
        cdf_save_path = os.path.join(summary_save_folder, f'CDF_IBI_{identifier}.pdf')
        plt.savefig(cdf_save_path)
        plt.close()
        print(f"CDF plot saved to: {cdf_save_path}")
        
        # 2. Plot histogram of IBI errors
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(ibi_errors_ms, bins=30, color='#297270', alpha=0.7, edgecolor='black')
        ax.axvline(percentile_50, color='red', linestyle='--', linewidth=2, label=f'Median: {percentile_50:.1f}ms')
        ax.axvline(percentile_95, color='orange', linestyle='--', linewidth=2, label=f'95th: {percentile_95:.1f}ms')
        ax.set_xlabel('IBI Error (ms)', fontsize=16)
        ax.set_ylabel('Count', fontsize=16)
        ax.set_title(f'IBI Error Distribution - {identifier} {group}', fontsize=18)
        ax.tick_params(axis='both', labelsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        hist_save_path = os.path.join(summary_save_folder, f'histogram_IBI_{identifier}.png')
        plt.savefig(hist_save_path)
        plt.close()
        print(f"Histogram saved to: {hist_save_path}")
        
        # 2b. Plot CDF of IBI percentage errors
        fig, ax = plt.subplots(figsize=(7, 5))
        ibi_percent_errors = np.array(all_ibi_percent_errors)
        sorted_percent_errors = np.sort(ibi_percent_errors)
        cdf_percent = np.arange(1, len(sorted_percent_errors) + 1) / len(sorted_percent_errors)
        percentile_50_pct = np.percentile(ibi_percent_errors, 50)
        percentile_95_pct = np.percentile(ibi_percent_errors, 95)
        ax.plot(sorted_percent_errors, cdf_percent, linestyle='-', color='#16058b', linewidth=2,
                label=f'IBI % Error (median={percentile_50_pct:.1f}%, 95th={percentile_95_pct:.1f}%)')
        ax.set_xlabel('IBI Percentage Error (%)', fontsize=20)
        ax.set_ylabel('CDF', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.grid(True)
        ax.set_xlim([-1, max(50, percentile_95_pct + 5)])
        ax.legend(fontsize=14)
        plt.tight_layout()
        cdf_percent_save_path = os.path.join(summary_save_folder, f'CDF_IBI_percent_{identifier}.pdf')
        plt.savefig(cdf_percent_save_path)
        plt.close()
        print(f"CDF percentage plot saved to: {cdf_percent_save_path}")
        
        # 2c. Plot histogram of IBI percentage errors
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(ibi_percent_errors, bins=30, color='#297270', alpha=0.7, edgecolor='black')
        ax.axvline(percentile_50_pct, color='red', linestyle='--', linewidth=2, label=f'Median: {percentile_50_pct:.1f}%')
        ax.axvline(percentile_95_pct, color='orange', linestyle='--', linewidth=2, label=f'95th: {percentile_95_pct:.1f}%')
        ax.set_xlabel('IBI Percentage Error (%)', fontsize=16)
        ax.set_ylabel('Count', fontsize=16)
        ax.set_title(f'IBI % Error Distribution - {identifier} {group}', fontsize=18)
        ax.tick_params(axis='both', labelsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        hist_percent_save_path = os.path.join(summary_save_folder, f'histogram_IBI_percent_{identifier}.png')
        plt.savefig(hist_percent_save_path)
        plt.close()
        print(f"Histogram percentage plot saved to: {hist_percent_save_path}")
        
        # 3. Plot MAE and Correlation distribution
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # MAE distribution
        mae_ms = np.array(all_mae) * 1000
        ax1.hist(mae_ms, bins=20, color='#eb7852', alpha=0.7, edgecolor='black')
        ax1.axvline(mean_mae * 1000, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_mae * 1000:.1f}ms')
        ax1.axvline(median_mae * 1000, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_mae * 1000:.1f}ms')
        ax1.set_xlabel('MAE per Segment (ms)', fontsize=14)
        ax1.set_ylabel('Count', fontsize=14)
        ax1.set_title('MAE Distribution', fontsize=16)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Correlation distribution
        ax2.hist(all_corr, bins=20, color='#9e169d', alpha=0.7, edgecolor='black')
        ax2.axvline(mean_corr, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_corr:.3f}')
        ax2.axvline(median_corr, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_corr:.3f}')
        ax2.set_xlabel('Correlation per Segment', fontsize=14)
        ax2.set_ylabel('Count', fontsize=14)
        ax2.set_title('Correlation Distribution', fontsize=16)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        metrics_save_path = os.path.join(summary_save_folder, f'metrics_distribution_{identifier}.png')
        plt.savefig(metrics_save_path)
        plt.close()
        print(f"Metrics distribution saved to: {metrics_save_path}")
    else:
        print("No IBI errors to plot (no valid segments with multiple peaks)")
    
    print(f"\nAll summary plots saved to: {summary_save_folder}")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--signal_type', default='scg', type=str, required=False)
    parser.add_argument('--identifier', default='siqi', type=str, required=False)
    parser.add_argument('--group', default='spk_earphones', type=str, required=False)
    parser.add_argument('--mode', default='longitudinal_1202', type=str, required=False)
    parser.add_argument('--target_fs', default=500, type=int, required=False)
    parser.add_argument('--relative_location', default='pred', type=str, required=False)
    args = parser.parse_args()
    evaluate_ibi(args.signal_type, args.identifier, args.group, args.mode, args.target_fs, relative_location=args.relative_location)