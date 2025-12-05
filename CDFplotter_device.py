# CDFplotter_device.py
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, argrelextrema
from scipy import stats

# Output folder for CDF plots
save_folder = "graphs/CDF/device"
detail_save_folder = "graphs/CDF/fiducial/device"
os.makedirs(save_folder, exist_ok=True)
os.makedirs(detail_save_folder, exist_ok=True)

# Identifiers to process
signal_type = 'scg'
identifiers = ['yuxing', 'jiangyifei', 'xiwen']
parent_folder = f'eval/device/{signal_type}'
devices = ['mic_wired', 'mic_wireless', 'spk_headphones', 'spk_bone_conduction']

# Per-device timing errors collector
timing_errors_by_device = {d: {'AO': [], 'MC': [], 'IM': [], 'MA': [], 'RE': []} for d in devices}

def RE_search(signal, start_idx, end_idx):
    search = signal[start_idx:end_idx]
    if len(search) > 2:
        peaks, _ = find_peaks(search)
        peaks = [p for p in peaks if p != 0 and p != len(search)-1]
        if peaks:
            local = peaks[np.argmax(search[peaks])]
            return local + start_idx
        else:
            candidates = np.argsort(search)[::-1]
            for idx in candidates:
                if idx != 0 and idx != len(search)-1:
                    return idx + start_idx
            return np.argmax(search) + start_idx
    else:
        return np.argmax(search) + start_idx

def manual_scg_spk(user_folder, signal_type, device, gt_seg, pred_seg, gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE):
    # Only for scg, spk_earphones
    if signal_type != 'scg':
        return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE
    if 'yuxing' in user_folder:
        gt_AO_search = gt_seg[95:105]
        gt_AO_maxima = argrelextrema(gt_AO_search, np.greater)[0]
        gt_AO = gt_AO_maxima[np.argmax(gt_AO_search[gt_AO_maxima])] + 95 if len(gt_AO_maxima) > 0 else np.argmax(gt_AO_search) + 95
        pred_AO_search = pred_seg[95:105]
        pred_AO_maxima = argrelextrema(pred_AO_search, np.greater)[0]
        pred_AO = pred_AO_maxima[np.argmax(pred_AO_search[pred_AO_maxima])] + 95 if len(pred_AO_maxima) > 0 else np.argmax(pred_AO_search) + 95
        # IM: 60, 90 之间的最小值
        gt_IM = np.argmin(gt_seg[60:90]) + 60
        pred_IM = np.argmin(pred_seg[60:90]) + 60
    elif 'jiangyifei' in user_folder and device == 'spk_headphones':
        # MA: first local minimum after AO
        gt_MA_search = gt_seg[gt_AO+1:]
        gt_MA_minima = argrelextrema(gt_MA_search, np.less)[0]
        gt_MA = gt_MA_minima[0] + gt_AO + 1 if len(gt_MA_minima) > 0 else np.argmin(gt_MA_search) + gt_AO + 1
        pred_MA_search = pred_seg[pred_AO+1:]
        pred_MA_minima = argrelextrema(pred_MA_search, np.less)[0]
        pred_MA = pred_MA_minima[0] + pred_AO + 1 if len(pred_MA_minima) > 0 else np.argmin(pred_MA_search) + pred_AO + 1
        # RE: first local maximum after MA
        gt_RE_search = gt_seg[gt_MA+1:]
        gt_RE_maxima = argrelextrema(gt_RE_search, np.greater)[0]
        gt_RE = gt_RE_maxima[0] + gt_MA + 1 if len(gt_RE_maxima) > 0 else np.argmax(gt_RE_search) + gt_MA + 1
        pred_RE_search = pred_seg[pred_MA+1:]
        pred_RE_maxima = argrelextrema(pred_RE_search, np.greater)[0]
        pred_RE = pred_RE_maxima[0] + pred_MA + 1 if len(pred_RE_maxima) > 0 else np.argmax(pred_RE_search) + pred_MA + 1
    elif 'xiwen' in user_folder:
        gt_MC = np.argmax(gt_seg[40:80]) + 40
        pred_MC = np.argmax(pred_seg[40:80]) + 40
        gt_IM = np.argmin(gt_seg[gt_MC:gt_AO]) + gt_MC
        pred_IM = np.argmin(pred_seg[pred_MC:pred_AO]) + pred_MC
    return gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE

# Collect timing errors for all users
timing_errors_AO = []
timing_errors_MC = []
timing_errors_IM = []
timing_errors_MA = []
timing_errors_RE = []

for identifier in identifiers:
    id_folder = os.path.join(parent_folder, identifier)
    if not os.path.isdir(id_folder):
        continue
    for device in devices:
    
        # Create a folder to save per-batch plots for this identifier-device combination
        identifier_device_save_folder = os.path.join(detail_save_folder, f'{identifier}_{device}')
        os.makedirs(identifier_device_save_folder, exist_ok=True)

        gt_files = sorted([f for f in os.listdir(id_folder) if f.startswith(f'groundtruth_{identifier}_{device}_batch') and f.endswith('.npy')])
        pred_files = sorted([f for f in os.listdir(id_folder) if f.startswith(f'prediction_{identifier}_{device}_batch') and f.endswith('.npy')])
        # Pair files by batch idx
        for gt_file, pred_file in zip(gt_files, pred_files):
            gt_path = os.path.join(id_folder, gt_file)
            pred_path = os.path.join(id_folder, pred_file)
            gt_data = np.load(gt_path)  # shape: (batch_size, segment_length)
            pred_data = np.load(pred_path)
            batch_size = gt_data.shape[0]
            
            # Create 4x4 subplot for this batch
            plt.figure(figsize=(16, 8))
            
            for i in range(batch_size):
                ax = plt.subplot(4, 4, i+1)
                gt_seg = gt_data[i]
                pred_seg = pred_data[i]
                # --- Automatic fiducial detection ---
                # AO: max in 80:120
                search_AO_start, search_AO_end = 80, 120
                gt_AO_search = gt_seg[search_AO_start:search_AO_end]
                pred_AO_search = pred_seg[search_AO_start:search_AO_end]
                gt_AO_peaks, gt_AO_props = find_peaks(gt_AO_search, prominence=1)
                pred_AO_peaks, pred_AO_props = find_peaks(pred_AO_search, prominence=1)
                gt_AO = gt_AO_peaks[np.argmax(gt_AO_props['prominences'])] + search_AO_start if len(gt_AO_peaks) > 0 else np.argmax(gt_AO_search) + search_AO_start
                pred_AO = pred_AO_peaks[np.argmax(pred_AO_props['prominences'])] + search_AO_start if len(pred_AO_peaks) > 0 else np.argmax(pred_AO_search) + search_AO_start

                # MC peak: 30~80
                search_start_MC, search_end_MC = 30, 80
                gt_MC_search = gt_seg[search_start_MC:search_end_MC]
                pred_MC_search = pred_seg[search_start_MC:search_end_MC]
                gt_MC_peaks, gt_MC_props = find_peaks(gt_MC_search, prominence=1)
                pred_MC_peaks, pred_MC_props = find_peaks(pred_MC_search, prominence=1)
                gt_MC = gt_MC_peaks[0] + search_start_MC if len(gt_MC_peaks) > 0 else np.argmax(gt_MC_search) + search_start_MC
                pred_MC = pred_MC_peaks[0] + search_start_MC if len(pred_MC_peaks) > 0 else np.argmax(pred_MC_search) + search_start_MC
                
                # IM trough: min between MC and AO
                gt_IM_search = gt_seg[gt_MC:gt_AO] if gt_AO > gt_MC else gt_seg[gt_MC:gt_MC+1]
                pred_IM_search = pred_seg[pred_MC:pred_AO] if pred_AO > pred_MC else pred_seg[pred_MC:pred_MC+1]
                gt_IM = np.argmin(gt_IM_search) + gt_MC
                pred_IM = np.argmin(pred_IM_search) + pred_MC

                # MA peak: min between AO and 150
                search_end_MA = 150
                gt_MA_search = gt_seg[gt_AO:search_end_MA]
                pred_MA_search = pred_seg[pred_AO:search_end_MA]
                gt_MA = np.argmin(gt_MA_search) + gt_AO
                pred_MA = np.argmin(pred_MA_search) + pred_AO

                # RE peak: max between MA and 170
                search_end_RE = 170
                gt_RE = RE_search(gt_seg, gt_MA, search_end_RE)
                pred_RE = RE_search(pred_seg, pred_MA, search_end_RE)

                gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE = manual_scg_spk(
                    id_folder, 'scg', device, gt_seg, pred_seg, gt_AO, pred_AO, gt_MC, pred_MC, gt_IM, pred_IM, gt_MA, pred_MA, gt_RE, pred_RE)

                # Plot all segments in the batch with low alpha
                ax.plot(gt_seg, color='blue', alpha=0.7)
                ax.plot(pred_seg, color='orange', alpha=0.7)
                # Mark AO, MC, IM for GT
                ax.plot(gt_AO, gt_seg[gt_AO], 'ro', alpha=0.5)
                ax.plot(gt_MC, gt_seg[gt_MC], 'mo', alpha=0.5)
                ax.plot(gt_IM, gt_seg[gt_IM], 'co', alpha=0.5)
                ax.plot(gt_MA, gt_seg[gt_MA], 'yo', alpha=0.5)
                ax.plot(gt_RE, gt_seg[gt_RE], 'bo', alpha=0.5)
                # Mark AO, MC, IM for Pred
                ax.plot(pred_AO, pred_seg[pred_AO], 'r^', alpha=0.5)
                ax.plot(pred_MC, pred_seg[pred_MC], 'm^', alpha=0.5)
                ax.plot(pred_IM, pred_seg[pred_IM], 'c^', alpha=0.5)
                ax.plot(pred_MA, pred_seg[pred_MA], 'y^', alpha=0.5)
                ax.plot(pred_RE, pred_seg[pred_RE], 'b^', alpha=0.5)
                
                ax.set_title(f'Segment {i+1}')
                ax.grid(True, alpha=0.3)
                if i == 0:  # Only show legend for first subplot
                    ax.legend(fontsize=6)
                
                # Timing errors (sample units)
                err_AO = abs(gt_AO - pred_AO)
                err_MC = abs(gt_MC - pred_MC)
                err_IM = abs(gt_IM - pred_IM)
                err_MA = abs(gt_MA - pred_MA)
                err_RE = abs(gt_RE - pred_RE)

                timing_errors_AO.append(err_AO)
                timing_errors_MC.append(err_MC)
                timing_errors_IM.append(err_IM)
                timing_errors_MA.append(err_MA)
                timing_errors_RE.append(err_RE)

                # also collect per-device (for significance testing)
                if device in timing_errors_by_device:
                    timing_errors_by_device[device]['AO'].append(err_AO)
                    timing_errors_by_device[device]['MC'].append(err_MC)
                    timing_errors_by_device[device]['IM'].append(err_IM)
                    timing_errors_by_device[device]['MA'].append(err_MA)
                    timing_errors_by_device[device]['RE'].append(err_RE)
            
            # Save the figure for this batch
            name = os.path.basename(gt_file).split(".")[0]
            plt.suptitle(f"Identifier: {identifier}, Device: {device} - {name}")
            plt.tight_layout()
            plt.savefig(f'{identifier_device_save_folder}/{name}.png')
            plt.close()
            
        print(f'Plotted detailed fiducial points for {identifier}_{device} and saved to {identifier_device_save_folder}')


# Convert to milliseconds (assuming fs=500Hz)
timing_errors_AO = np.array(timing_errors_AO) / 500 * 1000
timing_errors_MC = np.array(timing_errors_MC) / 500 * 1000
timing_errors_IM = np.array(timing_errors_IM) / 500 * 1000
timing_errors_MA = np.array(timing_errors_MA) / 500 * 1000
timing_errors_RE = np.array(timing_errors_RE) / 500 * 1000

# Calculate percentage errors (heart beat cycle = 800ms)
cycle_length_ms = 800
percentage_errors_AO = (timing_errors_AO / cycle_length_ms) * 100
percentage_errors_MC = (timing_errors_MC / cycle_length_ms) * 100
percentage_errors_IM = (timing_errors_IM / cycle_length_ms) * 100
percentage_errors_MA = (timing_errors_MA / cycle_length_ms) * 100
percentage_errors_RE = (timing_errors_RE / cycle_length_ms) * 100


# --- Statistical summaries (bootstrap 95% CI) and significance tests across devices ---
def bootstrap_ci(data, statistic_func=np.median, n_bootstrap=10000, ci=95):
    """Compute bootstrap CI for a statistic (returns lower, upper).
    If data is empty, returns (np.nan, np.nan).
    """
    data = np.array(data)
    if data.size == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng()
    stats_boot = []
    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=data.size, replace=True)
        stats_boot.append(statistic_func(sample))
    lower = np.percentile(stats_boot, (100 - ci) / 2)
    upper = np.percentile(stats_boot, 100 - (100 - ci) / 2)
    return lower, upper


all_errors = {
    'AO': timing_errors_AO,
    'MC': timing_errors_MC,
    'IM': timing_errors_IM,
    'MA': timing_errors_MA,
    'RE': timing_errors_RE,
}

print('\nSTATISTICAL SUMMARY (device aggregate)')
for fid, arr in all_errors.items():
    arr_clean = arr[~np.isnan(arr)] if isinstance(arr, np.ndarray) else np.array(arr)
    if arr_clean.size == 0:
        print(f"{fid}: no samples")
        continue
    median = np.median(arr_clean)
    median_lo, median_hi = bootstrap_ci(arr_clean, np.median)
    p95 = np.percentile(arr_clean, 95)
    p95_lo, p95_hi = bootstrap_ci(arr_clean, lambda x: np.percentile(x, 95))
    print(f"{fid}: median={median:.1f} ms (95% CI [{median_lo:.1f}, {median_hi:.1f}]) | 95th={p95:.1f} ms (95% CI [{p95_lo:.1f}, {p95_hi:.1f}])")


# Pairwise significance tests across devices
# Use Wilcoxon signed-rank (paired) if same number of samples, else Mann-Whitney U (unpaired)
print('\nPAIRWISE SIGNIFICANCE TESTS BETWEEN DEVICES')
device_list = list(timing_errors_by_device.keys())
for fid in ['AO', 'MC', 'IM', 'MA', 'RE']:
    print(f"\nFiducial: {fid}")
    for i in range(len(device_list)):
        for j in range(i+1, len(device_list)):
            d1 = device_list[i]
            d2 = device_list[j]
            a = np.array(timing_errors_by_device[d1][fid]) / 500 * 1000  # to ms
            b = np.array(timing_errors_by_device[d2][fid]) / 500 * 1000
            if a.size == 0 or b.size == 0:
                print(f"  {d1} vs {d2}: insufficient samples")
                continue
            
            # Use paired test if same sample count (same segments measured by different devices)
            # Otherwise use unpaired test
            try:
                if a.size == b.size:
                    # Wilcoxon signed-rank test (paired) - comparing same segments across devices
                    stat, p = stats.wilcoxon(a, b)
                    test_name = "Wilcoxon"
                else:
                    # Mann-Whitney U test (unpaired) - different segments
                    stat, p = stats.mannwhitneyu(a, b, alternative='two-sided')
                    test_name = "Mann-Whitney"
            except Exception as e:
                print(f"  {d1} vs {d2}: test error: {e}")
                continue
            
            # significance mark
            sig = 'ns'
            if p == 0.0:
                # extremely small p-value (underflow to 0) -> mark as highly significant
                sig = '***'
            else:
                if p < 0.001:
                    sig = '***'
                elif p < 0.01:
                    sig = '**'
                elif p < 0.05:
                    sig = '*'

            # format p-value in scientific notation; if p is exactly 0, show as '<1e-300'
            if p == 0.0:
                p_str = '<1e-300'
            else:
                p_str = f"{p:.3f}"

            print(f"  {test_name}: {d1} vs {d2}: p={p_str} {sig} (n={a.size},{b.size})")


# Plot CDFs
fig, ax1 = plt.subplots(figsize=(7,5))

# Create secondary x-axis for percentage errors
ax2 = ax1.twiny()

legend_labels = []
for errors, perc_errors, label, color in zip(
    [timing_errors_MC, timing_errors_IM, timing_errors_AO, timing_errors_MA, timing_errors_RE],
    [percentage_errors_MC, percentage_errors_IM, percentage_errors_AO, percentage_errors_MA, percentage_errors_RE],
    ['MC', 'IM', 'AO', 'MA', 'RE'],
    ['#297270', '#eb7852', '#16058b', '#9e169d', '#fcb431']
):
    # Plot timing error CDF (solid line) on primary x-axis
    sorted_errors = np.sort(errors)
    cdf = np.arange(1, len(sorted_errors)+1) / len(sorted_errors)
    ax1.plot(sorted_errors, cdf, linestyle='-', color=color, label=label, linewidth=2)
    
    # Plot percentage error CDF (dashed line) on secondary x-axis
    sorted_perc_errors = np.sort(perc_errors)
    cdf_perc = np.arange(1, len(sorted_perc_errors)+1) / len(sorted_perc_errors)
    ax2.plot(sorted_perc_errors, cdf_perc, linestyle='--', color=color, alpha=0.0, linewidth=2)
    
    # Mark 50% and 95% points for timing errors
    idx_50 = int(round(np.percentile(errors, 50)))
    idx_95 = int(round(np.percentile(errors, 95)))
    
    legend_labels.append(f'{label} (median={idx_50}ms, 95th={idx_95}ms)')
    print(f'{label} (median={idx_50}ms, 95th={idx_95}ms)')

# Configure primary x-axis (timing errors in ms)
ax1.set_xlabel('Timing Error (ms)', fontsize=20)
ax1.set_ylabel('CDF', fontsize=20)
ax1.tick_params(axis='both', labelsize=16)
ax1.grid(True)
ax1.set_xlim([-5, 150])

# Configure secondary x-axis (percentage errors)
ax2.set_xlabel('Percentage Error (%)', fontsize=20)
ax2.tick_params(axis='x', labelsize=16)
ax2.set_xlim([-5 / cycle_length_ms * 100, 150 / cycle_length_ms * 100])

# Set legend
ax1.legend(legend_labels, fontsize=16)
plt.tight_layout()
save_path = f'{save_folder}/CDF_device.pdf'
plt.savefig(save_path)
print(f'saved {save_path}')
plt.show()
plt.show()
