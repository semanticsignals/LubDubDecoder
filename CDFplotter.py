import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# 用来存CDFplotter的结果
eval_save_folder = "graphs/CDF/fiducial"
# 用来读取数据
folder = 'eval/cross/scg/mic_wireless/scg_all_str_mic_wireless'
os.makedirs(eval_save_folder, exist_ok=True)
files = os.listdir(folder)

# Get participant names by parsing groundtruth files
# participants = [f.split('_')[1] for f in files if f.startswith('groundtruth') and f.endswith('.npy')]
signal_type = 'scg'
subjects = ['art', 'bert', 'caroline', 'daniel', 'jiangyifei', 'lauraine', 'lydia', 'nicholas', 'paul', 'qiushi', 'shivam', 'xiwen', 'yibo', 'yiwen', 'yuxing', 'zhaofeng']
group = 'mic_wireless'
participants = [f"{subject}_{group}" for subject in subjects]
# participants = ['WYF', 'LHB', 'KUANG', 'ZXYX', 'SYW', 'ZYW', 'YPQ']
# participants = ['LHB']

timing_errors_AO = []
timing_errors_MC = []
timing_errors_IM = []
timing_errors_MA = []
timing_errors_RE = []

def RE_search(signal, start_idx, end_idx):
    """
    Find a local maximum (not at boundary) in signal[start_idx:end_idx].
    If no local max, fallback to global max not at boundary, else global max.
    Returns the index in the original signal.
    """
    search = signal[start_idx:end_idx]
    if len(search) > 2:
        peaks, _ = find_peaks(search)
        # Exclude boundary peaks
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

for participant in participants:
    participant_eval_folder = os.path.join(eval_save_folder, f'{participant}')
    os.makedirs(participant_eval_folder, exist_ok=True)

    num_samples = 0
    epoch = epoch_participants[participant]
    gt_files = sorted([f for f in files if f.startswith(f'groundtruth_{participant}_{epoch}_') and f.endswith('.npy')])
    pred_files = sorted([f for f in files if f.startswith(f'prediction_{participant}_{epoch}_') and f.endswith('.npy')])

    # breakpoint()
    for gt_file, pred_file in zip(gt_files, pred_files):
        gt = np.load(os.path.join(folder, gt_file))  # shape: (batch_size, time_length)
        pred = np.load(os.path.join(folder, pred_file))  # shape: (batch_size, time_length)
        plt.figure(figsize=(16, 8))

        for i in range(gt.shape[0]):
            ax = plt.subplot(4, 4, i+1)
            num_samples += 1
            gt_seg = gt[i]
            pred_seg = pred[i]

            # AO peak: 80~120
            search_start_AO, search_end_AO = 80, 120
            gt_AO_search = gt_seg[search_start_AO:search_end_AO]
            pred_AO_search = pred_seg[search_start_AO:search_end_AO]
            gt_AO_peaks, gt_AO_props = find_peaks(gt_AO_search, prominence=1)
            pred_AO_peaks, pred_AO_props = find_peaks(pred_AO_search, prominence=1)
            gt_AO = gt_AO_peaks[np.argmax(gt_AO_props['prominences'])] + search_start_AO if len(gt_AO_peaks) > 0 else np.argmax(gt_AO_search) + search_start_AO
            pred_AO = pred_AO_peaks[np.argmax(pred_AO_props['prominences'])] + search_start_AO if len(pred_AO_peaks) > 0 else np.argmax(pred_AO_search) + search_start_AO
            timing_errors_AO.append(abs(gt_AO - pred_AO))

            # if participant=='KUANG':
            #     # MC peak: 50~100, pick the last peak before AO
            #     search_start_MC, search_end_MC = 30, 95
            #     gt_MC_search = gt_seg[search_start_MC:search_end_MC]
            #     pred_MC_search = pred_seg[search_start_MC:search_end_MC]
            #     gt_MC_peaks, gt_MC_props = find_peaks(gt_MC_search, prominence=1)
            #     pred_MC_peaks, pred_MC_props = find_peaks(pred_MC_search, prominence=1)
            #     # Only keep peaks before AO
            #     gt_MC_candidates = [p for p in gt_MC_peaks if (p + search_start_MC) < gt_AO]
            #     pred_MC_candidates = [p for p in pred_MC_peaks if (p + search_start_MC) < pred_AO]
            #     gt_MC = (gt_MC_candidates[-1] + search_start_MC) if gt_MC_candidates else np.argmax(gt_MC_search) + search_start_MC
            #     pred_MC = (pred_MC_candidates[-1] + search_start_MC) if pred_MC_candidates else np.argmax(pred_MC_search) + search_start_MC
            #     timing_errors_MC.append(abs(gt_MC - pred_MC))
            # else:
            search_start_MC, search_end_MC = 30, 80
            gt_MC_search = gt_seg[search_start_MC:search_end_MC]
            pred_MC_search = pred_seg[search_start_MC:search_end_MC]
            gt_MC_peaks, gt_MC_props = find_peaks(gt_MC_search, prominence=1)
            pred_MC_peaks, pred_MC_props = find_peaks(pred_MC_search, prominence=1)
            gt_MC = gt_MC_peaks[0] + search_start_MC if len(gt_MC_peaks) > 0 else np.argmax(gt_MC_search) + search_start_MC
            pred_MC = pred_MC_peaks[0] + search_start_MC if len(pred_MC_peaks) > 0 else np.argmax(pred_MC_search) + search_start_MC
            timing_errors_MC.append(abs(gt_MC - pred_MC))

            # IM trough: min between MC and AO
            gt_IM_search = gt_seg[gt_MC:gt_AO] if gt_AO > gt_MC else gt_seg[gt_MC:gt_MC+1]
            pred_IM_search = pred_seg[pred_MC:pred_AO] if pred_AO > pred_MC else pred_seg[pred_MC:pred_MC+1]
            gt_IM = np.argmin(gt_IM_search) + gt_MC
            pred_IM = np.argmin(pred_IM_search) + pred_MC
            timing_errors_IM.append(abs(gt_IM - pred_IM))

            # MA peak: min between AO and 150
            search_end_MA = 150
            gt_MA_search = gt_seg[gt_AO:search_end_MA]
            pred_MA_search = pred_seg[pred_AO:search_end_MA]
            gt_MA = np.argmin(gt_MA_search) + gt_AO
            pred_MA = np.argmin(pred_MA_search) + pred_AO
            timing_errors_MA.append(abs(gt_MA - pred_MA))

            # RE peak: max between MA and 200
            if participant in ['bert_mic_wireless', 'lydia_mic_wireless, nicholas_mic_wireless']:
                search_end_RE = 170
            else:
                search_end_RE = 200
            gt_RE = RE_search(gt_seg, gt_MA, search_end_RE)
            pred_RE = RE_search(pred_seg, pred_MA, search_end_RE)
            timing_errors_RE.append(abs(gt_RE - pred_RE))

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
            ax.set_title(f"Batch {i}")
            # ax.set_xticks([])
            # ax.set_yticks([])
            ax.grid(True)

        name = os.path.basename(gt_file).split(".")[0]
        plt.suptitle(f"Participant: {participant} - {name}")
        plt.tight_layout()
        plt.savefig(f'{participant_eval_folder}/{os.path.basename(gt_file).split(".")[0]}.png')
    print(f'Total numbers of samples for {participant}: ', num_samples)

# Convert to milliseconds
timing_errors_AO = np.array(timing_errors_AO) / 500 * 1000
timing_errors_MC = np.array(timing_errors_MC) / 500 * 1000
timing_errors_IM = np.array(timing_errors_IM) / 500 * 1000
timing_errors_MA = np.array(timing_errors_MA) / 500 * 1000
timing_errors_RE = np.array(timing_errors_RE) / 500 * 1000

# Plot CDFs
plt.figure(figsize=(7,5))
legend_labels = []
for errors, label, color in zip(
    [timing_errors_MC, timing_errors_IM, timing_errors_AO, timing_errors_MA, timing_errors_RE],
    ['MC', 'IM', 'AO', 'MA', 'RE'],
    ['#297270', '#eb7852', '#16058b', '#9e169d', '#fcb431']
):
    sorted_errors = np.sort(errors)
    cdf = np.arange(1, len(sorted_errors)+1) / len(sorted_errors)
    plt.plot(sorted_errors, cdf, linestyle='-', color=color, label=label, linewidth=2)
    # Mark 50% and 95% points
    idx_50 = int(round(np.percentile(errors, 50)))
    idx_95 = int(round(np.percentile(errors, 95)))
    # plt.scatter([sorted_errors[idx_50]], [0.5], color=color, marker='o', zorder=5)
    # plt.text(sorted_errors[idx_50], 0.52, f'{sorted_errors[idx_50]:.3f}s', color=color, ha='center', va='bottom', fontsize=9)
    # plt.scatter([sorted_errors[idx_95]], [0.95], color=color, marker='o', zorder=5)
    # plt.text(sorted_errors[idx_95], 0.93, f'{sorted_errors[idx_95]:.3f}s', color=color, ha='center', va='top', fontsize=9)
    legend_labels.append(f'{label} (median={idx_50}ms, 95th={idx_95}ms)')
    print(f'{label} (median={idx_50}ms, 95th={idx_95}ms)')

plt.xlabel('Timing Error (milliseconds)', fontsize=20)
plt.ylabel('CDF', fontsize=20)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
# plt.title(f'CDF of Timing Error for AO, MC, IM, MA, RE (sample rate = 500 Hz) for {participant}')
plt.grid(True)
plt.legend(legend_labels, fontsize=16)
plt.tight_layout()
plt.savefig(f'graphs/CDF/CDF_S1_5points.png')
print(f'saved graphs/CDF/CDF_S1_5points.png')
plt.show()