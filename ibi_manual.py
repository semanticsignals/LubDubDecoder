import os
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for interactive GUI
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import pearsonr
import argparse
import json

# Interactive peak selection tool for manual IBI annotation
# Usage: python ibi_manual.py --signal_type scg --identifier siqi --group spk_earphones --mode longitudinal_1202

class InteractivePeakSelector:
    def __init__(self, gt_signal, pred_signal, batch_idx, signal_idx, identifier, group):
        self.gt_signal = gt_signal
        self.pred_signal = pred_signal
        self.batch_idx = batch_idx
        self.signal_idx = signal_idx
        self.identifier = identifier
        self.group = group
        
        # Store selected peaks
        self.gt_peaks = []
        self.pred_peaks = []
        
        # Track which signal is being edited
        self.editing_gt = True  # Start with GT
        
        # Setup the plot
        self.fig, (self.ax_gt, self.ax_pred) = plt.subplots(2, 1, figsize=(16, 10))
        self.fig.suptitle(f'{identifier} {group} - Batch {batch_idx} Signal {signal_idx}\n'
                         f'Click to add peaks | Double-click to remove nearest peak | Press SPACE to switch GT/Pred | Press ENTER to finish',
                         fontsize=12)
        
        # Plot signals
        self.ax_gt.plot(self.gt_signal, 'b-', alpha=0.7, label='GT Signal')
        self.ax_gt.set_ylabel('Amplitude', fontsize=12)
        self.ax_gt.set_title('Ground Truth (Active)' if self.editing_gt else 'Ground Truth', 
                            fontsize=14, fontweight='bold' if self.editing_gt else 'normal',
                            color='red' if self.editing_gt else 'black')
        self.ax_gt.grid(True, alpha=0.3)
        self.ax_gt.legend()
        
        self.ax_pred.plot(self.pred_signal, 'orange', alpha=0.7, label='Prediction Signal')
        self.ax_pred.set_ylabel('Amplitude', fontsize=12)
        self.ax_pred.set_xlabel('Sample Index', fontsize=12)
        self.ax_pred.set_title('Prediction' if self.editing_gt else 'Prediction (Active)',
                              fontsize=14, fontweight='bold' if not self.editing_gt else 'normal',
                              color='red' if not self.editing_gt else 'black')
        self.ax_pred.grid(True, alpha=0.3)
        self.ax_pred.legend()
        
        # Initialize scatter plots for peaks
        self.gt_scatter = self.ax_gt.scatter([], [], color='green', marker='o', s=100, 
                                            label='Selected Peaks', zorder=5)
        self.pred_scatter = self.ax_pred.scatter([], [], color='red', marker='x', s=100, 
                                                label='Selected Peaks', zorder=5)
        
        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        # Flag to track if done
        self.done = False
        
    def on_click(self, event):
        if event.inaxes is None:
            return
        
        # Determine which signal to edit based on which axis was clicked
        if event.inaxes == self.ax_gt:
            signal = self.gt_signal
            peaks = self.gt_peaks
            scatter = self.gt_scatter
            ax = self.ax_gt
            self.editing_gt = True
        elif event.inaxes == self.ax_pred:
            signal = self.pred_signal
            peaks = self.pred_peaks
            scatter = self.pred_scatter
            ax = self.ax_pred
            self.editing_gt = False
        else:
            return
        
        x_click = int(round(event.xdata))
        
        if event.dblclick:
            # Double click: remove nearest peak
            if len(peaks) > 0:
                distances = [abs(p - x_click) for p in peaks]
                nearest_idx = np.argmin(distances)
                if distances[nearest_idx] < 50:  # Only remove if within 50 samples
                    peaks.pop(nearest_idx)
                    print(f"Removed peak at {peaks[nearest_idx] if nearest_idx < len(peaks) else 'N/A'}")
        else:
            # Single click: add peak
            peaks.append(x_click)
            peaks.sort()  # Keep peaks sorted
            print(f"Added peak at {x_click} ({'GT' if event.inaxes == self.ax_gt else 'Pred'})")
        
        # Update the scatter plot
        if len(peaks) > 0:
            scatter.set_offsets(np.c_[peaks, signal[peaks]])
        else:
            scatter.set_offsets(np.empty((0, 2)))
        
        # Update title to show active signal
        self.ax_gt.set_title('Ground Truth (Active)' if self.editing_gt else 'Ground Truth',
                            fontsize=14, fontweight='bold' if self.editing_gt else 'normal',
                            color='red' if self.editing_gt else 'black')
        self.ax_pred.set_title('Prediction' if self.editing_gt else 'Prediction (Active)',
                              fontsize=14, fontweight='bold' if not self.editing_gt else 'normal',
                              color='red' if not self.editing_gt else 'black')
        
        self.fig.canvas.draw()
    
    def on_key(self, event):
        if event.key == ' ':  # Space bar: switch between GT and Pred
            self.editing_gt = not self.editing_gt
            self.ax_gt.set_title('Ground Truth (Active)' if self.editing_gt else 'Ground Truth',
                                fontsize=14, fontweight='bold' if self.editing_gt else 'normal',
                                color='red' if self.editing_gt else 'black')
            self.ax_pred.set_title('Prediction' if self.editing_gt else 'Prediction (Active)',
                                  fontsize=14, fontweight='bold' if not self.editing_gt else 'normal',
                                  color='red' if not self.editing_gt else 'black')
            print(f"Now editing: {'GT' if self.editing_gt else 'Prediction'}")
            self.fig.canvas.draw()
        elif event.key == 'enter':  # Enter: finish and close
            self.done = True
            plt.close(self.fig)
            print(f"Finished! GT peaks: {len(self.gt_peaks)}, Pred peaks: {len(self.pred_peaks)}")
    
    def get_peaks(self):
        plt.ion()  # Turn on interactive mode
        plt.show()
        # Wait for the user to close the window or press Enter
        while not self.done and plt.fignum_exists(self.fig.number):
            plt.pause(0.1)
        return np.array(self.gt_peaks, dtype=int), np.array(self.pred_peaks, dtype=int)


def evaluate_ibi_manual(signal_type, identifier, group, mode, target_fs=500):
    eval_folder = f"eval/{mode}/{signal_type}/{group}/{signal_type}_{identifier}_{group}"
    
    # Create folders for detailed and summary plots
    detail_save_folder = f"graphs/IBI_manual/{mode}/{signal_type}/{group}/{identifier}/detail"
    summary_save_folder = f"graphs/IBI_manual/{mode}/{signal_type}/{group}"
    annotations_folder = f"graphs/IBI_manual/{mode}/{signal_type}/{group}/{identifier}/annotations"
    os.makedirs(detail_save_folder, exist_ok=True)
    os.makedirs(summary_save_folder, exist_ok=True)
    os.makedirs(annotations_folder, exist_ok=True)

    # Find all groundtruth and prediction files
    gt_files = sorted([f for f in os.listdir(eval_folder) if f.startswith("groundtruth_") and f.endswith(".npy")])
    pred_files = sorted([f for f in os.listdir(eval_folder) if f.startswith("prediction_") and f.endswith(".npy")])

    all_mae = []
    all_corr = []
    all_ibi_errors = []
    all_ibi_percent_errors = []
    
    # Store all annotations
    all_annotations = {}
    
    # Track peak statistics
    total_gt_peaks = 0
    total_pred_peaks = 0

    print(f"\n{'='*80}")
    print(f"Manual IBI Annotation Tool")
    print(f"Processing {identifier} {group} - {signal_type}")
    print(f"Found {len(gt_files)} batches to process")
    print(f"{'='*80}\n")
    print("Instructions:")
    print("  - Click to add a peak")
    print("  - Double-click near a peak to remove it")
    print("  - Press SPACE to switch between GT and Prediction")
    print("  - Press ENTER when done with current segment")
    print(f"{'='*80}\n")
    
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
        batch_name = os.path.basename(gt_file).split(".")[0]
        
        # Store annotations for this batch
        batch_annotations = {}
        
        # Create a figure for saving results
        fig_results = plt.figure(figsize=(16, 8))
        
        print(f"\nProcessing batch {idx + 1}/{len(gt_files)}: {batch_name}")
        
        for b in range(batch_size):
            print(f"  Segment {b + 1}/{batch_size}...")
            
            gt_signal = gt_batch[b].squeeze()
            pred_signal = pred_batch[b].squeeze()
            
            # Interactive peak selection
            selector = InteractivePeakSelector(gt_signal, pred_signal, idx, b, identifier, group)
            gt_peaks, pred_peaks = selector.get_peaks()
            
            # Store annotations
            batch_annotations[f'segment_{b}'] = {
                'gt_peaks': gt_peaks.tolist(),
                'pred_peaks': pred_peaks.tolist()
            }
            
            # Track statistics
            total_gt_peaks += len(gt_peaks)
            total_pred_peaks += len(pred_peaks)
            
            # Calculate IBIs
            gt_ibi = np.diff(gt_peaks) / target_fs
            pred_ibi = np.diff(pred_peaks) / target_fs
            
            # Calculate metrics
            min_len = min(len(gt_ibi), len(pred_ibi))
            if min_len == 0:
                mae = 0.0
                corr = 0.0
                print(f"    Warning: No IBI pairs for segment {b}")
            else:
                gt_ibi_aligned = gt_ibi[:min_len]
                pred_ibi_aligned = pred_ibi[:min_len]
                ibi_error = np.abs(gt_ibi_aligned - pred_ibi_aligned)
                ibi_percent_error = (ibi_error / gt_ibi_aligned) * 100
                mae = np.mean(ibi_error)
                corr = pearsonr(gt_ibi_aligned, pred_ibi_aligned)[0] if len(gt_ibi_aligned) > 1 else 0.0
                all_mae.append(mae)
                all_corr.append(corr)
                all_ibi_errors.extend(ibi_error)
                all_ibi_percent_errors.extend(ibi_percent_error)
                print(f"    MAE: {mae:.3f}s, Corr: {corr:.3f}, GT peaks: {len(gt_peaks)}, Pred peaks: {len(pred_peaks)}")
            
            # Plot this segment in the results figure
            ax = plt.subplot(4, 4, b + 1)
            ax.plot(gt_signal, color='blue', alpha=0.7, label='GT')
            ax.plot(pred_signal, color='orange', alpha=0.7, label='Pred')
            ax.scatter(gt_peaks, gt_signal[gt_peaks], color='g', marker='o', s=30, label='GT Peaks')
            ax.scatter(pred_peaks, pred_signal[pred_peaks], color='r', marker='x', s=30, label='Pred Peaks')
            
            # Draw lines connecting matched peaks
            for i in range(min(len(gt_peaks), len(pred_peaks))):
                ax.plot([gt_peaks[i], pred_peaks[i]], 
                       [gt_signal[gt_peaks[i]], pred_signal[pred_peaks[i]]], 
                       color='purple', alpha=0.2, linewidth=0.5)
            
            ax.set_title(f'Sample {b}\nMAE={mae:.3f}s Corr={corr:.3f}', fontsize=8)
            ax.grid(True, alpha=0.3)
            if b == 0:
                ax.legend(fontsize=6, loc='best')
        
        # Save the batch results figure
        plt.suptitle(f'{identifier} {group} - {batch_name} (Manual Annotation)', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(detail_save_folder, f'{batch_name}.png'), dpi=100)
        plt.close(fig_results)
        
        # Save annotations to JSON
        all_annotations[batch_name] = batch_annotations
        
    # Save all annotations to file
    annotations_file = os.path.join(annotations_folder, 'manual_peaks.json')
    with open(annotations_file, 'w') as f:
        json.dump(all_annotations, f, indent=2)
    print(f"\nAnnotations saved to: {annotations_file}")
    
    # Summary metrics
    mean_mae = np.mean(all_mae) if all_mae else 0.0
    mean_corr = np.mean(all_corr) if all_corr else 0.0
    median_mae = np.median(all_mae) if all_mae else 0.0
    median_corr = np.median(all_corr) if all_corr else 0.0
    
    print(f"\n{'='*80}")
    print(f"SUMMARY STATISTICS FOR {identifier} - {signal_type.upper()} - {group}")
    print(f"{'='*80}")
    
    print(f"\nManually Annotated Peaks:")
    print(f"  Total GT peaks: {total_gt_peaks}")
    print(f"  Total Pred peaks: {total_pred_peaks}")
    
    print(f"\nIBI Metrics:")
    print(f"Mean IBI MAE: {mean_mae:.4f} s ({mean_mae * 1000:.2f} ms)")
    print(f"Median IBI MAE: {median_mae:.4f} s ({median_mae * 1000:.2f} ms)")
    print(f"Mean IBI Correlation: {mean_corr:.4f}")
    print(f"Median IBI Correlation: {median_corr:.4f}")
    
    if all_ibi_errors:
        ibi_errors_ms = np.array(all_ibi_errors) * 1000
        percentile_50 = np.percentile(ibi_errors_ms, 50)
        percentile_95 = np.percentile(ibi_errors_ms, 95)
        
        ibi_percent_errors = np.array(all_ibi_percent_errors)
        percentile_50_pct = np.percentile(ibi_percent_errors, 50)
        percentile_95_pct = np.percentile(ibi_percent_errors, 95)
        
        print(f"50th percentile IBI error: {percentile_50:.2f} ms ({percentile_50_pct:.2f}%)")
        print(f"95th percentile IBI error: {percentile_95:.2f} ms ({percentile_95_pct:.2f}%)")
        print(f"{'='*80}\n")
        
        # ===== SUMMARY PLOTS =====
        
        # 1. CDF of absolute IBI errors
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
        plt.savefig(os.path.join(summary_save_folder, f'CDF_IBI_manual_{identifier}.pdf'))
        plt.close()
        
        # 2. CDF of percentage errors
        fig, ax = plt.subplots(figsize=(7, 5))
        sorted_percent_errors = np.sort(ibi_percent_errors)
        cdf_percent = np.arange(1, len(sorted_percent_errors) + 1) / len(sorted_percent_errors)
        ax.plot(sorted_percent_errors, cdf_percent, linestyle='-', color='#16058b', linewidth=2,
                label=f'IBI % Error (median={percentile_50_pct:.1f}%, 95th={percentile_95_pct:.1f}%)')
        ax.set_xlabel('IBI Percentage Error (%)', fontsize=20)
        ax.set_ylabel('CDF', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.grid(True)
        ax.set_xlim([-1, max(50, percentile_95_pct + 5)])
        ax.legend(fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(summary_save_folder, f'CDF_IBI_percent_manual_{identifier}.pdf'))
        plt.close()
        
        # 3. Histograms
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.hist(ibi_errors_ms, bins=30, color='#297270', alpha=0.7, edgecolor='black')
        ax1.axvline(percentile_50, color='red', linestyle='--', linewidth=2, label=f'Median: {percentile_50:.1f}ms')
        ax1.axvline(percentile_95, color='orange', linestyle='--', linewidth=2, label=f'95th: {percentile_95:.1f}ms')
        ax1.set_xlabel('IBI Error (ms)', fontsize=14)
        ax1.set_ylabel('Count', fontsize=14)
        ax1.set_title('IBI Error Distribution', fontsize=16)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        ax2.hist(ibi_percent_errors, bins=30, color='#eb7852', alpha=0.7, edgecolor='black')
        ax2.axvline(percentile_50_pct, color='red', linestyle='--', linewidth=2, label=f'Median: {percentile_50_pct:.1f}%')
        ax2.axvline(percentile_95_pct, color='orange', linestyle='--', linewidth=2, label=f'95th: {percentile_95_pct:.1f}%')
        ax2.set_xlabel('IBI Percentage Error (%)', fontsize=14)
        ax2.set_ylabel('Count', fontsize=14)
        ax2.set_title('IBI % Error Distribution', fontsize=16)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(summary_save_folder, f'histogram_IBI_manual_{identifier}.png'))
        plt.close()
        
        print(f"Summary plots saved to: {summary_save_folder}")
    
    print(f"Detailed batch plots saved to: {detail_save_folder}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--signal_type', default='scg', type=str, required=False)
    parser.add_argument('--identifier', default='siqi', type=str, required=False)
    parser.add_argument('--group', default='spk_earphones', type=str, required=False)
    parser.add_argument('--mode', default='longitudinal_1202', type=str, required=False)
    parser.add_argument('--target_fs', default=500, type=int, required=False)
    args = parser.parse_args()
    evaluate_ibi_manual(args.signal_type, args.identifier, args.group, args.mode, args.target_fs)
