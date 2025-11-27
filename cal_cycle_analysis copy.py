import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Base path
base_path = "eval/cross/scg/spk_earphones"

# Get all calibration folders and extract cycle numbers
cal_folders = [f for f in os.listdir(base_path) if f.startswith("scg_cal_") and '10ep' in f and f.endswith("_spk_earphones")]
cal_cycles = []
for folder in cal_folders:
    # Extract the cycle number from folder name like "scg_cal_10_spk_earphones"
    parts = folder.split("_")
    cycle_num = int(parts[2])  # The number is at index 2
    cal_cycles.append(cycle_num)

# Exclude cycle 0 and sort by cycle number
sorted_cycles = sorted([c for c in cal_cycles if c != 0 and c!=13])
print(f"Found calibration cycles (excluding 0): {sorted_cycles}")
# Initialize lists to store results
cycle_numbers = []
avg_sims = []
avg_sois = []
avg_sims_stds = []  # Store std dev for SIM

# Process each calibration cycle
for cycle in sorted_cycles:
    folder_name = f"scg_cal_{cycle}_10ep_spk_earphones"
    folder_path = os.path.join(base_path, folder_name)
    csv_file = f"cal_{cycle}_10ep_summary.csv"
    csv_file_1 = f"cal_{cycle}_summary.csv"
    csv_path = os.path.join(folder_path, csv_file)
    csv_path_1 = os.path.join(folder_path, csv_file_1)
    
    # Prefer the _1.csv file if it exists
    if os.path.exists(csv_path_1):
        df = pd.read_csv(csv_path_1)
        print(f"\nProcessing cycle {cycle} (using _1.csv):")
        print(f"CSV columns: {df.columns.tolist()}")
        print(f"Number of subjects: {len(df)}")
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"\nProcessing cycle {cycle} (using .csv):")
        print(f"CSV columns: {df.columns.tolist()}")
        print(f"Number of subjects: {len(df)}")
    else:
        print(f"Warning: No summary file found for cycle {cycle} in {folder_path}")
        continue
    
    # Calculate average of all subjects' Avg Sim and Avg SOI for "after" rows only
    if 'Avg Sim' in df.columns and 'Avg SOI' in df.columns and 'Before/After' in df.columns:
        # Filter to only "after" rows
        after_df = df[df['Before/After'] == 'after']
        if len(after_df) > 0:
            avg_sim = after_df['Avg Sim'].mean()
            avg_soi = after_df['Avg SOI'].mean()
            std_sim = after_df['Avg Sim'].std()
            
            cycle_numbers.append(cycle)
            avg_sims.append(avg_sim)
            avg_sois.append(avg_soi)
            avg_sims_stds.append(std_sim)
            
            print(f"Average Sim (after): {avg_sim:.4f} ± {std_sim:.4f}")
            print(f"Average SOI (after): {avg_soi:.4f}")
            print(f"Number of 'after' subjects: {len(after_df)}")
        else:
            print(f"Warning: No 'after' rows found in summary file for cycle {cycle}")
    else:
        print(f"Warning: Required columns not found in summary file for cycle {cycle}")

# Subsample cycles: only plot 1,3,5,7,9,11,20,40
selected_cycles = [1, 3, 5, 7, 9, 11, 20]
sub_idx = [i for i, c in enumerate(cycle_numbers) if c in selected_cycles]
plot_cycles = [cycle_numbers[i] for i in sub_idx]
plot_sims = [avg_sims[i] for i in sub_idx]
plot_sims_stds = [avg_sims_stds[i] for i in sub_idx]

# Create line plot with uniform x-ticks
if plot_cycles:
    fig, ax1 = plt.subplots(figsize=(6, 6))
    ax1.errorbar(plot_cycles, plot_sims, yerr=plot_sims_stds, fmt='o-', linewidth=2, markersize=8, capsize=6, label='Average SIM', color='#16058b')
    ax1.set_xlabel('Calibration Cycles', fontsize=16)
    ax1.set_ylabel('Pearson Correlation', fontsize=16)
    ax1.set_ylim(0, 1.1)
    # Set uniform x-ticks (every 2 cycles from min to max, or customize as needed)
    min_cycle = min(selected_cycles)
    max_cycle = max(selected_cycles)
    xticks = np.arange(min_cycle, max_cycle + 3, 5)
    ax1.set_xticks(xticks)
    ax1.tick_params(axis='x', labelsize=14)
    ax1.tick_params(axis='y', labelsize=14)
    # ax1.grid(True, alpha=0.3)
    # Add second x-axis on top for seconds (1 cycle = 0.8s)
    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_xticks(xticks)
    ax2.set_xticklabels([f'{cycle * 0.8:.1f}' for cycle in xticks])
    ax2.set_xlabel('Time (seconds)', fontsize=16)
    ax2.tick_params(axis='x', labelsize=14)
    ax1.spines['top'].set_visible(False)
    ax2.spines['bottom'].set_visible(False)
    ax1.legend(fontsize=14)
    plt.tight_layout()
    
    # Save the plot
    save_path = "graphs/cal_cycle_analysis_upd.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {save_path}")
    plt.show()
    
    # Print summary
    print(f"\nSummary:")
    print(f"Calibration cycles analyzed: {plot_cycles}")
    print(f"SIM scores: {[f'{x:.4f}' for x in plot_sims]}")
    print(f"SIM std devs: {[f'{x:.4f}' for x in plot_sims_stds]}")
else:
    print("No selected cycles found to plot!")
