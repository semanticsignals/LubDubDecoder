import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt

from utils import filter_and_trim

def read_and_plot_scg(directory, csv_file_path):
    # Read the CSV file
    data = pd.read_csv(csv_file_path)

    # Ensure the file has the correct number of columns
    if data.shape[1] != 7:
        raise ValueError("The CSV file must have 7 columns: timestamp, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z")

    # Extract accelerometer and gyroscope data
    acc_data = data[['acc_x', 'acc_y', 'acc_z']].values
    gyro_data = data[['gyro_x', 'gyro_y', 'gyro_z']].values

    # Assume the original sampling rate is 614 Hz
    original_fs = 614  # Original sampling frequency
    target_fs = 1000   # Target sampling frequency
    num_samples = len(acc_data)
    original_timestamps = np.arange(0, num_samples / original_fs, 1 / original_fs)
    target_timestamps = np.arange(0, original_timestamps[-1], 1 / target_fs)

    # Resample accelerometer and gyroscope data
    acc_resampled = np.zeros((len(target_timestamps), 3))
    gyro_resampled = np.zeros((len(target_timestamps), 3))
    for i in range(3):  # Interpolate each axis (x, y, z)
        acc_resampled[:, i] = np.interp(target_timestamps, original_timestamps, acc_data[:, i])
        gyro_resampled[:, i] = np.interp(target_timestamps, original_timestamps, gyro_data[:, i])

    # Filter and trim the signals
    acc_resampled = filter_and_trim(acc_resampled, threshold_factor=3)
    gyro_resampled = filter_and_trim(gyro_resampled, threshold_factor=3)
    # Plot the data
    plt.figure(figsize=(12, 8))

    # Subplot for accelerometer data
    plt.subplot(2, 1, 1)
    target_timestamps = np.arange(0, len(acc_resampled) / target_fs, 1 / target_fs)
    plt.plot(target_timestamps, acc_resampled[:, 0], label='Acc X')
    plt.plot(target_timestamps, acc_resampled[:, 1], label='Acc Y')
    plt.plot(target_timestamps, acc_resampled[:, 2], label='Acc Z')
    plt.title('Accelerometer Data (Resampled to 1000 Hz)')
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration')
    plt.legend()
    plt.grid()

    # Subplot for gyroscope data
    plt.subplot(2, 1, 2)
    target_timestamps = np.arange(0, len(gyro_resampled) / target_fs, 1 / target_fs)
    plt.plot(target_timestamps, gyro_resampled[:, 0], label='Gyro X')
    plt.plot(target_timestamps, gyro_resampled[:, 1], label='Gyro Y')
    plt.plot(target_timestamps, gyro_resampled[:, 2], label='Gyro Z')
    plt.title('Gyroscope Data (Resampled to 1000 Hz)')
    plt.xlabel('Time (s)')
    plt.ylabel('Angular Velocity')
    plt.legend()
    plt.grid()

    # Show the plot
    plt.tight_layout()
    plt.savefig(os.path.join(directory, os.path.basename(csv_file_path) + '_resampled.png'))
    plt.show()

# Example usage
# Replace 'path_to_csv_file.csv' with the actual path to your SCG data CSV file
read_and_plot_scg('data', 'data/ZXYX_BCG_processed.csv')