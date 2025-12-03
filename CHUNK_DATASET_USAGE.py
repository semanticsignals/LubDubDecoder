"""
Example: How to use MultiSignalChunkDataset in training scripts.
This shows the modifications needed for train_longitudinal.py or train_exercise.py
"""

# USAGE EXAMPLE 1: In train_longitudinal.py
# ==========================================

# Original code (learning intra-beat features):
# from dataset import MultiSignalSegmentDataset, MultiSignalAugmentDataset

# NEW code (learning inter-beat features):
from dataset import MultiSignalChunkDataset

# When loading training dataset, replace this:
# train_dataset = MultiSignalAugmentDataset(
#     identifiers=identifier_list, 
#     groups=groups, 
#     signal_type=signal_type, 
#     data_path=data_folder, 
#     config_path=config_folder, 
#     label_path=label_folder,  # <-- NOT NEEDED for chunk dataset
#     cycle_num=cycle_num
# )

# With this:
train_dataset = MultiSignalChunkDataset(
    identifiers=identifier_list,
    groups=groups,
    signal_type=signal_type,
    chunk_duration=3.0,      # 3 or 5 seconds for inter-beat learning
    window_stride=1.5,       # 1.5s stride for 50% overlap
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(60, 100),     # Time-stretching augmentation
    bpm_step=10,
    exercise=False           # or True for exercise data
)

# When loading evaluation dataset, replace this:
# eval_dataset = MultiSignalSegmentDataset(
#     identifiers=identifier_list, 
#     groups=eval_groups,     # e.g., ['spk_earphones_1week']
#     signal_type=signal_type, 
#     data_path=data_folder, 
#     config_path=config_folder, 
#     label_path=label_folder,  # <-- NOT NEEDED
#     cycle_num=cycle_num,
#     exercise=False
# )

# With this:
eval_dataset = MultiSignalChunkDataset(
    identifiers=identifier_list,
    groups=eval_groups,      # e.g., ['spk_earphones_1week']
    signal_type=signal_type,
    chunk_duration=3.0,      # Same as training
    window_stride=1.5,       # Can use larger stride for faster eval
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(75, 75),      # No augmentation for evaluation (single BPM)
    bpm_step=1,
    exercise=False
)

# The rest of the training code remains the SAME!
# DataLoader, model, training loop all work without changes


# USAGE EXAMPLE 2: In train_exercise.py
# ======================================

# For training on normal data before exercise:
train_dataset = MultiSignalChunkDataset(
    identifiers=identifier_list,
    groups=groups,
    signal_type=signal_type,
    chunk_duration=3.0,
    window_stride=1.5,
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(60, 100),
    bpm_step=10,
    exercise=False  # Normal data
)

# For evaluating on exercise data:
eval_dataset = MultiSignalChunkDataset(
    identifiers=identifier_list,
    groups=groups,
    signal_type=signal_type,
    chunk_duration=3.0,
    window_stride=1.5,
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(75, 75),  # No augmentation for evaluation
    bpm_step=1,
    exercise=True  # Exercise data
)


# CONFIGURATION OPTIONS
# ======================

print("""
Key Parameters for MultiSignalChunkDataset:

1. chunk_duration (float): 
   - 3.0 for 3-second chunks (recommended for training)
   - 5.0 for 5-second chunks (more context but slower)
   - At 500Hz: 3s = 1500 samples, 5s = 2500 samples

2. window_stride (float):
   - 1.5 for 50% overlap (recommended for training)
   - 3.0 for non-overlapping windows (faster, less data)
   - For evaluation: can use larger stride for speed

3. bpm_range (tuple):
   - (60, 100) for training: augments data with different heart rates
   - (75, 75) for evaluation: no augmentation, only reference BPM
   - Simulates different heart rate conditions

4. bpm_step (int):
   - 10 for training: creates variations at 60, 70, 80, 90, 100 BPM
   - 5 for more augmentation: 60, 65, 70, 75, 80, 85, 90, 95, 100 BPM
   - 1 for evaluation: no augmentation

5. exercise (bool):
   - False: loads normal data (e.g., siqi_spk_earphones)
   - True: loads exercise data (e.g., siqi_spk_earphones_exercise)

Benefits:
✓ Learns inter-beat patterns (rhythm, variability)
✓ More robust to heart rate variations
✓ No dependency on cycle labels (easier to apply to new data)
✓ Sliding window provides more training samples
✓ Time-stretching augmentation improves generalization
""")
