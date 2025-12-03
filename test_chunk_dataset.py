"""
Test script to demonstrate MultiSignalChunkDataset usage.
This dataset is designed for learning inter-beat features with 3-5 second chunks.
"""
from dataset import MultiSignalChunkDataset
from utils import collate_fn_processed
from torch.utils.data import DataLoader
import torch

# Test parameters
data_folder = "/ocean/projects/cis250008p/szhang22/lubdub/data"
config_folder = "/ocean/projects/cis250008p/szhang22/lubdub/data_label/label_output"
identifiers = ['siqi']
groups = ['spk_earphones']
signal_type = 'scg'

print("="*80)
print("Testing MultiSignalChunkDataset - Inter-beat Feature Learning")
print("="*80)

# Example 1: 3-second chunks with sliding window
print("\n1. Creating 3-second chunk dataset...")
dataset_3s = MultiSignalChunkDataset(
    identifiers=identifiers,
    groups=groups,
    signal_type=signal_type,
    chunk_duration=3.0,  # 3 seconds
    window_stride=1.5,   # 1.5 second stride (50% overlap)
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(60, 100),  # BPM augmentation range
    bpm_step=10,          # BPM step
    exercise=False
)

print(f"\n3-second dataset size: {len(dataset_3s)} samples")
print(f"Sample shape: {dataset_3s[0][0].shape} (in-ear), {dataset_3s[0][1].shape} (target)")
print(f"Expected samples per chunk: 3.0s * 500Hz = 1500 samples")

# Example 2: 5-second chunks with sliding window
print("\n2. Creating 5-second chunk dataset...")
dataset_5s = MultiSignalChunkDataset(
    identifiers=identifiers,
    groups=groups,
    signal_type=signal_type,
    chunk_duration=5.0,  # 5 seconds
    window_stride=2.5,   # 2.5 second stride (50% overlap)
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(60, 100),
    bpm_step=10,
    exercise=False
)

print(f"\n5-second dataset size: {len(dataset_5s)} samples")
print(f"Sample shape: {dataset_5s[0][0].shape} (in-ear), {dataset_5s[0][1].shape} (target)")
print(f"Expected samples per chunk: 5.0s * 500Hz = 2500 samples")

# Example 3: Test with DataLoader
print("\n3. Testing with DataLoader...")
dataloader = DataLoader(
    dataset_3s, 
    batch_size=16, 
    shuffle=True, 
    collate_fn=collate_fn_processed
)

for batch_idx, (inear_batch, target_batch, info_batch) in enumerate(dataloader):
    print(f"\nBatch {batch_idx + 1}:")
    print(f"  In-ear shape: {inear_batch.shape}")
    print(f"  Target shape: {target_batch.shape}")
    print(f"  Info: {info_batch[0]}")
    if batch_idx >= 2:  # Only show first 3 batches
        break

# Example 4: Compare with exercise data
print("\n4. Testing with exercise data...")
dataset_exercise = MultiSignalChunkDataset(
    identifiers=identifiers,
    groups=groups,
    signal_type=signal_type,
    chunk_duration=3.0,
    window_stride=1.5,
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(60, 100),
    bpm_step=10,
    exercise=True  # Load exercise data
)

print(f"\nExercise dataset size: {len(dataset_exercise)} samples")

print("\n" + "="*80)
print("Key Features of MultiSignalChunkDataset:")
print("="*80)
print("✓ Multi-beat chunks (3-5 seconds) for inter-beat learning")
print("✓ NO label cycle CSV required - uses sliding window")
print("✓ Time-stretching augmentation (BPM variation)")
print("✓ Configurable chunk duration and stride")
print("✓ Compatible with train_longitudinal.py and train_exercise.py")
print("✓ Uses same config files for consistency")
print("="*80)
