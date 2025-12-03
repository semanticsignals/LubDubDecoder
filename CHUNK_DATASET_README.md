# MultiSignalChunkDataset - Inter-Beat Feature Learning

## Overview
New dataset class for learning **inter-beat features** using multi-beat chunks (3-5 seconds) instead of single cardiac cycles.

## Key Features
✓ **Multi-beat chunks**: 3-5 second segments capturing multiple heartbeats  
✓ **No label cycle CSV required**: Uses sliding window on continuous signal  
✓ **Time-stretching augmentation**: Simulates different heart rates (BPM variation)  
✓ **Sliding window**: Generates more training samples with overlap  
✓ **Compatible**: Works with existing training scripts (train_longitudinal.py, train_exercise.py)  

## Quick Start

### 1. Import the new dataset
```python
from dataset import MultiSignalChunkDataset
```

### 2. Replace existing dataset loading

**OLD (intra-beat, single cycle):**
```python
train_dataset = MultiSignalAugmentDataset(
    identifiers=['siqi'], 
    groups=['spk_earphones'], 
    signal_type='scg',
    data_path=data_folder, 
    config_path=config_folder, 
    label_path=label_folder,  # ← Needs label cycle CSV
    cycle_num=60
)
```

**NEW (inter-beat, multi-cycle):**
```python
train_dataset = MultiSignalChunkDataset(
    identifiers=['siqi'],
    groups=['spk_earphones'],
    signal_type='scg',
    chunk_duration=3.0,      # 3 seconds = ~3-5 heartbeats
    window_stride=1.5,       # 50% overlap
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(60, 100),     # Augmentation: 60-100 BPM
    bpm_step=10,             # Steps: 60, 70, 80, 90, 100
    exercise=False
)
```

### 3. Use in training (no other changes needed!)
```python
# DataLoader works exactly the same
train_dataloader = DataLoader(
    train_dataset, 
    batch_size=16, 
    shuffle=True, 
    collate_fn=collate_fn_processed
)

# Training loop unchanged
for inearpcg_signal, target_signal, info in train_dataloader:
    # ... your existing training code ...
```

## Parameters

| Parameter | Type | Description | Recommended Values |
|-----------|------|-------------|-------------------|
| `chunk_duration` | float | Duration in seconds | 3.0 (training), 5.0 (more context) |
| `window_stride` | float | Stride for sliding window | 1.5 (50% overlap), 3.0 (no overlap) |
| `bpm_range` | tuple | (min, max) BPM for augmentation | (60, 100) train, (75, 75) eval |
| `bpm_step` | int | BPM increment | 10 (train), 1 (eval, no aug) |
| `exercise` | bool | Load exercise data | False (normal), True (exercise) |

## Examples

### Example 1: Training for Longitudinal Study
```python
# Load normal data for training
train_dataset = MultiSignalChunkDataset(
    identifiers=['siqi'],
    groups=['spk_earphones'],
    signal_type='scg',
    chunk_duration=3.0,
    window_stride=1.5,
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(60, 100),
    bpm_step=10,
    exercise=False
)

# Load 1-week data for evaluation (no augmentation)
eval_dataset = MultiSignalChunkDataset(
    identifiers=['siqi'],
    groups=['spk_earphones_1week'],  # ← 1-week group
    signal_type='scg',
    chunk_duration=3.0,
    window_stride=3.0,  # Larger stride for faster eval
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(75, 75),  # No augmentation
    bpm_step=1,
    exercise=False
)
```

### Example 2: Exercise Study
```python
# Train on normal data
train_dataset = MultiSignalChunkDataset(
    identifiers=['siqi'],
    groups=['spk_earphones'],
    signal_type='scg',
    chunk_duration=3.0,
    window_stride=1.5,
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(60, 100),
    bpm_step=10,
    exercise=False  # Normal data
)

# Evaluate on exercise data
eval_dataset = MultiSignalChunkDataset(
    identifiers=['siqi'],
    groups=['spk_earphones'],
    signal_type='scg',
    chunk_duration=3.0,
    window_stride=3.0,
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(75, 75),  # No augmentation
    bpm_step=1,
    exercise=True  # Exercise data
)
```

## Integration with Existing Scripts

### train_longitudinal.py
```python
# Replace lines ~217-230 (training dataset loading)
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
    exercise=(mode == 'exercise')
)

# Replace lines ~243-265 (evaluation dataset loading)
eval_dataset = MultiSignalChunkDataset(
    identifiers=identifier_list,
    groups=eval_groups,
    signal_type=signal_type,
    chunk_duration=3.0,
    window_stride=3.0,
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(75, 75),
    bpm_step=1,
    exercise=(mode == 'exercise')
)
```

### train_exercise.py
```python
# Replace lines ~186-194 (training dataset loading)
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
    exercise=False
)

# Replace lines ~201-210 (evaluation dataset loading)
eval_dataset = MultiSignalChunkDataset(
    identifiers=identifier_list,
    groups=groups,
    signal_type=signal_type,
    chunk_duration=3.0,
    window_stride=3.0,
    data_path=data_folder,
    config_path=config_folder,
    bpm_range=(75, 75),
    bpm_step=1,
    exercise=True
)
```

## Technical Details

### Chunk Size Calculation
- **3 seconds** at 500 Hz = 1500 samples
- **5 seconds** at 500 Hz = 2500 samples
- Typical heart rate: 60-100 BPM → 3-5 beats per 3-second chunk

### Time-Stretching Augmentation
- Simulates different heart rates without changing pitch
- Uses interpolation to stretch/compress time axis
- Pads or trims to maintain consistent chunk length
- Example: BPM 60→100 creates 5 variations of each chunk

### Data Processing Pipeline
1. Load config (same as existing datasets)
2. Load and resample signals to target fs
3. Apply cutoff and alignment
4. Filter (5-45 Hz bandpass) and normalize
5. Extract chunks with sliding window
6. Apply BPM-based time-stretching
7. Return as PyTorch tensors

## Advantages vs. Single-Cycle Dataset

| Feature | Single Cycle | Multi-Beat Chunks |
|---------|--------------|-------------------|
| Learning scope | Intra-beat only | Inter-beat patterns |
| Requires labels | Yes (cycle CSV) | No (sliding window) |
| Heart rate robustness | Limited | High (BPM augmentation) |
| Training samples | ~60 per subject | 100s-1000s per subject |
| Generalization | Single beats | Beat sequences |

## Testing
Run the test script to verify installation:
```bash
python test_chunk_dataset.py
```

## Notes
- Model architecture may need adjustment for longer sequences (1500-2500 samples vs. 400)
- Consider using deeper models or attention mechanisms for inter-beat learning
- Evaluation might be slower due to longer sequences
- Memory usage will increase with longer chunks
