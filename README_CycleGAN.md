# CycleGAN for In-ear PCG to SCG/GCG Signal Transformation

This implementation provides a CycleGAN-based approach for transforming in-ear PCG (Phonocardiogram) signals to target signal forms (SCG - Seismocardiogram or GCG - Gyrocardiogram) using an unpaired training strategy.

## Architecture Overview

### Generators (Gi and Gs)
- **Gi**: Transforms in-ear PCG signals to SCG signals (I → S)
- **Gs**: Transforms SCG signals to in-ear PCG signals (S → I)
- Both use **Attention U-Net** architecture with self-gated soft attention units
- Input: 1×512 data points
- Encoder: 6 blocks with increasing filters (64, 128, 256, 512, 512, 512)
- Decoder: 6 blocks with decreasing filters, using skip connections with attention gates
- Kernel size: 1×16, Stride: 2
- Activation: Leaky ReLU (encoder), ReLU (decoder), Tanh (output)

### Dual Discriminators

#### Time Domain Discriminators (Dt_I, Dt_S)
- Input: 1×512 time-series signals
- 4 convolutional layers with increasing filters (64, 128, 256, 512)
- Kernel size: 1×16, Stride: 2
- Layer normalization + Leaky ReLU activation

#### Frequency Domain Discriminators (Df_I, Df_S)
- Input: 128×128 spectrograms
- 4 convolutional layers with increasing filters (64, 128, 256, 512)
- Kernel size: 7×7, Stride: 2
- Layer normalization + Leaky ReLU activation

### Spectrogram Extraction
- Uses Short-Time Fourier Transform (STFT)
- Parameters: n_fft=256, hop_length=128, win_length=256
- Output resized to 128×128 for discriminator input

## Loss Function

The complete loss function combines multiple components:

```
Final Loss = αLadv(Gi, Dt_I) + αLadv(Gs, Dt_S) + βLadv(Gi, Df_I) + βLadv(Gs, Df_S) + λLcyclic(GI, GS)
```

Where:
- **α**: Weight for time domain adversarial losses
- **β**: Weight for frequency domain adversarial losses  
- **λ**: Weight for cyclic consistency loss
- **Ladv**: Adversarial loss (BCE with logits)
- **Lcyclic**: Cyclic consistency loss (L1 loss)

## Training Process

### Unpaired Training Strategy
- **No paired data required**: Can train with separate in-ear PCG and SCG datasets
- **Bidirectional mapping**: Learns both I→S and S→I transformations
- **Cyclic consistency**: Ensures I→S→I' ≈ I and S→I→S' ≈ S

### Training Steps
1. **Discriminator Training**: Update all discriminators (Dt_I, Dt_S, Df_I, Df_S)
2. **Generator Training**: Update both generators (Gi, Gs) with combined losses
3. **Loss Balancing**: Separate optimizers for generators and discriminators

### Hyperparameters
- Learning rate: 1e-4 (default)
- Batch size: 16 (default)
- α (time domain weight): 1.0 (default)
- β (frequency domain weight): 1.0 (default)
- λ (cyclic consistency weight): 10.0 (default)

## Usage

### Training
```bash
python train_gan.py \
    --data_folder /path/to/data \
    --config_folder /path/to/config \
    --label_folder /path/to/labels \
    --signal_type scg \
    --batch_size 16 \
    --learning_rate 1e-4 \
    --num_epochs 20 \
    --alpha 1.0 \
    --beta 1.0 \
    --lambda_cyclic 10.0
```

### Testing Model Architecture
```bash
python test_model.py
```

## Key Features

### 1. Attention Mechanism
- Self-gated soft attention units filter skip connection features
- Improves focus on salient cardiac features
- Better gradient flow through U-Net architecture

### 2. Dual Domain Discrimination
- **Time domain**: Preserves temporal cardiac patterns
- **Frequency domain**: Maintains spectral characteristics
- Comprehensive signal quality assessment

### 3. Unpaired Training
- Eliminates need for synchronized in-ear PCG and SCG recordings
- More practical for real-world applications
- Enables training with larger, independent datasets

### 4. Cyclic Consistency
- Ensures bidirectional mapping quality
- Prevents mode collapse in generators
- Maintains signal integrity across transformations

## Model Components

### Core Classes
- `CycleGAN`: Main model with generators and discriminators
- `AttentionUNetGenerator`: Attention-based U-Net generator
- `TimeDomainDiscriminator`: 1D signal discriminator
- `FrequencyDomainDiscriminator`: 2D spectrogram discriminator
- `SpectrogramExtractor`: STFT-based frequency domain conversion

### Backward Compatibility
- `BioSignalGAN` class maintained as alias for existing code

## Advantages Over Traditional GANs

1. **Unpaired Training**: No need for synchronized recordings
2. **Bidirectional Mapping**: Learns both transformation directions
3. **Dual Domain Preservation**: Maintains quality in time and frequency domains
4. **Attention Mechanism**: Better feature focus and gradient flow
5. **Cyclic Consistency**: Prevents mode collapse and improves stability

## Applications

- **Clinical Research**: Transform in-ear PCG to standard cardiac signals
- **Wearable Devices**: Generate SCG/GCG from in-ear sensors
- **Data Augmentation**: Create synthetic cardiac signals for training
- **Signal Quality Enhancement**: Improve in-ear PCG signal characteristics

## Requirements

- PyTorch >= 1.8.0
- NumPy
- SciPy
- scikit-learn
- tqdm

## Notes

- Input signals should be 512 samples long
- Spectrograms are automatically computed and resized to 128×128
- Layer normalization dimensions are hardcoded for 512-length inputs
- The model can handle both SCG and GCG target modalities
- Training can be extended to handle multiple target modalities simultaneously

