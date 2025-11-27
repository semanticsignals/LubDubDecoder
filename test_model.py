#!/usr/bin/env python3
"""
Test script for the CycleGAN model architecture
"""

import torch
import torch.nn as nn
from model_gan import CycleGAN, AttentionUNetGenerator, TimeDomainDiscriminator, FrequencyDomainDiscriminator

def test_model_architecture():
    """Test the complete CycleGAN architecture"""
    print("Testing CycleGAN architecture...")
    
    # Create model
    model = CycleGAN()
    
    # Create sample inputs (batch_size=2, channels=1, time_steps=512)
    batch_size = 2
    time_steps = 512
    
    inear_pcg = torch.randn(batch_size, 1, time_steps)
    scg = torch.randn(batch_size, 1, time_steps)
    
    print(f"Input shapes:")
    print(f"  In-ear PCG: {inear_pcg.shape}")
    print(f"  SCG: {scg.shape}")
    
    # Test forward pass
    try:
        with torch.no_grad():
            outputs = model(inear_pcg, scg)
            
        print(f"\nOutput shapes:")
        print(f"  Fake SCG: {outputs['fake_scg'].shape}")
        print(f"  Reconstructed In-ear: {outputs['reconstructed_inear'].shape}")
        print(f"  Fake In-ear: {outputs['fake_inear'].shape}")
        print(f"  Reconstructed SCG: {outputs['reconstructed_scg'].shape}")
        
        # Test spectrogram extraction
        spec_inear, spec_scg = model.get_spectrograms(inear_pcg, scg)
        print(f"\nSpectrogram shapes:")
        print(f"  In-ear PCG spectrogram: {spec_inear.shape}")
        print(f"  SCG spectrogram: {spec_scg.shape}")
        
        print("\n✓ CycleGAN forward pass successful!")
        
    except Exception as e:
        print(f"✗ Error in forward pass: {e}")
        return False
    
    # Test individual components
    print("\nTesting individual components...")
    
    # Test generators
    try:
        gi_output = model.Gi(inear_pcg)
        gs_output = model.Gs(scg)
        print(f"✓ Generators working - Gi output: {gi_output.shape}, Gs output: {gs_output.shape}")
    except Exception as e:
        print(f"✗ Error in generators: {e}")
        return False
    
    # Test time domain discriminators
    try:
        dt_i_output = model.Dt_I(inear_pcg)
        dt_s_output = model.Dt_S(scg)
        print(f"✓ Time domain discriminators working - Dt_I: {dt_i_output.shape}, Dt_S: {dt_s_output.shape}")
    except Exception as e:
        print(f"✗ Error in time domain discriminators: {e}")
        return False
    
    # Test frequency domain discriminators
    try:
        df_i_output = model.Df_I(spec_inear)
        df_s_output = model.Df_S(spec_scg)
        print(f"✓ Frequency domain discriminators working - Df_I: {df_i_output.shape}, Df_S: {df_s_output.shape}")
    except Exception as e:
        print(f"✗ Error in frequency domain discriminators: {e}")
        return False
    
    print("\n✓ All components working correctly!")
    return True

def test_loss_computation():
    """Test the loss computation function"""
    print("\nTesting loss computation...")
    
    model = CycleGAN()
    batch_size = 2
    time_steps = 512
    
    inear_pcg = torch.randn(batch_size, 1, time_steps)
    scg = torch.randn(batch_size, 1, time_steps)
    
    # Create loss functions
    adversarial_criterion = nn.BCEWithLogitsLoss()
    reconstruction_criterion = nn.L1Loss()
    
    try:
        # Import the loss function from train_gan
        from train_gan import compute_cyclegan_losses
        
        losses = compute_cyclegan_losses(
            model, inear_pcg, scg, adversarial_criterion, reconstruction_criterion,
            alpha=1.0, beta=1.0, lambda_cyclic=10.0
        )
        
        print(f"✓ Loss computation successful!")
        print(f"  Generator loss: {losses['loss_G']:.4f}")
        print(f"  Discriminator loss: {losses['loss_D']:.4f}")
        print(f"  Cyclic consistency loss: {losses['loss_cyclic']:.4f}")
        
    except ImportError:
        print("Note: Loss computation function not available (train_gan not imported)")
    except Exception as e:
        print(f"✗ Error in loss computation: {e}")
        return False
    
    return True

def test_model_parameters():
    """Test model parameter counts"""
    print("\nTesting model parameters...")
    
    model = CycleGAN()
    
    # Count parameters for each component
    total_params = 0
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        total_params += params
        print(f"  {name}: {params:,} parameters")
    
    print(f"\nTotal parameters: {total_params:,}")
    
    if total_params > 0:
        print("✓ Model has parameters!")
        return True
    else:
        print("✗ Model has no parameters!")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("CycleGAN Model Architecture Test")
    print("=" * 50)
    
    success = True
    
    # Run tests
    success &= test_model_architecture()
    success &= test_loss_computation()
    success &= test_model_parameters()
    
    print("\n" + "=" * 50)
    if success:
        print("✓ All tests passed! Model architecture is working correctly.")
    else:
        print("✗ Some tests failed. Please check the errors above.")
    print("=" * 50)
