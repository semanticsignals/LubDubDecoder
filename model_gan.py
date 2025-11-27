import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.fft import fft2, ifft2

class SelfGatedAttention(nn.Module):
    """Self-gated soft attention unit for filtering features in skip connections"""
    def __init__(self, in_channels):
        super(SelfGatedAttention, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, in_channels // 8, 1)
        self.conv2 = nn.Conv1d(in_channels // 8, in_channels, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        attention = self.conv1(x)
        attention = F.relu(attention)
        attention = self.conv2(attention)
        attention = self.sigmoid(attention)
        return x * attention

class EncoderBlock(nn.Module):
    """Encoder block with layer normalization and leaky ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=16, stride=2):
        super(EncoderBlock, self).__init__()
        # Use padding that pairs with stride to produce consistent downsampling:
        # padding = (kernel_size - stride) // 2 (for kernel=16, stride=2 -> padding=7)
        pad = (kernel_size - stride) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding=pad)
        self.ln = None  # Will be initialized dynamically
        self.leaky_relu = nn.LeakyReLU(0.2)
        
    def forward(self, x):
        x = self.conv(x)
        # Initialize layer normalization dynamically based on input size
        if self.ln is None or self.ln.normalized_shape[1] != x.size(2):
            self.ln = nn.LayerNorm([x.size(1), x.size(2)]).to(x.device)
        x = self.ln(x)
        x = self.leaky_relu(x)
        return x

class DecoderBlock(nn.Module):
    """Decoder block with ReLU activation"""
    def __init__(self, in_channels, out_channels, kernel_size=16, stride=2):
        super(DecoderBlock, self).__init__()
        # Use matching padding formula for ConvTranspose1d so up/down sampling pairs correctly
        pad = (kernel_size - stride) // 2
        self.deconv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride, padding=pad)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.deconv(x)
        x = self.relu(x)
        return x

class AttentionUNetGenerator(nn.Module):
    """Attention U-Net Generator with self-gated attention units"""
    def __init__(self, input_channels=1, output_channels=1):
        super(AttentionUNetGenerator, self).__init__()
        
        # Encoder
        # Match padding formula used by EncoderBlock: (kernel_size - stride)//2
        self.enc1 = nn.Conv1d(input_channels, 64, 16, 2, (16 - 2)//2)  # No normalization for first layer
        self.enc2 = EncoderBlock(64, 128)
        self.enc3 = EncoderBlock(128, 256)
        self.enc4 = EncoderBlock(256, 512)
        self.enc5 = EncoderBlock(512, 512)
        self.enc6 = EncoderBlock(512, 512)
        
        # Decoder
        self.dec6 = DecoderBlock(512, 512)
        self.dec5 = DecoderBlock(1024, 512)  # 512 + 512 from skip
        self.dec4 = DecoderBlock(1024, 256)  # 512 + 512 from skip
        self.dec3 = DecoderBlock(512, 128)   # 256 + 256 from skip
        self.dec2 = DecoderBlock(256, 64)    # 128 + 128 from skip
        self.dec1 = DecoderBlock(128, 64)    # 64 + 64 from skip
        
        # Final output layer
        self.final = nn.ConvTranspose1d(64, output_channels, 16, 2, (16 - 2)//2)
        self.tanh = nn.Tanh()
        
        # Attention units for skip connections
        self.att1 = SelfGatedAttention(64)
        self.att2 = SelfGatedAttention(128)
        self.att3 = SelfGatedAttention(256)
        self.att4 = SelfGatedAttention(512)
        self.att5 = SelfGatedAttention(512)
        
    def forward(self, x):
        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)
        
        # Decoder path with attention-gated skip connections
        d6 = self.dec6(e6)
        d6 = torch.cat([d6, self.att5(e5)], dim=1)
        
        d5 = self.dec5(d6)
        d5 = torch.cat([d5, self.att4(e4)], dim=1)
        
        d4 = self.dec4(d5)
        d4 = torch.cat([d4, self.att3(e3)], dim=1)
        
        d3 = self.dec3(d4)
        d3 = torch.cat([d3, self.att2(e2)], dim=1)
        
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, self.att1(e1)], dim=1)
        
        d1 = self.dec1(d2)
        
        output = self.final(d1)
        output = self.tanh(output)
        
        return output

class TimeDomainDiscriminator(nn.Module):
    """Time domain discriminator for 1D signals"""
    def __init__(self, input_channels=1):
        super(TimeDomainDiscriminator, self).__init__()
        
        # Use same padding formula so discriminator downsamples consistently
        pad = (16 - 2)//2
        self.conv1 = nn.Conv1d(input_channels, 64, 16, 2, pad)  # No normalization for first layer
        self.conv2 = nn.Conv1d(64, 128, 16, 2, pad)
        self.conv3 = nn.Conv1d(128, 256, 16, 2, pad)
        self.conv4 = nn.Conv1d(256, 512, 16, 2, pad)
        
        # Layer normalization will be initialized dynamically
        self.ln2 = None
        self.ln3 = None
        self.ln4 = None
        
        self.leaky_relu = nn.LeakyReLU(0.2)
        
        # Final output layer
        self.final = nn.Conv1d(512, 1, 1)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.leaky_relu(x)
        
        x = self.conv2(x)
        if self.ln2 is None or self.ln2.normalized_shape[1] != x.size(2):
            self.ln2 = nn.LayerNorm([x.size(1), x.size(2)]).to(x.device)
        x = self.ln2(x)
        x = self.leaky_relu(x)
        
        x = self.conv3(x)
        if self.ln3 is None or self.ln3.normalized_shape[1] != x.size(2):
            self.ln3 = nn.LayerNorm([x.size(1), x.size(2)]).to(x.device)
        x = self.ln3(x)
        x = self.leaky_relu(x)
        
        x = self.conv4(x)
        if self.ln4 is None or self.ln4.normalized_shape[1] != x.size(2):
            self.ln4 = nn.LayerNorm([x.size(1), x.size(2)]).to(x.device)
        x = self.ln4(x)
        x = self.leaky_relu(x)
        
        x = self.final(x)
        return x

class FrequencyDomainDiscriminator(nn.Module):
    """Frequency domain discriminator for spectrograms"""
    def __init__(self, input_channels=1):
        super(FrequencyDomainDiscriminator, self).__init__()
        
        self.conv1 = nn.Conv2d(input_channels, 64, 7, 2, 3)  # No normalization for first layer
        self.conv2 = nn.Conv2d(64, 128, 7, 2, 3)
        self.conv3 = nn.Conv2d(128, 256, 7, 2, 3)
        self.conv4 = nn.Conv2d(256, 512, 7, 2, 3)
        
        # Layer normalization will be initialized dynamically
        self.ln2 = None
        self.ln3 = None
        self.ln4 = None
        
        self.leaky_relu = nn.LeakyReLU(0.2)
        
        # Final output layer
        self.final = nn.Conv2d(512, 1, 1)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.leaky_relu(x)
        
        x = self.conv2(x)
        if self.ln2 is None or self.ln2.normalized_shape[1:] != x.size()[1:]:
            self.ln2 = nn.LayerNorm([x.size(1), x.size(2), x.size(3)]).to(x.device)
        x = self.ln2(x)
        x = self.leaky_relu(x)
        
        x = self.conv3(x)
        if self.ln3 is None or self.ln3.normalized_shape[1:] != x.size()[1:]:
            self.ln3 = nn.LayerNorm([x.size(1), x.size(2), x.size(3)]).to(x.device)
        x = self.ln3(x)
        x = self.leaky_relu(x)
        
        x = self.conv4(x)
        if self.ln4 is None or self.ln4.normalized_shape[1:] != x.size()[1:]:
            self.ln4 = nn.LayerNorm([x.size(1), x.size(2), x.size(3)]).to(x.device)
        x = self.ln4(x)
        x = self.leaky_relu(x)
        
        x = self.final(x)
        return x

class SpectrogramExtractor(nn.Module):
    """Module to extract spectrograms from time-domain signals"""
    def __init__(self, n_fft=256, hop_length=128, win_length=256):
        super(SpectrogramExtractor, self).__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        
    def forward(self, x):
        # x shape: (batch, channels, time)
        batch_size, channels, time_steps = x.shape
        
        # Convert to complex spectrogram
        spec = torch.stft(x.squeeze(1), 
                         n_fft=self.n_fft, 
                         hop_length=self.hop_length, 
                         win_length=self.win_length,
                         return_complex=True)
        
        # Convert to magnitude spectrogram
        spec_mag = torch.abs(spec)
        
        # Normalize to [0, 1] range
        spec_mag = (spec_mag - spec_mag.min()) / (spec_mag.max() - spec_mag.min() + 1e-8)
        
        # Resize to 128x128 if needed
        if spec_mag.shape[-1] != 128 or spec_mag.shape[-2] != 128:
            spec_mag = F.interpolate(spec_mag.unsqueeze(1), size=(128, 128), mode='bilinear', align_corners=False)
        else:
            spec_mag = spec_mag.unsqueeze(1)
            
        return spec_mag

class CycleGAN(nn.Module):
    """Complete CycleGAN architecture with dual discriminators"""
    def __init__(self):
        super(CycleGAN, self).__init__()
        
        # Generators: I -> S and S -> I
        self.Gi = AttentionUNetGenerator(input_channels=1, output_channels=1)  # In-ear PCG to SCG
        self.Gs = AttentionUNetGenerator(input_channels=1, output_channels=1)  # SCG to In-ear PCG
        
        # Time domain discriminators
        self.Dt_I = TimeDomainDiscriminator(input_channels=1)  # For in-ear PCG
        self.Dt_S = TimeDomainDiscriminator(input_channels=1)  # For SCG
        
        # Frequency domain discriminators
        self.Df_I = FrequencyDomainDiscriminator(input_channels=1)  # For in-ear PCG spectrograms
        self.Df_S = FrequencyDomainDiscriminator(input_channels=1)  # For SCG spectrograms
        
        # Spectrogram extractor
        self.spectrogram_extractor = SpectrogramExtractor()
        
    def forward(self, inear_pcg, scg):
        # Forward cycle: I -> S -> I'
        fake_scg = self.Gi(inear_pcg)
        reconstructed_inear = self.Gs(fake_scg)
        
        # Backward cycle: S -> I -> S'
        fake_inear = self.Gs(scg)
        reconstructed_scg = self.Gi(fake_inear)
        
        return {
            'fake_scg': fake_scg,
            'reconstructed_inear': reconstructed_inear,
            'fake_inear': fake_inear,
            'reconstructed_scg': reconstructed_scg
        }
    
    def get_spectrograms(self, inear_pcg, scg):
        """Extract spectrograms for frequency domain discrimination"""
        spec_inear = self.spectrogram_extractor(inear_pcg)
        spec_scg = self.spectrogram_extractor(scg)
        return spec_inear, spec_scg

# Legacy compatibility - keep the old class name for backward compatibility
class BioSignalGAN(CycleGAN):
    """Alias for backward compatibility"""
    pass
