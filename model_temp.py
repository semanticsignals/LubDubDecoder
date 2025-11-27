import torch
import torch.nn as nn
import torch.nn.functional as F

# Here's why:
# Your task involves cross-modality conversion (acoustic to mechanical)
# You need to preserve temporal relationships
# The frequency characteristics of SCG are different from PCG

class TemporalAttention(nn.Module):
    def __init__(self, in_channels):
        super(TemporalAttention, self).__init__()
        self.query = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.key = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.value = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        batch_size, C, T = x.size()
        
        # Calculate attention scores
        proj_query = self.query(x).permute(0, 2, 1)  # B x T x C
        proj_key = self.key(x)  # B x C x T
        attention = torch.bmm(proj_query, proj_key)  # B x T x T
        attention = F.softmax(attention, dim=-1)
        
        # Apply attention
        proj_value = self.value(x)  # B x C x T
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # B x C x T
        
        # Residual connection
        out = self.gamma * out + x
        return out

class DualPathBlock(nn.Module):
    '''
    DualPathBlock:
    Processes both local features (3x1 kernel) and inter-beat features (48x1 kernel)
    Includes residual connections
    Uses batch normalization and LeakyReLU activation
    '''
    def __init__(self, in_channels, out_channels):
        super(DualPathBlock, self).__init__()
        
        # Local features path with dilated convolutions
        self.local_path = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2)
        )
        
        # Global features path with larger receptive field
        self.global_path = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=48, padding=24),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(out_channels, out_channels, kernel_size=48, padding=24),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2)
        )
        
        # Attention mechanism
        self.attention = TemporalAttention(out_channels * 2)
        
        # 1x1 conv for residual connection
        self.residual = nn.Conv1d(in_channels, out_channels * 2, kernel_size=1) if in_channels != out_channels * 2 else None
        
    def forward(self, x):
        local_features = self.local_path(x)
        global_features = self.global_path(x)
        
        # Ensure both feature maps have the same sequence length
        if local_features.shape[2] != global_features.shape[2]:
            min_length = min(local_features.shape[2], global_features.shape[2])
            local_features = local_features[:, :, :min_length]
            global_features = global_features[:, :, :min_length]
        
        # Concatenate features from both paths
        combined = torch.cat([local_features, global_features], dim=1)
        
        # Apply attention
        combined = self.attention(combined) # torch.Size([16, 128, 2500])
        
        # Add residual connection
        if self.residual:
            x = self.residual(x)
            x = x[:, :, :combined.shape[2]]
        return combined + x

class PCGtoSCG_Temp(nn.Module):
    def __init__(self):
        super(PCGtoSCG_Temp, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            # Initial conv layer with larger kernel
            nn.Conv1d(1, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.MaxPool1d(kernel_size=2),
            
            # Dual path blocks with skip connections
            DualPathBlock(64, 64),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2),
            
            DualPathBlock(128, 128),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2),
            
            DualPathBlock(256, 256),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2)
        )
        
        # Latent space processing with attention
        self.latent = nn.Sequential(
            TemporalAttention(512),
            nn.Conv1d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            TemporalAttention(512)
        )
        
        # Decoder with skip connections and attention
        self.decoder = nn.Sequential(
            # Upsampling blocks with attention
            nn.Upsample(scale_factor=2),
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            TemporalAttention(256),
            
            nn.Upsample(scale_factor=2),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            TemporalAttention(128),
            
            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            TemporalAttention(64),
            
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            
            # Final output layer
            nn.Conv1d(32, 1, kernel_size=1),
        )
        
    def forward(self, x):
        # x shape: (batch_size, 1, sequence_length)
        x = self.encoder(x)
        x = self.latent(x)
        x = self.decoder(x)
        return x
