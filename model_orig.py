import torch
import torch.nn as nn

# Here's why:
# Your task involves cross-modality conversion (acoustic to mechanical)
# You need to preserve temporal relationships
# The frequency characteristics of SCG are different from in-ear phonocardiogram

class DualPathBlock(nn.Module):
    '''
    DualPathBlock:
    Processes both local features (3x1 kernel) and inter-beat features (48x1 kernel)
    Includes residual connections
    Uses batch normalization and LeakyReLU activation
    '''
    def __init__(self, in_channels, out_channels):
        super(DualPathBlock, self).__init__()
        
        # Local features path (3x1 kernel)
        self.local_path = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2)
        )
        
        # Inter-beat features path (48x1 kernel)
        self.global_path = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=48, padding=24),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(out_channels, out_channels, kernel_size=48, padding=24),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2)
        )
        
        # 1x1 conv for residual connection if dimensions don't match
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
        
        # Add residual connection
        if self.residual:
            x = self.residual(x)
            x = x[:, :, :combined.shape[2]]  # Crop residual to match combined length
        return combined + x

class PCGtoSCG_Orig(nn.Module):
    def __init__(self):
        super(PCGtoSCG_Orig, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            # Initial conv layer
            nn.Conv1d(1, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.MaxPool1d(kernel_size=2),
            
            # Dual path blocks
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
        
        # Latent space processing
        self.latent = nn.Sequential(
            nn.Conv1d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            # Upsampling blocks
            nn.Upsample(scale_factor=2),
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            
            nn.Upsample(scale_factor=2),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            
            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            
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
