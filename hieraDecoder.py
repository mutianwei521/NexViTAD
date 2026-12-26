import torch
import torch.nn as nn

class HierarchicalDecoder(nn.Module):
    def __init__(self, num_classes=2):
        super(HierarchicalDecoder, self).__init__()
        
        # Define channels for each scale
        self.channels = [256, 128, 64]
        
        # Upsampling and convolutional blocks for each scale
        self.upconv4 = nn.ConvTranspose2d(4096, self.channels[0], kernel_size=2, stride=2)
        self.conv4 = nn.Sequential(
            nn.Conv2d(2048 + self.channels[0], self.channels[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU(inplace=True)
        )
        
        self.upconv3 = nn.ConvTranspose2d(self.channels[0], self.channels[1], kernel_size=2, stride=2)
        self.conv3 = nn.Sequential(
            nn.Conv2d(1024 + self.channels[1], self.channels[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(self.channels[1]),
            nn.ReLU(inplace=True)
        )
        
        self.upconv2 = nn.ConvTranspose2d(self.channels[1], self.channels[2], kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(512 + self.channels[2], self.channels[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(self.channels[2]),
            nn.ReLU(inplace=True)
        )
        
        # Final upsampling to reach 224x224
        self.final_upconv = nn.ConvTranspose2d(self.channels[2], self.channels[2], kernel_size=4, stride=4)
        
        # Final projection head
        self.final_conv = nn.Sequential(
            nn.Conv2d(self.channels[2], self.channels[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(self.channels[2]),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.channels[2], num_classes, kernel_size=1)
        )
        
    def forward(self, combined_features_1, combined_features_2, combined_features_3, combined_features_4):
        # Process coarsest scale (combined_features_4: 7x7)
        x = self.upconv4(combined_features_4)  # Upsample to 14x14
        
        # Concatenate with combined_features_3 (14x14)
        x = torch.cat([x, combined_features_3], dim=1)
        x = self.conv4(x)
        
        # Process next scale
        x = self.upconv3(x)  # Upsample to 28x28
        x = torch.cat([x, combined_features_2], dim=1)
        x = self.conv3(x)
        
        # Process next scale
        x = self.upconv2(x)  # Upsample to 56x56
        x = torch.cat([x, combined_features_1], dim=1)
        x = self.conv2(x)
        
        # Final upsampling to 224x224
        x = self.final_upconv(x)  # Upsample from 56x56 to 224x224
        
        # Final projection to produce logits
        x = self.final_conv(x)
        
        return x

# # Example usage
# if __name__ == "__main__":
#     # Create sample input tensors
#     f1 = torch.randn(1, 512, 56, 56)
#     f2 = torch.randn(1, 1024, 28, 28)
#     f3 = torch.randn(1, 2048, 14, 14)
#     f4 = torch.randn(1, 4096, 7, 7)
    
#     # Initialize decoder
#     decoder = HierarchicalDecoder(num_classes=2)
    
#     # Forward pass
#     output = decoder(f1, f2, f3, f4)
    
#     print(f"Output shape: {output.shape}")  # Should be [1, 2, 224, 224]