import os
import torch
import torch.nn as nn
import torch.nn.functional as F

if os.environ.get('TORCH_HUB_DIR'):              # optional: folder with the torch.hub cache (encoder code and weights)
    torch.hub.set_dir(os.environ['TORCH_HUB_DIR'])


class DinoFeatureProjection(nn.Module):
    def __init__(self, input_dim=384):
        super(DinoFeatureProjection, self).__init__()
        
        # Define the projection layers for each feature size (1x1 convs)
        self.projection_layer_1 = nn.Conv2d(input_dim, 256, kernel_size=1)  # Project DINO's 384 to Hiera's 256
        self.projection_layer_2 = nn.Conv2d(input_dim, 512, kernel_size=1)  # Project DINO's 384 to Hiera's 512
        self.projection_layer_3 = nn.Conv2d(input_dim, 1024, kernel_size=1)  # Project DINO's 384 to Hiera's 1024
        self.projection_layer_4 = nn.Conv2d(input_dim, 2048, kernel_size=1)  # Project DINO's 384 to Hiera's 2048

    def forward(self, dino_features_resized_1, dino_features_resized_2, dino_features_resized_3, dino_features_resized_4):
        # Apply projection layers to adjust the dimensions
        projected_dino_1 = self.projection_layer_1(dino_features_resized_1.permute(0, 3, 1, 2))  # Apply 1x1 Conv
        projected_dino_2 = self.projection_layer_2(dino_features_resized_2.permute(0, 3, 1, 2))  # Apply 1x1 Conv
        projected_dino_3 = self.projection_layer_3(dino_features_resized_3.permute(0, 3, 1, 2))  # Apply 1x1 Conv
        projected_dino_4 = self.projection_layer_4(dino_features_resized_4.permute(0, 3, 1, 2))  # Apply 1x1 Conv
        
        # back to [batch_size, height, width, channels]
        projected_dino_1 = projected_dino_1.permute(0, 2, 3, 1)  # back to the channel order
        projected_dino_2 = projected_dino_2.permute(0, 2, 3, 1)  # back to the channel order
        projected_dino_3 = projected_dino_3.permute(0, 2, 3, 1)  # back to the channel order
        projected_dino_4 = projected_dino_4.permute(0, 2, 3, 1)  # back to the channel order

        # Return projected features
        return projected_dino_1, projected_dino_2, projected_dino_3, projected_dino_4


# # Example usage
# if __name__ == "__main__":
#     # Assuming dinov2_features is the output from DINO model with shape [batch_size, height, width, channels]
#     dinov2_features = torch.randn(1, 16, 16, 384)  # Example DINO output with shape [1, 16, 16, 384]
    
#     # Resize DINO features to match Hiera's feature sizes
#     dino_features_resized_1 = F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=(56, 56), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
#     dino_features_resized_2 = F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=(28, 28), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
#     dino_features_resized_3 = F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=(14, 14), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
#     dino_features_resized_4 = F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=(7, 7), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
    
#     # Instantiate the projection model
#     dino_projection = DinoFeatureProjection(input_dim=384)  # Input dim from DINO output
    
#     # Move the projection logic to the main function
#     projected_dino_1 = dino_projection.projection_layer_1(dino_features_resized_1.permute(0, 3, 1, 2))  # Apply 1x1 Conv
#     projected_dino_2 = dino_projection.projection_layer_2(dino_features_resized_2.permute(0, 3, 1, 2))  # Apply 1x1 Conv
#     projected_dino_3 = dino_projection.projection_layer_3(dino_features_resized_3.permute(0, 3, 1, 2))  # Apply 1x1 Conv
#     projected_dino_4 = dino_projection.projection_layer_4(dino_features_resized_4.permute(0, 3, 1, 2))  # Apply 1x1 Conv
    
#     # Print the shape of projected features to verify the dimensions
#     print(f"Projected DINO feature 1 shape: {projected_dino_1.shape}")  # [1, 256, 56, 56]
#     print(f"Projected DINO feature 2 shape: {projected_dino_2.shape}")  # [1, 512, 28, 28]
#     print(f"Projected DINO feature 3 shape: {projected_dino_3.shape}")  # [1, 1024, 14, 14]
#     print(f"Projected DINO feature 4 shape: {projected_dino_4.shape}")  # [1, 2048, 7, 7]


def load_dinov2_vits14():
    """DINOv2 ViT-S/14 with its frozen weights, through torch.hub.

    torch.hub takes the model code from the DINOv2 repository (cloned from GitHub into the torch.hub folder by the first
    call and kept there) and the weights from <torch.hub folder>/checkpoints/dinov2_vits14_pretrain.pth.  The main branch
    of the repository needs Python 3.10; on Python 3.9, clone commit 4d83ffd into the torch.hub folder beforehand as
    <torch.hub folder>/facebookresearch_dinov2_main (the checkout the re-evaluation in evaluation/ was run with).
    """
    local = os.path.join(torch.hub.get_dir(), 'facebookresearch_dinov2_main')
    if os.path.isdir(os.path.join(local, 'dinov2')):        # checkout already in the torch.hub folder
        return torch.hub.load(local, 'dinov2_vits14', source='local')
    return torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', skip_validation=True)     # no call of the GitHub API
