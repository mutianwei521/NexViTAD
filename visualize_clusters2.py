import os
import run_info
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import hiera
import hieraAdapter
import dinov2Projection
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
from crossDomainTest4_inference import (
    MemoryBankDataset, sinkhorn_kmeans
)
import umap
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import traceback

# Configure patch size
patch_h = 16
patch_w = 16

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define image transforms
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
transform1 = T.Compose([
    T.GaussianBlur(9, sigma=(0.1, 2.0)),
    T.Resize((patch_h * 14, patch_w * 14)),
    T.CenterCrop((patch_h * 14, patch_w * 14)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
mask_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor()
])

def load_model(model_path):
    """Load the models and their weights"""
    checkpoint = torch.load(model_path)
    
    # model components
    hiera_model = hiera.hiera_huge_224(pretrained=True, checkpoint="mae_in1k_ft_in1k").to(device).eval()
    dinov2_vits14 = dinov2Projection.load_dinov2_vits14().to(device).eval()
    
    bottleneck_dim = 64
    hiera_features_shapes = [256, 512, 1024, 2048]
    adapters = [hieraAdapter.HieraAdapter(dim, bottleneck_dim).to(device) for dim in hiera_features_shapes]
    dino_projection = dinov2Projection.DinoFeatureProjection(input_dim=384).to(device)
    
    # load the model weights
    for i, adapter in enumerate(adapters):
        adapter.load_state_dict(checkpoint['adapters'][i])
    dino_projection.load_state_dict(checkpoint['dino_proj'])
    
    return hiera_model, dinov2_vits14, adapters, dino_projection

def extract_features(model_path, category, memory_bank_size=100):
    """Extract the features and cluster them

    Args:
        model_path: folder of the model
        category: category name
        memory_bank_size: size of the memory bank
    """
    # load the models
    hiera_model, dinov2_vits14, adapters, dino_projection = load_model(model_path)
    
    # memory bank dataset
    memory_dataset = MemoryBankDataset(
        image_dir=os.path.join("dataset/Test/mvtec_anomaly_detection", category, "images"),
        transform=transform,
        transform1=transform1
    )
    
    # random memory bank images
    indices = random.sample(range(len(memory_dataset)), memory_bank_size)
    memory_loader = DataLoader(
        torch.utils.data.Subset(memory_dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=0
    )
    
    # memory bank features
    print("Extracting memory bank features...")
    memory_features = [[] for _ in range(4)]  # features of the 4 levels
    with torch.no_grad():
        for x, x_s, _ in tqdm(memory_loader):
            x, x_s = x.to(device), x_s.to(device)
            
            # extract features
            _, hiera_features = hiera_model(x, return_intermediates=True)
            dinov2_output = dinov2_vits14.forward_features(x_s)
            dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(1, patch_h, patch_w, -1)
            
            # process the features
            refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
            dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                   for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
            projected_dino = dino_projection(*dino_features_resized)
            combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
            
            # features of every level
            for i, features in enumerate(combined_features):
                features = features[0].permute(1, 2, 0)
                memory_features[i].append(features)
    
    return memory_features

class TestDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform, transform1, mask_transform):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.transform1 = transform1
        self.mask_transform = mask_transform
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # parse the label path
        parts = img_name.replace('.png', '').split('-')
        defect_type = parts[2]  # e.g., 'crack'
        defect_id = parts[3]    # e.g., '000'

        mask_subdir = os.path.join(self.mask_dir, defect_type)
        mask_name = f"{defect_id}_mask.png"
        mask_path = os.path.join(mask_subdir, mask_name)

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # single channel
        
        return (
            self.transform(img),
            self.transform1(img),
            self.mask_transform(mask).squeeze(0).long(),
            img_name
        )

def extract_test_features(model_path, category):
    """Extract the features of the test set

    Args:
        model_path: folder of the model
        category: category name
    """
    # load the models
    hiera_model, dinov2_vits14, adapters, dino_projection = load_model(model_path)
    
    # test dataset
    test_image_dir = os.path.join("dataset/Train/mvtec_anomaly_detection", category, "images")
    test_mask_dir = os.path.join("dataset/Train/mvtec_anomaly_detection", category, "ground_truth")
    
    # check that the path exists
    if not os.path.exists(test_image_dir):
        raise ValueError(f"Test image directory not found: {test_image_dir}")
    if not os.path.exists(test_mask_dir):
        raise ValueError(f"Test mask directory not found: {test_mask_dir}")
    
    print(f"Loading test data from:")
    print(f"  Image directory: {test_image_dir}")
    print(f"  Mask directory: {test_mask_dir}")
    
    test_dataset = TestDataset(
        image_dir=test_image_dir,
        mask_dir=test_mask_dir,
        transform=transform,
        transform1=transform1,
        mask_transform=mask_transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    # extract features
    print("Extracting test features...")
    test_features = [[] for _ in range(4)]  # features of the 4 levels
    test_labels = []  # store the labels
    test_names = []   # store the image names
    
    with torch.no_grad():
        for x, x_s, label, img_name in tqdm(test_loader):
            x, x_s = x.to(device), x_s.to(device)
            
            # extract features
            _, hiera_features = hiera_model(x, return_intermediates=True)
            dinov2_output = dinov2_vits14.forward_features(x_s)
            dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(1, patch_h, patch_w, -1)
            
            # process the features
            refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
            dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                   for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
            projected_dino = dino_projection(*dino_features_resized)
            combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
            
            # features of every level
            for i, features in enumerate(combined_features):
                features = features[0].permute(1, 2, 0)
                test_features[i].append(features)
            
            test_labels.append(label[0])
            test_names.append(img_name[0])
    
    # check that features were extracted
    for i, features in enumerate(test_features):
        if len(features) == 0:
            raise ValueError(f"No features extracted for layer {i+1}")
        print(f"Layer {i+1}: {len(features)} feature maps")
    
    return test_features, test_labels, test_names

def visualize_clusters(memory_features, test_features, test_labels, test_names, num_prototypes=10, 
                      layer_sample_ratios=None, output_dir="cluster_visualizations"):
    """Visualise the clusters

    Args:
        memory_features: list with the features of every level
        test_features: list with the features of the test set
        test_labels: list with the masks of the test set, every mask a tensor [H, W]
        test_names: list with the image names of the test set
        num_prototypes: number of cluster centres
        layer_sample_ratios: list with the sampling ratio of every level
        output_dir: output folder
    """
    if layer_sample_ratios is None:
        # default sampling ratio of every level
        layer_sample_ratios = [
            [0.1],  # layer 1
            [0.3],  # layer 2
            [0.5],  # layer 3
            [0.7]   # layer 4
        ]
    
    os.makedirs(output_dir, exist_ok=True)
    
    # cluster and visualise every level
    for layer_idx, (layer_memory_features, layer_test_features) in enumerate(zip(memory_features, test_features)):
        print(f"\nProcessing layer {layer_idx + 1}")
        
        # sampling ratio of the current level
        current_layer_ratios = layer_sample_ratios[layer_idx]
        
        # flatten the memory bank features and cluster them
        flattened_memory_features = torch.cat([f.reshape(-1, f.shape[-1]) for f in layer_memory_features], dim=0)
        print("Performing Sinkhorn K-means clustering on memory bank...")
        prototypes = sinkhorn_kmeans(flattened_memory_features, num_prototypes)
        
        # standardise the features
        scaler = StandardScaler()
        scaler.fit(flattened_memory_features.cpu().numpy())
        memory_features_scaled = scaler.transform(flattened_memory_features.cpu().numpy())
        prototypes_scaled = scaler.transform(prototypes.cpu().numpy())
        
        # U-Map embedding
        print("Performing UMAP dimensionality reduction...")
        reducer = umap.UMAP(n_components=2, random_state=42)
        # fit U-Map on the memory bank features
        memory_embedding = reducer.fit_transform(memory_features_scaled)
        prototypes_embedding = reducer.transform(prototypes_scaled)
        
        # every test image on its own
        for img_idx, (test_feature, mask, img_name) in enumerate(zip(layer_test_features, test_labels, test_names)):
            print(f"\nProcessing image: {img_name}")
            
            # upsample the feature map to the size of the mask
            h, w = mask.shape
            # (H, W, C) -> (C, H, W) for the upsampling
            test_feature = test_feature.permute(2, 0, 1).unsqueeze(0)  # add the batch dimension
            test_feature_upsampled = F.interpolate(
                test_feature,
                size=(h, w),
                mode='bilinear',
                align_corners=False
            ).squeeze(0).permute(1, 2, 0)  # back to (H, W, C)
            
            # flatten the upsampled features
            flattened_test_feature = test_feature_upsampled.reshape(-1, test_feature_upsampled.shape[-1])
            test_features_scaled = scaler.transform(flattened_test_feature.cpu().numpy())
            test_embedding = reducer.transform(test_features_scaled)
            
            # every sampling ratio of the level
            for ratio in current_layer_ratios:
                print(f"Visualizing layer {layer_idx + 1} with sampling ratio {ratio}")
                
                # indices of the normal and the anomalous points of the image
                normal_indices = []
                abnormal_indices = []
                
                for i in range(h * w):
                    if i >= len(test_embedding):  # skip points beyond the number of features
                        continue
                    
                    # position of the feature point in the original image
                    point_h = i // w
                    point_w = i % w
                    
                    # classify the point indices by the mask value
                    if mask[point_h, point_w] == 0:
                        normal_indices.append(i)
                    else:
                        abnormal_indices.append(i)
                
                print(f"Image {img_name} - Normal points: {len(normal_indices)}, Abnormal points: {len(abnormal_indices)}")
                
                # number of points to draw per type (ratio 1:1)
                num_samples_per_type = min(
                    int(len(normal_indices) * ratio),
                    len(abnormal_indices)
                )
                print(f"Sampling {num_samples_per_type} points for each type")
                
                # draw normal and anomalous points at random
                sampled_normal_indices = random.sample(normal_indices, num_samples_per_type)
                sampled_abnormal_indices = random.sample(abnormal_indices, num_samples_per_type)
                
                # merge the drawn points
                sampled_indices = sorted(sampled_normal_indices + sampled_abnormal_indices)
                sampled_test_embedding = test_embedding[sampled_indices]
                
                # figure
                plt.figure(figsize=(15, 12))
                
                # plot the normal points
                normal_points = sampled_test_embedding[:num_samples_per_type]
                plt.scatter(
                    normal_points[:, 0],
                    normal_points[:, 1],
                    c='blue',
                    alpha=0.3,
                    s=5,
                    label='Normal'
                )
                
                # plot the anomalous points
                abnormal_points = sampled_test_embedding[num_samples_per_type:]
                plt.scatter(
                    abnormal_points[:, 0],
                    abnormal_points[:, 1],
                    c='red',
                    alpha=0.3,
                    s=5,
                    label='Abnormal'
                )
                
                # cluster centres
                plt.scatter(
                    prototypes_embedding[:, 0],
                    prototypes_embedding[:, 1],
                    c='black',
                    marker='*',
                    s=200,
                    label='Cluster centers'
                )
                
                # label the cluster centres with their coordinates
                for i, (x, y) in enumerate(prototypes_embedding):
                    plt.annotate(f'C{i+1}', (x, y), xytext=(5, 5), textcoords='offset points')
                
                # legend and title
                plt.title(f'Layer {layer_idx + 1} Clustering Visualization (UMAP)\nImage: {img_name}\nSampling Ratio: {ratio}\nNormal/Abnormal: {num_samples_per_type}/{num_samples_per_type}')
                plt.xlabel('UMAP 1')
                plt.ylabel('UMAP 2')
                plt.legend()
                
                # output folder of the image
                img_output_dir = os.path.join(output_dir, img_name.replace('.png', ''))
                os.makedirs(img_output_dir, exist_ok=True)
                
                # save the image
                plt.savefig(os.path.join(img_output_dir, f'layer_{layer_idx + 1}_clustering_ratio_{ratio}.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                # heat map of the distances between the cluster centres
                plt.figure(figsize=(10, 8))
                distance_matrix = np.zeros((num_prototypes, num_prototypes))
                for i in range(num_prototypes):
                    for j in range(num_prototypes):
                        distance_matrix[i, j] = np.linalg.norm(prototypes_scaled[i] - prototypes_scaled[j])
                
                sns.heatmap(distance_matrix, cmap='viridis', annot=True, fmt='.2f')
                plt.title(f'Layer {layer_idx + 1} Cluster Centers Distance Matrix\nImage: {img_name}\nSampling Ratio: {ratio}')
                plt.xlabel('Cluster ID')
                plt.ylabel('Cluster ID')
                plt.savefig(os.path.join(img_output_dir, f'layer_{layer_idx + 1}_distance_matrix_ratio_{ratio}.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()

def main():
    try:
        # base folder
        base_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs_traverse2/mvtec_combinations"   # folder with the trained combinations
        if not os.path.exists(base_dir):
            print(f"Error: Base directory not found at {base_dir}")
            return
        
        # create the output folder
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "outputs/cluster_visualizations2"
        os.makedirs(output_dir, exist_ok=True)
        
        # every combination folder
        combination_folders = [f for f in os.listdir(base_dir) if f.startswith('combination_')]
        
        for folder in combination_folders:
            try:
                # parse the combination
                parts = folder.split('_')
                combination_id = parts[1]
                size = parts[3]
                
                # model path
                model_path = os.path.join(base_dir, folder, "final_model.pth")
                if not os.path.exists(model_path):
                    print(f"Warning: Model not found at {model_path}")
                    continue
                
                # read the training categories
                info_file = os.path.join(base_dir, folder, "combination_summary.txt")
                if not os.path.exists(info_file):
                    print(f"Warning: Summary file not found at {info_file}")
                    continue
                
                # read the training and the test categories
                training_categories = []
                test_categories = []
                with open(info_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if run_info.is_train(line):
                            training_categories = [cat.strip() for cat in line.split(":")[1].split(",")]
                        elif run_info.is_test(line):
                            test_categories = [cat.strip() for cat in line.split(":")[1].split(",")]
                
                print(f"\nProcessing model: {folder}")
                print(f"Training categories: {training_categories}")
                print(f"Test categories: {test_categories}")
                
                # one visualisation per test category
                for category in test_categories:
                    try:
                        print(f"\nVisualizing category: {category}")
                        
                        # output folder of the category
                        category_output_dir = os.path.join(output_dir, folder, category)
                        
                        # settings
                        num_prototypes = 10
                        memory_bank_size = 30
                        
                        # sampling ratio of every level
                        layer_sample_ratios = [
                            [0.1],  # layer 1
                            [0.3],  # layer 2
                            [0.5],  # layer 3
                            [0.7]   # layer 4
                        ]
                        
                        # memory bank features
                        memory_features = extract_features(model_path, category, memory_bank_size)
                        
                        # extract the features of the test set
                        test_features, test_labels, test_names = extract_test_features(model_path, category)
                        
                        # visualise the clusters
                        visualize_clusters(
                            memory_features,
                            test_features,
                            test_labels,
                            test_names,
                            num_prototypes,
                            layer_sample_ratios,
                            category_output_dir
                        )
                        
                        print(f"Visualization completed for {category}")
                        
                    except Exception as e:
                        print(f"Error processing category {category}:")
                        print(f"Error type: {type(e).__name__}")
                        print(f"Error message: {str(e)}")
                        print("Stack trace:")
                        print(traceback.format_exc())
                        continue
                
            except Exception as e:
                print(f"Error processing folder {folder}:")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {str(e)}")
                print("Stack trace:")
                print(traceback.format_exc())
                continue
        
        print("\nAll visualizations completed!")
        
    except Exception as e:
        print("Fatal error in main function:")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print("Stack trace:")
        print(traceback.format_exc())

if __name__ == '__main__':
    main() 