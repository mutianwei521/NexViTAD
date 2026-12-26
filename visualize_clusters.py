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

def visualize_clusters(memory_features, num_prototypes=30, sample_ratio=0.1, output_dir="cluster_visualizations"):
    """Visualise the clusters

    Args:
        memory_features: list with the features of every level
        num_prototypes: number of cluster centres
        sample_ratio: sampling ratio
        output_dir: output folder
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # cluster and visualise every level
    for layer_idx, layer_features in enumerate(memory_features):
        print(f"\nProcessing layer {layer_idx + 1}")
        
        # flatten the features
        flattened_features = torch.cat([f.reshape(-1, f.shape[-1]) for f in layer_features], dim=0)
        
        # random sample
        num_samples = int(len(flattened_features) * sample_ratio)
        sampled_indices = random.sample(range(len(flattened_features)), num_samples)
        sampled_features = flattened_features[sampled_indices]
        
        # standardise the features
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(sampled_features.cpu().numpy())
        
        # Sinkhorn K-means
        print("Performing Sinkhorn K-means clustering...")
        prototypes = sinkhorn_kmeans(flattened_features, num_prototypes)
        prototypes_np = prototypes.cpu().numpy()
        prototypes_scaled = scaler.transform(prototypes_np)
        
        # U-Map embedding
        print("Performing UMAP dimensionality reduction...")
        reducer = umap.UMAP(n_components=2, random_state=42)
        embedding = reducer.fit_transform(scaled_features)
        prototypes_embedding = reducer.transform(prototypes_scaled)
        
        # distance of every point to the nearest cluster centre
        distances = np.zeros(len(sampled_features))
        cluster_labels = np.zeros(len(sampled_features))
        for i, feature in enumerate(scaled_features):
            dists = np.linalg.norm(prototypes_scaled - feature, axis=1)
            distances[i] = np.min(dists)
            cluster_labels[i] = np.argmin(dists)
        
        # figure
        plt.figure(figsize=(12, 10))
        
        # sampled points
        scatter = plt.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=cluster_labels,
            cmap='tab20',
            alpha=0.6,
            s=10,
            label='Data points'
        )
        
        # cluster centres
        plt.scatter(
            prototypes_embedding[:, 0],
            prototypes_embedding[:, 1],
            c='red',
            marker='*',
            s=200,
            label='Cluster centers'
        )
        
        # legend and title
        plt.title(f'Layer {layer_idx + 1} Clustering Visualization (UMAP)')
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.legend()
        
        # colour bar
        cbar = plt.colorbar(scatter)
        cbar.set_label('Cluster ID')
        
        # save the image
        plt.savefig(os.path.join(output_dir, f'layer_{layer_idx + 1}_clustering.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # heat map of the distances between the cluster centres
        plt.figure(figsize=(10, 8))
        distance_matrix = np.zeros((num_prototypes, num_prototypes))
        for i in range(num_prototypes):
            for j in range(num_prototypes):
                distance_matrix[i, j] = np.linalg.norm(prototypes_scaled[i] - prototypes_scaled[j])
        
        sns.heatmap(distance_matrix, cmap='viridis')
        plt.title(f'Layer {layer_idx + 1} Cluster Centers Distance Matrix')
        plt.xlabel('Cluster ID')
        plt.ylabel('Cluster ID')
        plt.savefig(os.path.join(output_dir, f'layer_{layer_idx + 1}_distance_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()

def main():
    try:
        # base folder
        base_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs_traverse2/mvtec_combinations"   # folder with the trained combinations
        if not os.path.exists(base_dir):
            print(f"Error: Base directory not found at {base_dir}")
            return
        
        # create the output folder
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "outputs/cluster_visualizations"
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
                        sample_ratio = 0.1
                        
                        # extract features
                        memory_features = extract_features(model_path, category, memory_bank_size)
                        
                        # visualise the clusters
                        visualize_clusters(
                            memory_features,
                            num_prototypes,
                            sample_ratio,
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